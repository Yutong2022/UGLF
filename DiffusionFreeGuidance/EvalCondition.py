"""
EvalCondition: evaluation entry point
======================================

Evaluation code compatible with `TrainCondition_unify.py` (UnifiedDistgUNet +
DA_dict + shared gda/tua). Three public entry points `evalLF_SR / evalLF_AR /
evalLF_RR` keep the same signatures as `MainCondition.py`; internally they all
go through `_run_eval`, with `_load_eval_ckpt` supporting:
  A) Legacy single-task ckpt: `DA.* + gda.* + tua.* + backbone`, may have `module.` prefix
  B) Unified multi-task ckpt: `DA_dict.{SSR,ASR,RR}.* + gda.* + tua.* + backbone`
                              automatically selects the matching DA_dict.<KEY> and remaps to DA
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import imageio
import numpy as np
import torch
import torchvision.transforms.functional as TF
from einops import rearrange
from tqdm import tqdm

from DiffusionFreeGuidance.LFModelCondition import DistgUNet
from DiffusionFreeGuidance.utils import ExcelFile, cal_metrics
from DiffusionFreeGuidance.utils_datasets import MultiTestSetDataLoader


# task name to DA_dict key mapping (consistent with UnifiedDistgUNet.forward)
TASK_TO_KEY = {"SR": "SSR", "AR": "ASR", "RR": "RR"}


# ============================================================================
# Scheduler factory
# ============================================================================
def _make_scheduler(sample_method: str):
    from diffusers import (
        DDIMScheduler,
        DDPMScheduler,
        DPMSolverMultistepScheduler,
        PNDMScheduler,
    )
    if sample_method == "ddim":
        s = DDIMScheduler(num_train_timesteps=1000)
        s.set_timesteps(num_inference_steps=20)
        return s
    if sample_method == "ddpm":
        s = DDPMScheduler(num_train_timesteps=1000)
        s.set_timesteps(num_inference_steps=700)
        return s
    if sample_method == "dpm_solver":
        s = DPMSolverMultistepScheduler(num_train_timesteps=1000)
        s.set_timesteps(num_inference_steps=20)
        return s
    if sample_method == "pndm":
        s = PNDMScheduler(num_train_timesteps=1000)
        s.set_timesteps(num_inference_steps=80)
        return s
    raise NotImplementedError(f"unknown sample_method: {sample_method!r}")


# ============================================================================
# Unified eval-time checkpoint loading
# ============================================================================
def _load_eval_ckpt(model: torch.nn.Module, ckpt_path: str, mod: str,
                    device: torch.device) -> None:
    sd = torch.load(ckpt_path, map_location=device)
    # Handle {"state_dict": ...} wrapper (only if inner values are all tensors)
    if (isinstance(sd, dict) and "state_dict" in sd
            and isinstance(sd["state_dict"], dict)
            and all(torch.is_tensor(v) for v in sd["state_dict"].values())):
        sd = sd["state_dict"]

    # Strip module. prefix (DDP wrapper)
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

    # Unified ckpt: remap DA_dict.<KEY>.* to DA.*
    if any(k.startswith("DA_dict.") for k in sd):
        want_key = TASK_TO_KEY[mod]
        dropped = set()
        remapped = {}
        for k, v in sd.items():
            if k.startswith("DA_dict."):
                parts = k.split(".", 2)  # ["DA_dict", "<KEY>", "rest..."]
                if len(parts) == 3 and parts[1] == want_key:
                    remapped[f"DA.{parts[2]}"] = v
                elif len(parts) >= 2:
                    dropped.add(parts[1])
            else:
                remapped[k] = v
        sd = remapped
        dropped_str = ", ".join(sorted(dropped)) if dropped else "<none>"
        print(f"[ckpt] selected DA_dict.{want_key} -> DA, dropped {{{dropped_str}}}")

    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt] loaded from {ckpt_path}")
    print(f"  missing   : {len(missing)} keys")
    print(f"  unexpected: {len(unexpected)} keys")
    if missing[:5]:
        print(f"  e.g. missing   : {missing[:5]}")
    if unexpected[:5]:
        print(f"  e.g. unexpected: {unexpected[:5]}")


# ============================================================================
# Save LF views (center view + full 5x5)
# ============================================================================
def _save_lf_views(Sr_SAI: torch.Tensor, save_dir: Path, lf_name: str,
                   angRes_out: int) -> None:
    save_dir_ = save_dir.joinpath(lf_name)
    save_dir_.mkdir(exist_ok=True)
    views_dir = save_dir_.joinpath("views")
    views_dir.mkdir(exist_ok=True)

    img = (
        Sr_SAI.squeeze().cpu().permute(2, 1, 0).numpy().clip(0, 1) * 255
    ).astype("uint8")
    img_4d = rearrange(
        img, "(a1 h) (a2 w) c -> a1 a2 h w c",
        a1=angRes_out, a2=angRes_out,
    )

    center = img_4d[angRes_out // 2, angRes_out // 2]
    imageio.imwrite(str(save_dir_ / f"{lf_name}_CenterView.bmp"), center)
    for i in range(angRes_out):
        for j in range(angRes_out):
            imageio.imwrite(
                str(views_dir / f"{lf_name}_{i}_{j}.bmp"),
                img_4d[i, j],
            )


# ============================================================================
# Main evaluation loop: shared by SR / AR / RR
# ============================================================================
def _run_eval(modelConfig: Dict, *, mod: str, angRes_in: int, angRes_out: int,
              tile: int, overlap: int, patchsize: int) -> None:
    args = SimpleNamespace(
        angRes_in=angRes_in,
        angRes_out=angRes_out,
        scale_factor=modelConfig.get("scale_factor", 4),
        patch_size_for_test=modelConfig.get("patch_size_for_test", tile),
        stride_for_test=modelConfig.get("stride_for_test", max(1, tile - overlap)),
        minibatch_for_test=modelConfig.get("minibatch_for_test", 2),
        data_name=modelConfig["data_name"],
        task=modelConfig["task"],
        path_for_test=modelConfig["path_for_test"],
        num_workers=modelConfig["num_workers"],
    )
    device = torch.device(modelConfig["device"])
    bs = int(modelConfig.get("minibatch_for_test", 2))
    save_views = bool(modelConfig.get("save_views", True))
    save_debug_tiles = bool(modelConfig.get("save_debug_tiles", False))

    print("\nLoad Test Dataset ...")
    test_Names, test_Loaders, length_of_tests = MultiTestSetDataLoader(args)
    print(f"The number of test data is: {length_of_tests}")

    print("PARAMETER ...")
    print(modelConfig)

    result_dir = Path(modelConfig["sampled_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)

    print("\nStart test...")
    with torch.no_grad():
        model = DistgUNet(
            T=modelConfig["T"],
            ch=modelConfig["channel"],
            ch_mult=modelConfig["channel_mult"],
            attn=modelConfig["attn"],
            num_res_blocks=modelConfig["num_res_blocks"],
            dropout=modelConfig["dropout"],
            mod=mod,
            patchsize=patchsize,
        ).to(device)

        ckpt_path = os.path.join(modelConfig["save_dir"], modelConfig["test_load_weight"])
        _load_eval_ckpt(model, ckpt_path, mod=mod, device=device)
        model.eval()
        print("model load weight done.")

        excel_file = ExcelFile()
        psnr_testset: List[float] = []
        ssim_testset: List[float] = []
        lpips_testset: List[float] = []
        niqe_testset: List[float] = []
        brisque_testset: List[float] = []
        musiq_testset: List[float] = []

        for index, test_name in enumerate(test_Names):
            test_loader = test_Loaders[index]
            save_dir = result_dir.joinpath(test_name)
            save_dir.mkdir(exist_ok=True)

            LF_iter: List[str] = []
            psnr_iter, ssim_iter = [], []
            lpips_iter, niqe_iter = [], []
            brisque_iter, musiq_iter = [], []

            for idx_iter, (Data, label, data_info, LF_name) in tqdm(
                enumerate(test_loader), total=len(test_loader), ncols=70
            ):
                [Lr_angRes_in, Lr_angRes_out] = data_info
                data_info[0] = Lr_angRes_in[0].item()
                data_info[1] = Lr_angRes_out[0].item()

                Data = Data.to(device)
                label = label.to(device)

                tiles, coords, ctx = lf_overlap_tiling_sai(
                    Data,
                    data_info=[Lr_angRes_in, Lr_angRes_in],
                    tile=tile,
                    overlap=overlap,
                )

                # -- task-specific ctx/coords adjustment -- #
                if mod == "AR":
                    a_in, a_out = Lr_angRes_in, Lr_angRes_out
                    ctx["H"] = ctx["H"] // (a_in * a_out)
                    ctx["W"] = ctx["W"] // (a_in * a_out)
                    ctx["u"] = a_out
                    ctx["v"] = a_out
                elif mod == "SR":
                    # SR: re-run tiling on HR (label) to get ctx/coords in HR coordinate space
                    _, coords, ctx = lf_overlap_tiling_sai(
                        label,
                        data_info=[Lr_angRes_in, Lr_angRes_in],
                        tile=patchsize,
                        overlap=0,
                    )

                pred_tiles = []
                for bidx, inp in enumerate(tiles.split(bs, dim=0)):
                    inp = inp.to(device)
                    batch_size, H_in, W_in = inp.shape[0], inp.shape[-2], inp.shape[-1]

                    # Noise canvas size: determined by task
                    if mod == "AR":
                        H_out = H_in // Lr_angRes_in * Lr_angRes_out
                        W_out = W_in // Lr_angRes_in * Lr_angRes_out
                    elif mod == "SR":
                        H_out = H_in * args.scale_factor
                        W_out = W_in * args.scale_factor
                    else:  # RR
                        H_out, W_out = H_in, W_in

                    noisyImage = torch.randn(
                        batch_size, 3, H_out, W_out, dtype=inp.dtype
                    )

                    scheduler = _make_scheduler(modelConfig["sample_method"])
                    torch.cuda.empty_cache()
                    for _, t in tqdm(
                        enumerate(scheduler.timesteps),
                        total=len(scheduler.timesteps),
                        leave=False,
                        ncols=70,
                    ):
                        t_batch = t.repeat(batch_size).to(device)
                        model_input = scheduler.scale_model_input(noisyImage, t_batch)
                        noise_pred = model(
                            model_input.to(device), t_batch, inp.to(device)
                        )
                        scheduler_output = scheduler.step(
                            noise_pred.cpu(), t.cpu(), noisyImage
                        )
                        noisyImage = scheduler_output.prev_sample

                    out = noisyImage
                    if save_debug_tiles:
                        save_tiles_as_images(
                            inp,
                            out_dir=f"debug_tiles_inp{index:03d}",
                            prefix=f"inp_b{bidx:03d}",
                            auto_normalize=False,
                        )
                        save_tiles_as_images(
                            out,
                            out_dir=f"debug_tiles_out{index:03d}",
                            prefix=f"out_b{bidx:03d}",
                            auto_normalize=False,
                        )
                    pred_tiles.append(out.detach())

                pred_tiles = torch.cat(pred_tiles, dim=0)
                Sr_SAI = lf_overlap_stitch_sai(pred_tiles, coords, ctx)  # [1,3,H,W]

                # -- metrics -- #
                psnr, ssim, LPIPS, NIQE, BRISQUE, MUSIQ = cal_metrics(args, Sr_SAI, label)
                psnr_iter.append(psnr)
                ssim_iter.append(ssim)
                lpips_iter.append(LPIPS)
                niqe_iter.append(NIQE)
                brisque_iter.append(BRISQUE)
                musiq_iter.append(MUSIQ)
                LF_iter.append(LF_name[0])

                if save_views:
                    _save_lf_views(Sr_SAI, save_dir, LF_name[0], args.angRes_out)

            excel_file.write_sheet(
                test_name, LF_iter,
                psnr_iter, ssim_iter, lpips_iter,
                niqe_iter, brisque_iter, musiq_iter,
            )

            psnr_epoch = float(np.array(psnr_iter).mean())
            ssim_epoch = float(np.array(ssim_iter).mean())
            lpips_epoch = float(np.array(lpips_iter).mean())
            niqe_epoch = float(np.array(niqe_iter).mean())
            bris_epoch = float(np.array(brisque_iter).mean())
            musiq_epoch = float(np.array(musiq_iter).mean())

            psnr_testset.append(psnr_epoch)
            ssim_testset.append(ssim_epoch)
            lpips_testset.append(lpips_epoch)
            niqe_testset.append(niqe_epoch)
            brisque_testset.append(bris_epoch)
            musiq_testset.append(musiq_epoch)

            print(
                f"[Test on {test_name}] "
                f"PSNR: {psnr_epoch:6.3f} | "
                f"SSIM: {ssim_epoch:7.4f} | "
                f"LPIPS: {lpips_epoch:7.4f} | "
                f"NIQE: {niqe_epoch:7.4f} | "
                f"BRISQUE: {bris_epoch:7.4f} | "
                f"MUSIQ: {musiq_epoch:7.4f}"
            )

        psnr_mean = float(np.array(psnr_testset).mean())
        ssim_mean = float(np.array(ssim_testset).mean())
        lpips_mean = float(np.array(lpips_testset).mean())
        niqe_mean = float(np.array(niqe_testset).mean())
        bris_mean = float(np.array(brisque_testset).mean())
        musiq_mean = float(np.array(musiq_testset).mean())
        excel_file.add_sheet(
            "ALL", "Average",
            psnr_mean, ssim_mean, lpips_mean,
            niqe_mean, bris_mean, musiq_mean,
        )
        print("\n===== Overall Mean Metrics Across All Testsets =====")
        print(
            f"PSNR: {psnr_mean:7.3f} | "
            f"SSIM: {ssim_mean:7.4f} | "
            f"LPIPS: {lpips_mean:7.4f} | "
            f"NIQE: {niqe_mean:7.4f} | "
            f"BRISQUE: {bris_mean:7.4f} | "
            f"MUSIQ: {musiq_mean:7.4f}"
        )
        print("====================================================\n")
        excel_file.xlsx_file.save(str(result_dir) + "/evaluation.xls")


# ============================================================================
# Public entry points (compatible with MainCondition.py)
# ============================================================================
def evalLF_RR(modelConfig: Dict) -> None:
    _run_eval(
        modelConfig,
        mod="RR",
        angRes_in=5, angRes_out=5,
        tile=128, overlap=32, patchsize=128,
    )


def evalLF_SR(modelConfig: Dict) -> None:
    _run_eval(
        modelConfig,
        mod="SR",
        angRes_in=5, angRes_out=5,
        tile=32, overlap=0, patchsize=128,
    )


def evalLF_AR(modelConfig: Dict) -> None:
    _run_eval(
        modelConfig,
        mod="AR",
        angRes_in=2, angRes_out=5,
        tile=96, overlap=32, patchsize=96,
    )


# ============================================================================
# Tiling / Stitching: original algorithm
# ============================================================================
def lf_overlap_tiling_sai(
    Data: torch.Tensor,
    data_info=None,
    u: int = None,
    v: int = None,
    tile: int = 128,
    overlap: int = 32,
):
    “””
    Tile a full SAI (B C (u*h) (v*w)) into overlapping patches with view-consistent windows.
    Each patch has spatial size [u*tile, v*tile].

    Returns:
      tiles:  [N, C, u*tile, v*tile]
      coords: List[(yy, xx)]  -- top-left in per-view coordinates
      ctx:    {B,C,H,W,u,v,h,w,tile,overlap,stride,device,dtype}
    “””
    def _to_int(x):
        if isinstance(x, (list, tuple)):
            return _to_int(x[0])
        if torch.is_tensor(x):
            return int(x.item())
        return int(x)

    if (u is None or v is None) and (data_info is not None):
        try:
            ang_u = _to_int(data_info[0])
            ang_v = _to_int(data_info[1]) if len(data_info) > 1 else ang_u
            if u is None:
                u = ang_u
            if v is None:
                v = ang_v
        except Exception:
            pass
    assert u is not None and v is not None, "Cannot infer u/v from data_info; pass them explicitly"

    B, C, H, W = Data.shape
    assert H % u == 0 and W % v == 0, f"H={H}, W={W}, u={u}, v={v} not evenly divisible"
    h = H // u
    w = W // v
    assert B == 1, "Current impl assumes B=1; call per-sample for B>1."

    stride = max(1, tile - overlap)

    def _gen_coords(L, tile, stride):
        xs = list(range(0, max(L - tile, 0) + 1, stride))
        if len(xs) == 0 or xs[-1] != L - tile:
            xs.append(L - tile)
        return xs

    ys = _gen_coords(h, tile, stride)
    xs = _gen_coords(w, tile, stride)

    # [B,C,H,W] -> [B,u,v,C,h,w]
    LF = Data.view(B, C, u, h, v, w).permute(0, 2, 4, 1, 3, 5).contiguous()

    tiles: List[torch.Tensor] = []
    coords: List[Tuple[int, int]] = []

    for yy in ys:
        for xx in xs:
            block = LF[:, :, :, :, yy:yy + tile, xx:xx + tile]
            assert block.shape == (B, u, v, C, tile, tile), f"block shape {block.shape}"
            # [B,u,v,C,tile,tile] -> [B,C,u*tile,v*tile]
            block = block.permute(0, 3, 1, 4, 2, 5).contiguous()
            big_patch = block.view(B, C, u * tile, v * tile)
            tiles.append(big_patch.squeeze(0))
            coords.append((yy, xx))

    tiles = torch.stack(tiles, dim=0).to(Data.device)

    ctx: Dict = {
        "B": B, "C": C, "H": H, "W": W,
        "u": u, "v": v, "h": h, "w": w,
        "tile": tile, "overlap": overlap, "stride": stride,
        "device": Data.device, "dtype": Data.dtype,
    }
    return tiles, coords, ctx


def lf_overlap_stitch_sai(
    pred_tiles: torch.Tensor,
    coords,
    ctx: Dict,
) -> torch.Tensor:
    """
    Average-stitch SAI patches ([C, u*tile, v*tile]) back into full image B C (u*h) (v*w).
    """
    B, C, H, W = ctx["B"], ctx["C"], ctx["H"], ctx["W"]
    u, v, h, w = ctx["u"], ctx["v"], ctx["h"], ctx["w"]
    tile = ctx["tile"]

    assert pred_tiles.ndim == 4 and pred_tiles.shape[1] == C \
        and pred_tiles.shape[2] == u * tile and pred_tiles.shape[3] == v * tile
    assert len(pred_tiles) == len(coords), "pred_tiles and coords length mismatch"

    LF_sum = torch.zeros((u, v, C, h, w),
                         device=pred_tiles.device, dtype=pred_tiles.dtype)
    LF_cnt = torch.zeros((u, v, 1, h, w),
                         device=pred_tiles.device, dtype=pred_tiles.dtype)

    for idx, (yy, xx) in enumerate(coords):
        big_patch = pred_tiles[idx]                       # [C, u*tile, v*tile]
        view_grid = big_patch.view(C, u, tile, v, tile)   # [C,u,tile,v,tile]
        for ui in range(u):
            for vi in range(v):
                LF_sum[ui, vi, :, yy:yy + tile, xx:xx + tile] += view_grid[:, ui, :, vi, :]
                LF_cnt[ui, vi, :, yy:yy + tile, xx:xx + tile] += 1.0

    LF_pred = LF_sum / LF_cnt.clamp_min(1.0)               # [u,v,C,h,w]
    out = LF_pred.permute(2, 0, 3, 1, 4).contiguous().view(B, C, u * h, v * w)
    return out


# ============================================================================
# Debug-only: save each batch tile as PNG
# ============================================================================
@torch.no_grad()
def save_tiles_as_images(inp: torch.Tensor,
                         out_dir: str = "debug_tiles",
                         prefix: str = "tile",
                         auto_normalize: bool = True) -> list:
    """
    Save each tile in a batch (B, C, H, W) as a PNG file.
    Only called by _run_eval when modelConfig["save_debug_tiles"]=True.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    saved_paths = []

    batch = inp.detach().float().cpu()
    B = batch.shape[0]

    for i in range(B):
        img = batch[i]
        mn, mx = float(img.min()), float(img.max())

        if auto_normalize:
            if mn >= 0.0 and mx <= 1.0:
                img_vis = img.clamp(0, 1)
            elif mn >= -1.0 and mx <= 1.0:
                img_vis = ((img + 1.0) / 2.0).clamp(0, 1)
            else:
                if abs(mx - mn) < 1e-12:
                    img_vis = torch.zeros_like(img)
                else:
                    img_vis = (img - mn) / (mx - mn)
        else:
            img_vis = img.clamp(0, 1)

        path = os.path.join(out_dir, f"{prefix}_{i:04d}.png")
        TF.to_pil_image(img_vis).save(path)
        saved_paths.append(path)

    return saved_paths

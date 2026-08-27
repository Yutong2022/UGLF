"""
UGLF Unified Training: Two-Stage Pipeline

Stage 1: Train TUA + DA, with GDA zeroed out and frozen.
Stage 2: Jointly train DA + TUA + GDA, with DPO (disparity-based preference optimization).
"""

import copy
import os
import math
import random
import json
from collections import deque
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from einops import rearrange
from tqdm import tqdm
from torch.utils.data import DataLoader, Sampler

from DiffusionFreeGuidance.DiffusionCondition import GaussianDiffusionTrainerMultiCard
from DiffusionFreeGuidance.LFModelCondition import DistgUNet
from DiffusionFreeGuidance.adapter_DA import ResNet_ASR, ResNet_SSR, ResNet_RR
from DiffusionFreeGuidance.utils_datasets import UnifiedLFTrainDataset
from DiffusionFreeGuidance.utils import *


# ─── collate: ensure same-task batch ───────────────────────────
def collate_same_task(batch):
    tasks = [b[3] for b in batch]
    if len(set(tasks)) != 1:
        raise RuntimeError(f"Mixed tasks in one batch: {set(tasks)}. "
                           f"Use TaskBatchSampler to ensure same-task batches.")
    lr = torch.stack([b[0] for b in batch], 0)
    hr = torch.stack([b[1] for b in batch], 0)
    ang = torch.tensor([b[2] for b in batch], dtype=torch.int64)
    task = tasks[0]
    return lr, hr, ang, task


# ─── TaskBatchSampler: same-task batches, round-robin across tasks ──────
class TaskBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, task_seq=("SR", "RR", "AR"),
                 shuffle=True, drop_last=False):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.task_seq = tuple(task_seq)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0

        self.groups = {t: [] for t in self.task_seq}
        for i, e in enumerate(dataset.entries):
            t = e["task"]
            if t in self.groups:
                self.groups[t].append(i)

        total = sum(len(v) for v in self.groups.values())
        missing = len(dataset) - total
        print(f"[TaskBatchSampler] counts per task: "
              + ", ".join(f"{t}:{len(self.groups[t])}" for t in self.task_seq)
              + f" | kept={total}, dropped={missing}")

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        from copy import deepcopy
        groups = deepcopy(self.groups)
        rng = random.Random(0xC0FFEE ^ self.epoch)

        if self.shuffle:
            for t in self.task_seq:
                rng.shuffle(groups[t])

        buckets = {t: [] for t in self.task_seq}
        for t in self.task_seq:
            idxs = groups[t]
            n = (len(idxs) // self.batch_size) * self.batch_size
            if not self.drop_last and (len(idxs) % self.batch_size != 0):
                n = len(idxs)
            for s in range(0, n, self.batch_size):
                buckets[t].append(idxs[s:s + self.batch_size])

        pointers = {t: 0 for t in self.task_seq}
        tasks_alive = True
        while tasks_alive:
            tasks_alive = False
            this_round = list(self.task_seq)
            rng.shuffle(this_round)
            for t in this_round:
                p = pointers[t]
                if p < len(buckets[t]):
                    yield buckets[t][p]
                    pointers[t] += 1
                    tasks_alive = True

    def __len__(self):
        n_batches = 0
        for t in self.task_seq:
            m = len(self.groups[t])
            if self.drop_last:
                n_batches += m // self.batch_size
            else:
                n_batches += math.ceil(m / self.batch_size) if m > 0 else 0
        return n_batches


class ShardByRankBatchSampler(Sampler):
    def __init__(self, batch_sampler, num_replicas: int, rank: int, drop_last: bool = True):
        self.batch_sampler = batch_sampler
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.drop_last = drop_last
        self.epoch = 0

    def __iter__(self):
        for i, batch in enumerate(self.batch_sampler):
            if i % self.num_replicas == self.rank:
                yield batch

    def __len__(self):
        n = len(self.batch_sampler)
        return n // self.num_replicas if self.drop_last else (n + self.num_replicas - 1) // self.num_replicas

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        if hasattr(self.batch_sampler, "set_epoch"):
            self.batch_sampler.set_epoch(epoch)


# ─── UnifiedDistgUNet: multi-DA dynamic switching ─────────────────
class UnifiedDistgUNet(DistgUNet):
    def __init__(self, T, ch, ch_mult, attn, num_res_blocks, dropout, patchsize=64):
        super().__init__(T, ch, ch_mult, attn, num_res_blocks, dropout, mod="SR", patchsize=patchsize)

        del self.DA

        self.DA_dict = nn.ModuleDict({
            "SSR": ResNet_SSR(),
            "ASR": ResNet_ASR(),
            "RR": ResNet_RR(),
        })

        self.current_task = None
        self.mod = "Unified"

    @property
    def DA(self):
        assert self.current_task is not None, \
            "current_task not set! Must be set by UnifiedTrainer before forward"
        task_to_key = {"SR": "SSR", "AR": "ASR", "RR": "RR"}
        key = task_to_key.get(self.current_task)
        if key is None:
            raise ValueError(f"Unknown current_task: {self.current_task}")
        return self.DA_dict[key]

    def forward(self, x, t, condition):
        assert self.current_task is not None, \
            "current_task not set! Must be set by UnifiedTrainer before forward"

        if self.current_task == "SR":
            self.mod = "SR"
            self._task_key = "SSR"
        elif self.current_task == "AR":
            self.mod = "AR"
            self._task_key = "ASR"
        elif self.current_task == "RR":
            self.mod = "RR"
            self._task_key = "RR"
        else:
            raise ValueError(f"Unknown current_task: {self.current_task}")

        return super().forward(x, t, condition)


# ─── Trainer wrapper to pass task ────────────────────────────────
class UnifiedTrainer(GaussianDiffusionTrainerMultiCard):
    def forward(self, x_0, condition, task):
        model = self.model.module if hasattr(self.model, "module") else self.model
        model.current_task = task
        return super().forward(x_0, condition)


# ─── Utility functions ────────────────────────────────────────────────
def _unwrap_state_dict(ckpt):
    if (
        isinstance(ckpt, dict)
        and "state_dict" in ckpt
        and isinstance(ckpt["state_dict"], dict)
        and all(torch.is_tensor(v) for v in ckpt["state_dict"].values())
    ):
        ckpt = ckpt["state_dict"]
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in ckpt.items()
        if torch.is_tensor(v)
    }


def _extract_da_state_dict(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = _unwrap_state_dict(ckpt)
    da_sd = {}
    for k, v in sd.items():
        if k.startswith("DA."):
            da_sd[k[len("DA."):]] = v
    if da_sd:
        return da_sd, "full_model"
    return sd, "adapter_only"


def _load_task_da_weights(net_model, modelConfig):
    da_ckpt_paths = {
        "SSR": modelConfig.get("da_ckpt_ssr"),
        "ASR": modelConfig.get("da_ckpt_asr"),
        "RR": modelConfig.get("da_ckpt_rr"),
    }
    for task_key, ckpt_path in da_ckpt_paths.items():
        if not ckpt_path:
            print(f"[DA_{task_key}] checkpoint not configured, using random init")
            continue
        if not os.path.exists(ckpt_path):
            print(f"[DA_{task_key}] checkpoint not found: {ckpt_path}")
            continue

        da_sd, source_type = _extract_da_state_dict(ckpt_path)
        missing, unexpected = net_model.DA_dict[task_key].load_state_dict(da_sd, strict=False)
        print(
            f"[DA_{task_key}] loaded from {ckpt_path} "
            f"({source_type}, keys={len(da_sd)}, missing={len(missing)}, unexpected={len(unexpected)})"
        )


def _zero_init_gda(net_model):
    """Set all GDA parameters to zero."""
    for p in net_model.gda.parameters():
        nn.init.zeros_(p)
    print(f"[GDA] all parameters zeroed out ({sum(p.numel() for p in net_model.gda.parameters()) / 1e6:.2f}M)")


def _load_stage1_checkpoint(net_model, ckpt_path):
    """Load Stage 1 checkpoint for Stage 2 initialization."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Stage 1 checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = _unwrap_state_dict(ckpt)
    missing, unexpected = net_model.load_state_dict(sd, strict=False)
    print(f"[Stage1 ckpt] loaded from {ckpt_path}: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing[:5]:
        print(f"  missing examples: {missing[:5]}")


# ─── Build dataset and DataLoader (shared) ─────────────────────────
def _build_dataloader(modelConfig, accelerator):
    from types import SimpleNamespace

    args_dict = {
        "angRes_in": 5,
        "angRes_out": 5,
        "scale_factor": 4,
        "patch_size": 64,
        "stride_for_test": 16,
        "minibatch_for_test": 4,
        "data_name": modelConfig.get("data_name", "ALL"),
        "data_name_rr": modelConfig.get("data_name_rr", modelConfig.get("data_name", "ALL")),
        "data_name_sr": modelConfig.get("data_name_sr", modelConfig.get("data_name", "ALL")),
        "data_name_ar": modelConfig.get("data_name_ar", modelConfig.get("data_name", "ALL")),
        "task": "Unified",
        "path_for_train_rr": modelConfig["path_for_train_rr"],
        "path_for_train_sr": modelConfig["path_for_train_sr"],
        "path_for_train_ar": modelConfig["path_for_train_ar"],
        "num_workers": modelConfig.get("num_workers", 0),
    }
    args = SimpleNamespace(**args_dict)

    dataset = UnifiedLFTrainDataset(
        args,
        tasks=("SR", "AR", "RR"),
        rr_patch_size=64,
        sr_patch_size=64,
        ar_patch_size=64,
    )
    print(f"[Unified Dataset] Total samples: {len(dataset)}")

    sampler = TaskBatchSampler(
        dataset,
        batch_size=modelConfig["batch_size"],
        task_seq=("SR", "AR", "RR"),
        shuffle=True,
        drop_last=True,
    )

    sharded_sampler = ShardByRankBatchSampler(
        sampler,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        drop_last=True,
    )

    dataloader = DataLoader(
        dataset,
        batch_sampler=sharded_sampler,
        num_workers=0,
        collate_fn=collate_same_task,
        pin_memory=True,
    )
    return dataloader


# ─── Build model (shared) ─────────────────────────────────────────
def _build_model(modelConfig):
    net_model = UnifiedDistgUNet(
        T=modelConfig["T"],
        ch=modelConfig["channel"],
        ch_mult=modelConfig["channel_mult"],
        attn=modelConfig["attn"],
        num_res_blocks=modelConfig["num_res_blocks"],
        dropout=modelConfig["dropout"],
        patchsize=64,
    )
    print("[Model] UnifiedDistgUNet built (DA_dict: SSR/ASR/RR, GDA, TUA)")

    # Load backbone weights
    if modelConfig.get("lfdiff_weight"):
        backbone_ckpt = torch.load(modelConfig["lfdiff_weight"], map_location="cpu")
        backbone_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in backbone_ckpt.items()}
        missing, unexpected = net_model.load_state_dict(backbone_sd, strict=False)
        print(f"[Backbone] loaded: {len(missing)} missing, {len(unexpected)} unexpected")

    return net_model


# ═══════════════════════════════════════════════════════════════
# Stage 1: Train TUA + DA, GDA zeroed and frozen
# ═══════════════════════════════════════════════════════════════
def train_stage1(modelConfig: Dict):
    """
    Stage 1: Train TUA and DA jointly.
    - Backbone (head/down/mid/up/tail): frozen
    - GDA: all parameters zeroed, frozen (not updated)
    - DA (DA_dict): trainable
    - TUA: trainable
    """
    from accelerate import Accelerator

    accelerator = Accelerator(
        kwargs_handlers=[
            __import__("accelerate.utils", fromlist=["DistributedDataParallelKwargs"])
            .DistributedDataParallelKwargs(find_unused_parameters=True)
        ]
    )
    accelerator.even_batches = False

    save_dir = modelConfig["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(modelConfig, f, indent=2)

    # ─── Data ─────────────────────────────────────────────────
    dataloader = _build_dataloader(modelConfig, accelerator)

    # ─── Model ────────────────────────────────────────────────
    net_model = _build_model(modelConfig)

    # Load DA pre-trained weights (optional, for warm start)
    _load_task_da_weights(net_model, modelConfig)

    # Zero out GDA
    _zero_init_gda(net_model)

    # ─── Freeze: only TUA + DA trainable ──────────────────────
    for p in net_model.parameters():
        p.requires_grad = False
    for p in net_model.tua.parameters():
        p.requires_grad = True
    for p in net_model.DA_dict.parameters():
        p.requires_grad = True

    trainable_params = [p for p in net_model.parameters() if p.requires_grad]
    tua_params = sum(p.numel() for p in net_model.tua.parameters())
    da_params = sum(p.numel() for p in net_model.DA_dict.parameters())
    print(f"[Stage 1] Trainable: TUA={tua_params / 1e6:.2f}M + DA={da_params / 1e6:.2f}M = {sum(p.numel() for p in trainable_params) / 1e6:.2f}M")
    assert len(trainable_params) > 0

    # ─── Optimizer ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(trainable_params, lr=modelConfig["lr"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1
    )

    # ─── Trainer ──────────────────────────────────────────────
    trainer = UnifiedTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]
    )

    # ─── Accelerate ───────────────────────────────────────────
    net_model, optimizer, dataloader, trainer = accelerator.prepare(
        net_model, optimizer, dataloader, trainer
    )

    # ─── Training loop ────────────────────────────────────────
    print("\n[Stage 1] Training TUA + DA (GDA frozen at zero)...\n")
    for e in range(modelConfig["epoch"]):
        if hasattr(dataloader.batch_sampler, "set_epoch"):
            dataloader.batch_sampler.set_epoch(e)

        with tqdm(dataloader, dynamic_ncols=True, disable=not accelerator.is_main_process) as pbar:
            for lr_images, hr_images, ang_info, task in pbar:
                b = lr_images.shape[0]
                optimizer.zero_grad()

                loss = trainer(hr_images, lr_images, task).sum() / (b ** 2)

                accelerator.backward(loss)
                torch.nn.utils.clip_grad_norm_(net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()

                pbar.set_postfix(ordered_dict={
                    "epoch": e, "task": task,
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{optimizer.state_dict()['param_groups'][0]['lr']:.2e}",
                })

        scheduler.step()

        if (e % modelConfig.get("save_interval", 200) == 0 or e == modelConfig["epoch"] - 1) \
                and accelerator.is_main_process:
            save_path = os.path.join(save_dir, f'ckpt_{e}.pt')
            torch.save(net_model.state_dict(), save_path)
            print(f"[Stage 1][Epoch {e}] saved: {save_path}")

    print("\n[Stage 1] Training complete!")


# ═══════════════════════════════════════════════════════════════
# DPO Components (Disparity-based Preference Optimization)
# ═══════════════════════════════════════════════════════════════

class DisparityScorer(nn.Module):
    """Frozen disparity estimator for geometry-based preference scoring."""

    def __init__(
        self,
        num_source: int = 4,
        angular_out: int = 5,
        weight_path: str = "",
        warp_repo: str = "",
        ind_source: Iterable[int] = (0, 4, 20, 24),
    ):
        super().__init__()
        import importlib.util

        v2_module_path = os.path.join(warp_repo, "DiffusionFreeGuidence", "LFEASR_2_to_5_LFGAN_warp.py")
        if not os.path.isfile(v2_module_path):
            v2_module_path = os.path.join(warp_repo, "DiffusionFreeGuidance", "LFEASR_2_to_5_LFGAN_warp.py")
        if not os.path.isfile(v2_module_path):
            raise FileNotFoundError(f"Cannot find LFEASR_2_to_5_LFGAN_warp.py under {warp_repo}")

        spec = importlib.util.spec_from_file_location("_lfes2d_v2_lfgan_warp", v2_module_path)
        v2_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v2_mod)

        opt = SimpleNamespace(num_source=int(num_source), angular_out=int(angular_out), layer_num=5)
        net = v2_mod.Net(opt)
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in ckpt.items()}
        missing, unexpected = net.load_state_dict(cleaned, strict=False)
        print(f"[DisparityScorer] loaded {weight_path}: missing={len(missing)}, unexpected={len(unexpected)}")

        self.net = net
        self.angular_out = int(angular_out)
        self.register_buffer("ind_source", torch.tensor(list(ind_source), dtype=torch.long), persistent=False)
        self.net.requires_grad_(False)
        self.net.eval()

    @torch.no_grad()
    def estimate(self, sai_image: torch.Tensor) -> Dict[str, torch.Tensor]:
        u = v = self.angular_out
        lf6d = rearrange(sai_image, "b c (u h) (v w) -> b c u v h w", u=u, v=v)
        B, C, U, V, H, W = lf6d.shape
        lf_flat = rearrange(lf6d, "b c u v h w -> b (u v) c h w")
        ind = self.ind_source.to(lf_flat.device)
        img_source = lf_flat[:, ind]
        if img_source.shape[2] == 1:
            img_source = img_source.expand(-1, -1, 3, -1, -1)
        disp_h, disp_w = self.net._estimate_separated_disparity(img_source)
        return {"disp_h": disp_h, "disp_w": disp_w}

    @torch.no_grad()
    def disparity_l1(self, sai_image: torch.Tensor, sai_label: torch.Tensor) -> torch.Tensor:
        cand = self.estimate(sai_image)
        gt = self.estimate(sai_label)
        h_diff = (cand["disp_h"] - gt["disp_h"]).abs().mean(dim=[1, 2, 3])
        w_diff = (cand["disp_w"] - gt["disp_w"]).abs().mean(dim=[1, 2, 3])
        return h_diff + w_diff


class TaskPreferenceBuffer:
    """Per-task ring buffer for DPO preference pairs."""

    def __init__(self, max_size: int = 256, tasks: Iterable[str] = ("SR", "AR", "RR")):
        self.max_size = int(max_size)
        self.items: Dict[str, deque] = {t: deque(maxlen=self.max_size) for t in tasks}

    def add(self, pair: Dict) -> None:
        t = pair["task"]
        self.items[t].append({
            "condition": pair["condition"].detach().cpu(),
            "chosen": pair["chosen"].detach().cpu(),
            "rejected": pair["rejected"].detach().cpu(),
        })

    def __len__(self) -> int:
        return sum(len(v) for v in self.items.values())

    def size_for(self, task: str) -> int:
        return len(self.items.get(task, ()))

    def sample(self, task: str, batch_size: int, device: torch.device) -> Optional[Dict[str, torch.Tensor]]:
        if task not in self.items or len(self.items[task]) == 0:
            return None
        picked = random.sample(list(self.items[task]), k=min(int(batch_size), len(self.items[task])))
        return {
            "condition": torch.cat([x["condition"] for x in picked], dim=0).to(device),
            "chosen": torch.cat([x["chosen"] for x in picked], dim=0).to(device),
            "rejected": torch.cat([x["rejected"] for x in picked], dim=0).to(device),
        }


def _dpo_extract(v: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    v = v.to(t.device)
    out = torch.gather(v, index=t, dim=0).float()
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class UnifiedDPOTrainer(nn.Module):
    """DPO loss for noise prediction with task-aware unified model."""

    def __init__(self, policy_model, ref_model, beta_1, beta_T, T, dpo_beta=5.0, lambda_sft=0.2):
        super().__init__()
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.T = int(T)
        self.dpo_beta = float(dpo_beta)
        self.lambda_sft = float(lambda_sft)

        self.register_buffer("betas", torch.linspace(beta_1, beta_T, T).double())
        alphas = 1.0 - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - alphas_bar))

        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

    def _q_sample(self, x_0, t, noise):
        return (
            _dpo_extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0
            + _dpo_extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
        )

    @staticmethod
    def _per_sample_mse(pred, target):
        return F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)

    def _set_task(self, task: str):
        for m in (self.policy_model, self.ref_model):
            inner = m.module if hasattr(m, "module") else m
            inner.current_task = task

    def forward(self, condition, chosen, rejected, task):
        self._set_task(task)
        bsz = chosen.shape[0]
        device = chosen.device
        t = torch.randint(self.T, size=(bsz,), device=device)
        noise = torch.randn_like(chosen)

        chosen_t = self._q_sample(chosen, t, noise)
        rejected_t = self._q_sample(rejected, t, noise)

        policy_chosen = self.policy_model(chosen_t, t, condition)
        policy_rejected = self.policy_model(rejected_t, t, condition)
        policy_chosen_mse = self._per_sample_mse(policy_chosen, noise)
        policy_rejected_mse = self._per_sample_mse(policy_rejected, noise)

        with torch.no_grad():
            ref_chosen = self.ref_model(chosen_t, t, condition)
            ref_rejected = self.ref_model(rejected_t, t, condition)
            ref_chosen_mse = self._per_sample_mse(ref_chosen, noise)
            ref_rejected_mse = self._per_sample_mse(ref_rejected, noise)

        policy_gap = -policy_chosen_mse + policy_rejected_mse
        ref_gap = -ref_chosen_mse + ref_rejected_mse
        logits = self.dpo_beta * (policy_gap - ref_gap)
        loss_dpo = -F.logsigmoid(logits).mean()
        loss_sft = policy_chosen_mse.mean()
        loss = loss_dpo + self.lambda_sft * loss_sft

        stats = {
            "dpo_loss": float(loss_dpo.detach().cpu().item()),
            "sft_loss": float(loss_sft.detach().cpu().item()),
        }
        return loss, stats


@torch.no_grad()
def _sample_unified(policy_model, condition, output_shape, task, sample_method, sample_steps):
    """Sample one diffusion output from the unified policy model."""
    from diffusers import DDIMScheduler, DDPMScheduler

    inner = policy_model.module if hasattr(policy_model, "module") else policy_model
    inner.current_task = task

    was_training = policy_model.training
    policy_model.eval()
    device = condition.device

    noisy = torch.randn(tuple(output_shape), dtype=condition.dtype, device=device)
    if sample_method == "ddim":
        scheduler = DDIMScheduler(num_train_timesteps=1000)
    else:
        scheduler = DDPMScheduler(num_train_timesteps=1000)
    scheduler.set_timesteps(num_inference_steps=int(sample_steps))

    for t in scheduler.timesteps:
        t_batch = torch.full((noisy.shape[0],), int(t), dtype=torch.long, device=device)
        noise_pred = policy_model(scheduler.scale_model_input(noisy, t_batch), t_batch, condition)
        noisy = scheduler.step(noise_pred, t, noisy).prev_sample

    if was_training:
        policy_model.train()
    return noisy.clamp(0.0, 1.0)


@torch.no_grad()
def _build_preference_pair(policy_model, condition, label, task, scorer,
                           num_candidates, sample_method, sample_steps, min_score_gap):
    """Build winner/loser pair based on disparity consistency with GT."""
    candidates = []
    for _ in range(int(num_candidates)):
        out = _sample_unified(policy_model, condition, label.shape, task, sample_method, sample_steps)
        disp_l1 = scorer.disparity_l1(out, label)
        candidates.append((out, disp_l1))

    stacked_scores = torch.stack([s for _, s in candidates], dim=0)
    stacked_outs = torch.stack([o for o, _ in candidates], dim=0)
    winner_idx = stacked_scores.argmin(dim=0)
    loser_idx = stacked_scores.argmax(dim=0)

    B = label.shape[0]
    batch_arange = torch.arange(B, device=label.device)
    chosen = stacked_outs[winner_idx, batch_arange]
    rejected = stacked_outs[loser_idx, batch_arange]
    score_gap = float((stacked_scores[loser_idx, batch_arange] - stacked_scores[winner_idx, batch_arange]).mean().item())

    if score_gap < float(min_score_gap):
        return None

    return {
        "condition": condition.detach(),
        "chosen": chosen.detach(),
        "rejected": rejected.detach(),
        "task": task,
        "score_gap": score_gap,
    }


def _build_ref_model(policy_model, modelConfig):
    """Build frozen reference model for DPO."""
    ref = copy.deepcopy(policy_model)
    ref_weight = modelConfig.get("dpo_reference_weight")
    if ref_weight and os.path.exists(ref_weight):
        sd = torch.load(ref_weight, map_location="cpu")
        sd = _unwrap_state_dict(sd)
        missing, unexpected = ref.load_state_dict(sd, strict=False)
        print(f"[DPO ref] loaded from {ref_weight}: missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print("[DPO ref] initialized from current policy weights (stage1 ckpt)")
    ref.eval()
    for p in ref.parameters():
        p.requires_grad = False
    return ref


# ═══════════════════════════════════════════════════════════════
# Stage 2: Jointly train DA + TUA + GDA with DPO
# ═══════════════════════════════════════════════════════════════
def train_stage2(modelConfig: Dict):
    """
    Stage 2: Jointly update DA, TUA, and GDA with DPO.
    - Backbone (head/down/mid/up/tail): frozen
    - DA (DA_dict): trainable
    - TUA: trainable
    - GDA: trainable (initialized from Stage 1 checkpoint, where it was zero)
    - DPO: disparity-based preference optimization (optional, enabled by use_dpo: true)
    """
    from accelerate import Accelerator

    accelerator = Accelerator(
        kwargs_handlers=[
            __import__("accelerate.utils", fromlist=["DistributedDataParallelKwargs"])
            .DistributedDataParallelKwargs(find_unused_parameters=True)
        ]
    )
    accelerator.even_batches = False

    save_dir = modelConfig["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(modelConfig, f, indent=2, default=str)

    # ─── Data ─────────────────────────────────────────────────
    dataloader = _build_dataloader(modelConfig, accelerator)

    # ─── Model ────────────────────────────────────────────────
    net_model = _build_model(modelConfig)

    # Load Stage 1 checkpoint (contains trained TUA + DA, zeroed GDA)
    _load_stage1_checkpoint(net_model, modelConfig["stage1_ckpt"])

    # ─── Freeze: backbone frozen, DA + TUA + GDA trainable ────
    for p in net_model.parameters():
        p.requires_grad = False
    for p in net_model.tua.parameters():
        p.requires_grad = True
    for p in net_model.DA_dict.parameters():
        p.requires_grad = True
    for p in net_model.gda.parameters():
        p.requires_grad = True

    trainable_params = [p for p in net_model.parameters() if p.requires_grad]
    tua_params = sum(p.numel() for p in net_model.tua.parameters())
    da_params = sum(p.numel() for p in net_model.DA_dict.parameters())
    gda_params = sum(p.numel() for p in net_model.gda.parameters())
    print(f"[Stage 2] Trainable: TUA={tua_params / 1e6:.2f}M + DA={da_params / 1e6:.2f}M + GDA={gda_params / 1e6:.2f}M = {sum(p.numel() for p in trainable_params) / 1e6:.2f}M")
    assert len(trainable_params) > 0

    # ─── Optimizer ────────────────────────────────────────────
    optimizer = torch.optim.AdamW(trainable_params, lr=modelConfig["lr"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1
    )

    # ─── SFT Trainer ──────────────────────────────────────────
    sft_trainer = UnifiedTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]
    )

    # ─── DPO setup (optional) ─────────────────────────────────
    use_dpo = modelConfig.get("use_dpo", False)
    dpo_trainer = None
    pref_buffer = None
    scorer = None

    if use_dpo:
        ref_model = _build_ref_model(net_model, modelConfig)
        scorer = DisparityScorer(
            num_source=int(modelConfig.get("dpo_disp_num_source", 4)),
            angular_out=int(modelConfig.get("dpo_disp_angular_out", 5)),
            weight_path=modelConfig["dpo_disp_weight"],
            warp_repo=modelConfig["dpo_disp_repo"],
        )
        pref_buffer = TaskPreferenceBuffer(
            max_size=int(modelConfig.get("dpo_buffer_size", 256)),
        )
        print(f"[DPO] enabled: sample_every={modelConfig.get('dpo_sample_every', 200)}, "
              f"candidates={modelConfig.get('dpo_num_candidates', 2)}, "
              f"lambda={modelConfig.get('dpo_lambda', 0.1)}")

    # ─── Accelerate ───────────────────────────────────────────
    net_model, optimizer, dataloader, sft_trainer = accelerator.prepare(
        net_model, optimizer, dataloader, sft_trainer
    )

    if use_dpo:
        ref_model = accelerator.prepare(ref_model)
        scorer = scorer.to(accelerator.device)
        dpo_trainer = UnifiedDPOTrainer(
            policy_model=net_model,
            ref_model=ref_model,
            beta_1=modelConfig["beta_1"],
            beta_T=modelConfig["beta_T"],
            T=modelConfig["T"],
            dpo_beta=float(modelConfig.get("dpo_beta", 5.0)),
            lambda_sft=float(modelConfig.get("dpo_lambda_sft", 0.2)),
        ).to(accelerator.device)

    # ─── DPO hyperparams ──────────────────────────────────────
    dpo_lambda = float(modelConfig.get("dpo_lambda", 0.1))
    dpo_sample_every = int(modelConfig.get("dpo_sample_every", 200))
    dpo_warmup_steps = int(modelConfig.get("dpo_warmup_steps", 1000))
    dpo_num_candidates = int(modelConfig.get("dpo_num_candidates", 2))
    dpo_sample_method = modelConfig.get("dpo_sample_method", "ddim")
    dpo_sample_steps = int(modelConfig.get("dpo_sample_steps", 20))
    dpo_sample_batch_size = int(modelConfig.get("dpo_sample_batch_size", 1))
    dpo_batch_size = int(modelConfig.get("dpo_batch_size", 1))
    dpo_min_pairs = int(modelConfig.get("dpo_min_buffer", dpo_batch_size))
    dpo_min_score_gap = float(modelConfig.get("dpo_min_score_gap", 0.0))

    # ─── Training loop ────────────────────────────────────────
    global_step = 0
    print(f"\n[Stage 2] Jointly training DA + TUA + GDA{' + DPO' if use_dpo else ''}...\n")
    for e in range(modelConfig["epoch"]):
        if hasattr(dataloader.batch_sampler, "set_epoch"):
            dataloader.batch_sampler.set_epoch(e)

        with tqdm(dataloader, dynamic_ncols=True, disable=not accelerator.is_main_process) as pbar:
            for lr_images, hr_images, ang_info, task in pbar:
                b = lr_images.shape[0]
                optimizer.zero_grad()

                # SFT loss
                loss_sft = sft_trainer(hr_images, lr_images, task).sum() / (b ** 2)
                accelerator.backward(loss_sft)

                # DPO
                dpo_stats = {}
                if use_dpo:
                    # Online pair sampling
                    if (global_step >= dpo_warmup_steps
                            and dpo_sample_every > 0
                            and global_step % dpo_sample_every == 0):
                        bsz = min(dpo_sample_batch_size, b)
                        pair = _build_preference_pair(
                            policy_model=net_model,
                            condition=lr_images[:bsz],
                            label=hr_images[:bsz],
                            task=task,
                            scorer=scorer,
                            num_candidates=dpo_num_candidates,
                            sample_method=dpo_sample_method,
                            sample_steps=dpo_sample_steps,
                            min_score_gap=dpo_min_score_gap,
                        )
                        if pair is not None:
                            pref_buffer.add(pair)
                            dpo_stats["gap"] = f"{pair['score_gap']:.3f}"

                    # DPO update from buffer
                    if pref_buffer.size_for(task) >= dpo_min_pairs:
                        batch = pref_buffer.sample(task, dpo_batch_size, hr_images.device)
                        if batch is not None:
                            dpo_loss, dpo_extra = dpo_trainer(
                                batch["condition"], batch["chosen"], batch["rejected"], task
                            )
                            scaled = dpo_lambda * dpo_loss
                            accelerator.backward(scaled)
                            dpo_stats["dpo"] = f"{scaled.item():.4f}"

                torch.nn.utils.clip_grad_norm_(net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()

                postfix = {
                    "epoch": e, "task": task,
                    "sft": f"{loss_sft.item():.4f}",
                    "lr": f"{optimizer.state_dict()['param_groups'][0]['lr']:.2e}",
                }
                if use_dpo:
                    postfix["buf"] = f"{pref_buffer.size_for('SR')}/{pref_buffer.size_for('AR')}/{pref_buffer.size_for('RR')}"
                postfix.update(dpo_stats)
                pbar.set_postfix(ordered_dict=postfix)
                global_step += 1

        scheduler.step()

        if (e % modelConfig.get("save_interval", 200) == 0 or e == modelConfig["epoch"] - 1) \
                and accelerator.is_main_process:
            save_path = os.path.join(save_dir, f'ckpt_{e}.pt')
            torch.save(net_model.state_dict(), save_path)
            print(f"[Stage 2][Epoch {e}] saved: {save_path}")

    print("\n[Stage 2] Training complete!")

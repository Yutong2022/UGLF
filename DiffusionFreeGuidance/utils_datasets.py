import os
import random
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import einops
from einops import rearrange
from DiffusionFreeGuidance.utils import *


class UnifiedLFTrainDataset(Dataset):
    """
    Unified Light Field training Dataset: merges RR / SR / AR sample types
    into a single index space.
    Output: lr_LF, hr_LF, [Lr_angRes_in, Lr_angRes_out], task
    where task in {"RR", "SR", "AR"}.
    """
    def __init__(self, args,
                 tasks=("RR", "SR", "AR"),
                 rr_patch_size=64,
                 sr_patch_size=64,
                 ar_patch_size=64):
        super().__init__()
        self.args = args
        self.tasks = set(tasks)

        # -------- Common hyperparameters --------
        self.angRes_in  = int(getattr(args, "angRes_in"))
        self.angRes_out = int(getattr(args, "angRes_out", self.angRes_in))
        self.scale      = int(getattr(args, "scale_factor", 2))
        assert self.scale in [2, 4], "SR scale_factor only supports 2 or 4"

        self.data_name  = getattr(args, "data_name", "ALL")
        self.data_name_rr = getattr(args, "data_name_rr", self.data_name)
        self.data_name_sr = getattr(args, "data_name_sr", self.data_name)
        self.data_name_ar = getattr(args, "data_name_ar", self.data_name)

        # Per-task root paths (optional independent paths; falls back to args.path_for_train)
        self.base_rr = getattr(args, "path_for_train_rr", "")
        self.base_sr = getattr(args, "path_for_train_sr", "")
        self.base_ar = getattr(args, "path_for_train_ar", "")

        self.rr_patch = rr_patch_size
        self.sr_patch = sr_patch_size
        self.ar_patch = ar_patch_size

        # Unified index list: each entry is a dict recording task type and location info
        self.entries = []

        if "RR" in self.tasks:
            self._build_rr_entries()

        if "SR" in self.tasks:
            self._build_sr_entries()

        if "AR" in self.tasks:
            self._build_ar_entries()

        if len(self.entries) == 0:
            raise RuntimeError("No samples were built. Check paths and task toggles.")

    # ------------------------- RR index building & reading -------------------------
    def _build_rr_entries(self):
        base = self.base_rr
        if not base:
            raise RuntimeError("RR dataset path is empty. Set path_for_train_rr.")
        if not os.path.isdir(base):
            raise RuntimeError(f"RR dataset path does not exist: {base}")

        data_dirs = self._resolve_h5_dirs(base, self.data_name_rr)
        before = len(self.entries)
        for d in sorted(data_dirs):
            for fname in sorted(os.listdir(d)):
                if fname.lower().endswith((".h5", ".hdf5")):
                    self.entries.append({
                        "task": "RR",
                        "path": os.path.join(d, fname)
                    })

        added = len(self.entries) - before
        print(f"[UnifiedLFTrainDataset][RR] base={base}, data_name_rr={self.data_name_rr}, "
              f"dirs={len(data_dirs)}, files={added}")
        if added == 0:
            raise RuntimeError(
                f"No RR h5 files found under base={base!r} with data_name_rr={self.data_name_rr!r}"
            )

    def _resolve_h5_dirs(self, base, data_name):
        """
        Resolve a configured h5 dataset directory.

        data_name supports:
          - ALL: use base itself if it contains h5 files, plus h5-bearing direct subdirs
          - a string: one subdir name under base, an absolute/relative directory path,
            or comma-separated names
          - a list/tuple of any of the above
        """
        names = data_name
        if names is None or names == "":
            names = "ALL"
        if isinstance(names, str):
            if names.upper() == "ALL":
                candidates = [base]
                candidates.extend(
                    os.path.join(base, d)
                    for d in sorted(os.listdir(base))
                    if os.path.isdir(os.path.join(base, d))
                )
            else:
                parts = [p.strip() for p in names.split(",") if p.strip()]
                candidates = [
                    p if os.path.isabs(p) else os.path.join(base, p)
                    for p in parts
                ]
        elif isinstance(names, (list, tuple)):
            candidates = []
            for item in names:
                if item is None:
                    continue
                item = str(item).strip()
                if not item:
                    continue
                candidates.append(item if os.path.isabs(item) else os.path.join(base, item))
        else:
            raise TypeError(f"Unsupported data_name type for h5 dataset: {type(names)}")

        data_dirs = []
        seen = set()
        for d in candidates:
            if not os.path.isdir(d):
                print(f"[UnifiedLFTrainDataset][RR] skip missing dir: {d}")
                continue
            has_h5 = any(f.lower().endswith((".h5", ".hdf5")) for f in os.listdir(d))
            if has_h5 and d not in seen:
                data_dirs.append(d)
                seen.add(d)
        return data_dirs

    def _get_rr_item(self, path):
        # Same logic as the original TrainSetDataLoader_RR
        with h5py.File(path, 'r') as hf:
            trans_LF   = torch.from_numpy(np.array(hf['trans_LF'])).float()     # (C, U*H, V*W)
            blended_LF = torch.from_numpy(np.array(hf['blended_LF'])).float()   # (C, U*H, V*W)

        u = v = self.angRes_in
        win = self.rr_patch

        # Reshape to (C, U*V, H, W) for spatial crop
        trans_views   = rearrange(trans_LF,   'c (u H) (v W) -> c (u v) H W', u=u, v=v)
        blended_views = rearrange(blended_LF, 'c (u H) (v W) -> c (u v) H W', u=u, v=v)

        _, _, H, W = trans_views.size()
        x, y = self._safe_xy(H, W, win, step=8)

        trans_views   = trans_views[:, :, x:x+win, y:y+win]
        blended_views = blended_views[:, :, x:x+win, y:y+win]

        # Reassemble into SAI layout
        trans_LF   = rearrange(trans_views,   'c (u v) h w -> c (u h) (v w)', u=u, v=v)
        blended_LF = rearrange(blended_views, 'c (u v) h w -> c (u h) (v w)', u=u, v=v)

        # Data augmentation
        lr_LF, hr_LF = augmentation_rr(blended_LF, trans_LF)  # RR: lr=blended, hr=trans

        return lr_LF, hr_LF, [self.angRes_in, self.angRes_out], "RR"

    # ------------------------- SR index building & reading -------------------------
    def _build_sr_entries(self):
        # SR: each dataset directory under base_sr contains .h5 files
        if self.data_name == "ALL":
            data_dirs = [os.path.join(self.base_sr, d)
                         for d in os.listdir(self.base_sr)
                         if os.path.isdir(os.path.join(self.base_sr, d))]
        else:
            data_dirs = [os.path.join(self.base_sr, self.data_name)]

        for d in sorted(data_dirs):
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".h5"):
                    self.entries.append({
                        "task": "SR",
                        "path": os.path.join(d, fname)
                    })

    def _read_sr_h5(self, h5path):
        with h5py.File(h5path, 'r') as hf:
            hr = torch.from_numpy(np.array(hf['Hr_SAI_rgb'])).float()  # (C, W, H)
            hr = hr.permute(0, 2, 1).contiguous()                      # -> (C, H, W)

            if self.scale == 2:
                lr = torch.from_numpy(np.array(hf['Lr_SAI_rgb2x'])).float()
            else:
                lr = torch.from_numpy(np.array(hf['Lr_SAI_rgb4x'])).float()
            lr = lr.permute(0, 2, 1).contiguous()
        return lr, hr

    def _get_sr_item(self, path):
        lr_sai, hr_sai = self._read_sr_h5(path)
        u = v = self.angRes_in

        hr_views = rearrange(hr_sai, 'c (u h) (v w) -> c (u v) h w', u=u, v=v)
        lr_views = rearrange(lr_sai, 'c (u h) (v w) -> c (u v) h w', u=u, v=v)

        _, _, H, W = hr_views.size()
        win = self.sr_patch
        x, y = self._safe_xy(H, W, win, step=8)

        hr_views = hr_views[:, :, x:x+win, y:y+win]
        # LR patch must align with HR/scale
        lr_views = lr_views[:, :,
                            x//self.scale:(x//self.scale + win//self.scale),
                            y//self.scale:(y//self.scale + win//self.scale)]

        hr_sai = rearrange(hr_views, 'c (u v) h w -> c (u h) (v w)', u=u, v=v)
        lr_sai = rearrange(lr_views, 'c (u v) h w -> c (u h) (v w)', u=u, v=v)

        lr_LF, hr_LF = augmentation_rr(lr_sai, hr_sai)
        return lr_LF, hr_LF, [self.angRes_in, self.angRes_out], "SR"

    # ------------------------- AR index building & reading -------------------------
    def _build_ar_entries(self):
        # Requires base_ar/train_list.txt with one h5 relative path per line
        list_path = os.path.join(self.base_ar, 'train_list.txt')
        if not os.path.isfile(list_path):
            # No AR list file; skip
            return

        with open(list_path, 'r') as fd:
            h5files = [line.strip() for line in fd if line.strip()]

        # For each h5, read N (sample count) and flatten each sample into entries
        for rel in h5files:
            path = os.path.join(self.base_ar, rel)
            if not os.path.isfile(path):
                continue
            with h5py.File(path, 'r') as hf:
                # lf_data: [N, 9, 9, H, W, 3]
                N = hf['lf_data'].shape[0]
            for i in range(N):
                self.entries.append({
                    "task": "AR",
                    "path": path,
                    "inner_idx": i
                })

    def _get_ar_item(self, path, inner_idx):
        # Read a single sample, crop center 5x5, random spatial crop + 4D augmentation, assemble SAI
        with h5py.File(path, 'r') as hf:
            # [N, 9, 9, H, W, 3]
            lf = hf['lf_data'][inner_idx]  # [9, 9, H, W, 3]
        # Crop to center 5x5
        lf = lf[2:7, 2:7, :, :, :]  # [5, 5, H, W, 3]

        H, W = lf.shape[-3], lf.shape[-2]
        win = self.ar_patch
        x, y = self._safe_xy(H, W, win, step=1)
        lf = lf[:, :, x:x+win, y:y+win, :]  # [5, 5, ph, pw, 3]

        # 4D augmentation
        if np.random.rand(1) > 0.5:
            lf = np.flip(np.flip(lf, 0), 2)  # flip u + h
        if np.random.rand(1) > 0.5:
            lf = np.flip(np.flip(lf, 1), 3)  # flip v + w
        r_ang = np.random.randint(1, 5)
        lf = np.rot90(lf, r_ang, (2, 3))  # rotate spatial dims
        lf = np.rot90(lf, r_ang, (0, 1))  # rotate angular dims

        # Input uses ::4 subsampling to get 2x2
        lf_input = lf[::4, ::4, :, :, :]  # [2, 2, H, W, 3]
        # Convert to tensor, normalize to [0,1]
        lf_input = torch.from_numpy(lf_input.astype(np.float32) / 255.0)  # [2, 2, H, W, 3]
        lf_ori   = torch.from_numpy(lf.astype(np.float32) / 255.0)        # [5, 5, H, W, 3]

        # Assemble into SAI: C, (u*h), (v*w)
        lr_LF = rearrange(lf_input, 'u v h w c -> c (u h) (v w)', u=2, v=2)
        hr_LF = rearrange(lf_ori,   'u v h w c -> c (u h) (v w)', u=5, v=5)

        # AR already has 4D augmentation above; no additional augmentation_rr needed
        return lr_LF.contiguous(), hr_LF.contiguous(), [2, 5], "AR"

    # ------------------------- Common utilities -------------------------
    def _safe_xy(self, H, W, win, step=8):
        """
        Handle small images: if H==win or W==win, return 0; otherwise random with step.
        """
        if H <= win or W <= win:
            return 0, 0
        max_x = H - win
        max_y = W - win
        # If max_x or max_y < step, use step=1 for randint
        if max_x < step or max_y < step:
            return random.randint(0, max_x), random.randint(0, max_y)
        return random.randrange(0, max_x + 1, step), random.randrange(0, max_y + 1, step)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        e = self.entries[index]
        t = e["task"]
        if t == "RR":
            return self._get_rr_item(e["path"])
        elif t == "SR":
            return self._get_sr_item(e["path"])
        elif t == "AR":
            return self._get_ar_item(e["path"], e["inner_idx"])
        else:
            raise KeyError(f"Unknown task {t}")


def MultiTestSetDataLoader(args):
    angRes_in = args.angRes_in
    angRes_out = args.angRes_out
    scale_factor = args.scale_factor
    # Get test dataloader for every test dataset
    data_list = None
    if args.data_name in ['ALL']:
        if args.task == 'SR':
            dataset_dir = args.path_for_test
            # List only .h5 / .hdf5 files in the folder (filenames, not full paths)
            all_files = os.listdir(dataset_dir)
            h5_files = [f for f in all_files if f.lower().endswith('.h5') or f.lower().endswith('.hdf5')]
            if len(h5_files) == 0:
                data_list = sorted(all_files)
            else:
                data_list = sorted(h5_files)
            data_list = ['Stanford_Gantry']
        elif args.task == 'Dereflection':
            dataset_dir = args.path_for_test
            data_list = os.listdir(dataset_dir)
        elif args.task == 'AR':
            dataset_dir = args.path_for_test
            all_files = os.listdir(dataset_dir)
            ar_files = [f for f in all_files
                        if f.startswith('Test_') and (f.lower().endswith('.h5') or f.lower().endswith('.hdf5'))]
            # Fallback: if nothing found, consider any h5 files
            if len(ar_files) == 0:
                ar_files = [f for f in all_files if f.lower().endswith('.h5') or f.lower().endswith('.hdf5')]
            data_list = sorted(ar_files)
            data_list = ['Test_LFV_8x8.h5']
    else:
        data_list = [args.data_name]

    test_Loaders = []
    length_of_tests = 0
    for data_name in data_list:
        if args.task == 'Dereflection':
            test_Dataset = TestSetDataLoader(args, data_name, Lr_Info=data_list.index(data_name))
        elif args.task == 'SR':
            test_Dataset = TestSetDataLoaderSR(args, data_name, Lr_Info=data_list.index(data_name))
        elif args.task == 'AR':
            test_Dataset = ASR_2_to_5_test_data(args, data_name, Lr_Info=data_list.index(data_name))
        length_of_tests += len(test_Dataset)

        test_Loaders.append(DataLoader(dataset=test_Dataset, num_workers=args.num_workers, batch_size=1, shuffle=False))

    return data_list, test_Loaders, length_of_tests

class TestSetDataLoader(Dataset):
    def __init__(self, args, data_name = 'ALL', Lr_Info=None):
        super(TestSetDataLoader, self).__init__()
        self.angRes_in = args.angRes_in
        self.angRes_out = args.angRes_out
        if args.task == 'SR':
            self.dataset_dir = args.path_for_test + 'SR_' + str(args.angRes_in) + 'x' + str(args.angRes_in) + '_' + \
                               str(args.scale_factor) + 'x/'
            self.data_list = [data_name]
        elif args.task == 'RE':
            self.dataset_dir = args.path_for_test + 'RE_' + str(args.angRes_in) + 'x' + str(args.angRes_in) + '_' + \
                               str(args.angRes_out) + 'x' + str(args.angRes_out) + '/' + args.data_name + '/'
            self.data_list = [data_name]
        elif args.task == 'Dereflection':
            self.dataset_dir = args.path_for_test
            self.data_list = [data_name]

        self.file_list = []
        for data_name in self.data_list:
            tmp_list = os.listdir(self.dataset_dir + data_name)
            for index, _ in enumerate(tmp_list):
                tmp_list[index] = data_name + '/' + tmp_list[index]

            self.file_list.extend(tmp_list)

        self.item_num = len(self.file_list)

    def __getitem__(self, index):
        file_name = [self.dataset_dir + self.file_list[index]]
        with h5py.File(file_name[0], 'r') as hf:
            trans_LF = np.array(hf.get('trans_LF'))
            blended_LF = np.array(hf.get('blended_LF'))
            trans_LF = torch.from_numpy(trans_LF)
            blended_LF = torch.from_numpy(blended_LF)

        Lr_angRes_in = self.angRes_in
        Lr_angRes_out = self.angRes_out
        LF_name = self.file_list[index].split('/')[-1].split('.')[0]

        return  blended_LF, trans_LF, [Lr_angRes_in, Lr_angRes_out], LF_name

    def __len__(self):
        return self.item_num

class TestSetDataLoaderSR(Dataset):
    def __init__(self, args, data_name='ALL', Lr_Info=None):
        super(TestSetDataLoaderSR, self).__init__()
        self.angRes_in = args.angRes_in
        self.angRes_out = args.angRes_out
        self.dataset_dir = args.path_for_test
        self.scale = int(args.scale_factor)  # 2 or 4
        self.data_list = [data_name]

        self.file_list = []
        for dn in self.data_list:
            tmp_list = os.listdir(os.path.join(self.dataset_dir, dn))
            for i, fn in enumerate(tmp_list):
                tmp_list[i] = os.path.join(dn, fn)
            self.file_list.extend(tmp_list)

        self.item_num = len(self.file_list)

    def _read_h5(self, h5path):
        with h5py.File(h5path, 'r') as hf:
            # Read as (C, W, H), then transpose to (C, H, W)
            hr = torch.from_numpy(np.array(hf['Hr_SAI_rgb'])).float().permute(0, 2, 1).contiguous()
            if self.scale == 2:
                lr = torch.from_numpy(np.array(hf['Lr_SAI_rgb2x'])).float().permute(0, 2, 1).contiguous()
            else:
                lr = torch.from_numpy(np.array(hf['Lr_SAI_rgb4x'])).float().permute(0, 2, 1).contiguous()
        return lr, hr

    def __getitem__(self, index):
        file_name = os.path.join(self.dataset_dir, self.file_list[index])
        lr, hr = self._read_h5(file_name)

        Lr_angRes_in = self.angRes_in
        Lr_angRes_out = self.angRes_out
        LF_name = os.path.splitext(os.path.basename(self.file_list[index]))[0]

        return lr, hr, [Lr_angRes_in, Lr_angRes_out], LF_name

    def __len__(self):
        return self.item_num

class DatasetFromHdf5_withScale_test(Dataset):
    def __init__(self, args, data_name = 'ALL', Lr_Info=None):
        super(DatasetFromHdf5_withScale_test, self).__init__()

        self.dataset_dir = args.path_for_test
        self.angRes_in = args.angRes_in
        self.angRes_out = args.angRes_out
        self.data_name = data_name

        file_path = self.dataset_dir + data_name
        hf = h5py.File(file_path)
        self.GT_y = hf["/GT_y"]  # [N, aw, ah, h, w]
        self.LR_ycbcr = hf["/LR_ycbcr"]  # [N, ah, aw, 3, h/s, w/s]
        self.sizes = hf["/datasize"]

        self.scale = args.scale_factor

    def __getitem__(self, index):

        h, w = self.sizes[index]

        # --- GT (Y channel) ---
        gt_y = self.GT_y[index][:,:,:h,:w]
        gt_y = gt_y.reshape(-1, h, w)
        gt_y = torch.from_numpy(gt_y.astype(np.float32) / 255.0)

        # --- LR: read YCbCr (already in [0,1]) and crop to current size/scale ---
        lr_ycbcr_np = self.LR_ycbcr[index][:,:,:,:h//self.scale,:w//self.scale].astype(np.float32) / 255.0

        # Channels assumed order: [Y, Cb, Cr], each in [0,1]
        Y_ = lr_ycbcr_np[:, :, 0, :, :]  # (ah, aw, Hs, Ws)
        Cb_ = lr_ycbcr_np[:, :, 1, :, :]
        Cr_ = lr_ycbcr_np[:, :, 2, :, :]

        # Zero-centering offset for Cb/Cr
        offset = 128.0 / 255.0  # ~= 0.50196078

        # BT.601/JPEG style YCbCr -> RGB conversion for normalized inputs
        R = Y_ + 1.40200 * (Cr_ - offset)
        G = Y_ - 0.344136 * (Cb_ - offset) - 0.714136 * (Cr_ - offset)
        B = Y_ + 1.77200 * (Cb_ - offset)

        # Stack back to (ah, aw, 3, Hs, Ws)
        lr_rgb_np = np.stack([R, G, B], axis=2)

        # Clip to [0,1] (numeric ops may slightly overshoot)
        lr_rgb_np = np.clip(lr_rgb_np, 0.0, 1.0)

        # Convert to torch tensor (already normalized to [0,1])
        lr_rgb = torch.from_numpy(lr_rgb_np.astype(np.float32))  # (ah, aw, 3, Hs, Ws)

        # Prepare for interpolation: (ah, aw, 3, Hs, Ws) -> (1, -1, Hs, Ws)
        Hs = h // self.scale
        Ws = w // self.scale
        lr_rgb_up = lr_rgb.view(1, -1, Hs, Ws)

        # Upsample to (1, -1, h, w)
        lr_rgb_up = torch.nn.functional.interpolate(lr_rgb_up, scale_factor=self.scale, mode='bilinear',
                                                    align_corners=False)

        # Reshape back to (ah*aw, 3, h, w)
        lr_rgb_up = lr_rgb_up.view(-1, 3, h, w)

        lr_rgb_up = einops.rearrange(lr_rgb_up, '(u v) c h w -> c (v w) (u h)', u=self.angRes_in, v=self.angRes_in)
        gt_y = einops.rearrange(gt_y, '(u v) h w -> 1 (v w) (u h)', u=self.angRes_in, v=self.angRes_in)
        Lr_angRes_in = self.angRes_in
        Lr_angRes_out = self.angRes_out
        self.sample_name = self.data_name + "_{}".format(index)

        return lr_rgb_up, gt_y, [Lr_angRes_in, Lr_angRes_out], self.sample_name

    def __len__(self):
        return self.GT_y.shape[0]


class ASR_2_to_5_test_data(Dataset):
    def __init__(self, args, data_name = 'ALL', Lr_Info=None):
        super(ASR_2_to_5_test_data, self).__init__()

        self.dataset_dir = args.path_for_test
        self.angRes_in = 2
        self.angRes_out = args.angRes_out
        self.data_name = data_name

        file_path = self.dataset_dir + data_name

        hf = h5py.File(file_path, 'r')
        self.lf_ori = hf["lf_data"][:, 2:7, 2:7, :, :, :]  # [N, 9, 9, H, W, 3]

    def __getitem__(self, index):
        lf_ori = self.lf_ori[index]  # [5, 5, H, W, 3]
        # Get the LF input via subsampling
        lf_input = lf_ori[::4, ::4, :, :, :]  # [2, 2, H, W, 3]

        # Add batch dim and convert to tensor
        lf_input = np.expand_dims(lf_input, axis=0)
        lf_ori = np.expand_dims(lf_ori, axis=0)

        lf_input = lf_input.astype(np.float32) / 255.0
        lf_ori = lf_ori.astype(np.float32) / 255.0

        lf_input = torch.Tensor(lf_input)
        lf_ori = torch.Tensor(lf_ori)

        lf_input = einops.rearrange(lf_input, '1 u v h w c -> c (v w) (u h)', u=self.angRes_in, v=self.angRes_in)
        lf_ori = einops.rearrange(lf_ori, '1 u v h w c -> c (v w) (u h)', u=self.angRes_out, v=self.angRes_out)
        self.sample_name = self.data_name + "_{}".format(index)

        return lf_input, lf_ori, [2, 5], self.sample_name

    def __len__(self):
        return self.lf_ori.shape[0]


def augmentation_rr(data, label):
    if random.random() < 0.5:  # flip along W-V direction
        data = torch.flip(data, dims=[2])
        label = torch.flip(label, dims=[2])
    if random.random() < 0.5:  # flip along H-U direction
        data = torch.flip(data, dims=[1])
        label = torch.flip(label, dims=[1])
    if random.random() < 0.5:  # transpose between U-V and H-W
        data = data.permute(0, 2, 1)
        label = label.permute(0, 2, 1)
    return data, label

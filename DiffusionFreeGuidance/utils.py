import numpy as np
import os
from skimage import metrics
import torch
from einops import rearrange
import torch.nn.functional as F
import xlwt


class ExcelFile():
    def __init__(self):
        self.xlsx_file = xlwt.Workbook()
        self.worksheet = self.xlsx_file.add_sheet(r'sheet1', cell_overwrite_ok=True)

        headers = ['Datasets', 'Scenes', 'PSNR', 'SSIM', 'LPIPS', 'NIQE', 'BRISQUE', 'MUSIQ']
        for j, h in enumerate(headers):
            self.worksheet.write(0, j, h)

        widths = [16, 22, 10, 10, 10, 10, 10, 10]
        for j, w in enumerate(widths):
            self.worksheet.col(j).width = 256 * w

        self.sum = 1

    def write_sheet(self, test_name,
                    LF_name,
                    psnr_iter_test, ssim_iter_test,
                    lpips_iter_test, niqe_iter_test,
                    brisque_iter_test, musiq_iter_test):
        """Save per-scene metrics and the average row."""
        n = len(psnr_iter_test)
        for i in range(n):
            self.add_sheet(test_name, LF_name[i],
                           psnr_iter_test[i], ssim_iter_test[i],
                           lpips_iter_test[i], niqe_iter_test[i],
                           brisque_iter_test[i], musiq_iter_test[i])

        psnr_epoch_test = float(np.array(psnr_iter_test).mean()) if n else 0.0
        ssim_epoch_test = float(np.array(ssim_iter_test).mean()) if n else 0.0
        lpips_epoch_test = float(np.array(lpips_iter_test).mean()) if n else float('nan')
        niqe_epoch_test = float(np.array(niqe_iter_test).mean()) if n else float('nan')
        brisque_epoch_test = float(np.array(brisque_iter_test).mean()) if n else float('nan')
        musiq_epoch_test = float(np.array(musiq_iter_test).mean()) if n else float('nan')

        self.add_sheet(test_name, 'average',
                       psnr_epoch_test, ssim_epoch_test,
                       lpips_epoch_test, niqe_epoch_test,
                       brisque_epoch_test, musiq_epoch_test)

    def add_sheet(self, test_name, LF_name,
                  psnr_val, ssim_val,
                  lpips_val, niqe_val,
                  brisque_val, musiq_val):
        """Append one row of metrics."""
        r = self.sum
        self.worksheet.write(r, 0, test_name)
        self.worksheet.write(r, 1, LF_name)

        # format numbers (6 decimal places; empty cell for NaN)
        def wnum(col, x):
            if x is None:
                self.worksheet.write(r, col, '')
            else:
                try:
                    if np.isnan(x):
                        self.worksheet.write(r, col, '')
                    else:
                        self.worksheet.write(r, col, '%.6f' % float(x))
                except Exception:
                    self.worksheet.write(r, col, '')

        wnum(2, psnr_val)
        wnum(3, ssim_val)
        wnum(4, lpips_val)
        wnum(5, niqe_val)
        wnum(6, brisque_val)
        wnum(7, musiq_val)

        self.sum += 1


import pyiqa
import lpips


def cal_metrics(args, out, label):
    if len(label.size()) == 4:
        label = rearrange(label, 'b c (a1 h) (a2 w) -> b c a1 h a2 w', a1=5, a2=5)
        out = rearrange(out, 'b c (a1 h) (a2 w) -> b c a1 h a2 w', a1=5, a2=5)

    if len(label.size()) == 5:
        label = label.permute((0, 1, 3, 2, 4)).unsqueeze(0)
        out = out.permute((0, 1, 3, 2, 4)).unsqueeze(0)

    label = label[:, :, 1:4, :, 1:4, :]
    out = out[:, :, 1:4, :, 1:4, :]
    B, C, U, h, V, w = label.size()

    PSNR = np.zeros(shape=(B, U, V), dtype='float32')
    SSIM = np.zeros(shape=(B, U, V), dtype='float32')
    LPIPS_map = np.full((B, U, V), np.nan, dtype='float32')
    NIQE_map = np.full((B, U, V), np.nan, dtype='float32')
    BRISQUE_map = np.full((B, U, V), np.nan, dtype='float32')
    MUSIQ_map = np.full((B, U, V), np.nan, dtype='float32')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    try:
        niqe_metric = pyiqa.create_metric('niqe', device=device)
    except Exception as e:
        niqe_metric = None
        print("Warning: NIQE creation failed:", e)
    try:
        brisque_metric = pyiqa.create_metric('brisque', device=device)
    except Exception as e:
        brisque_metric = None
        print("Warning: BRISQUE creation failed:", e)
    try:
        musiq_metric = pyiqa.create_metric('musiq', device=device)
    except Exception as e:
        musiq_metric = None
        print("Warning: MUSIQ creation failed:", e)
    try:
        lpips_model = lpips.LPIPS(net='alex').to(device)
    except Exception as e:
        lpips_model = None
        print("Warning: LPIPS creation failed:", e)

    for b in range(B):
        for u in range(U):
            for v in range(V):
                ref = label[b, :, u, :, v, :].data.cpu().numpy()
                pred = out[b, :, u, :, v, :].data.cpu().numpy()
                PSNR[b, u, v] = metrics.peak_signal_noise_ratio(ref, pred, data_range=1.0)
                SSIM[b, u, v] = metrics.structural_similarity(
                    ref, pred, gaussian_weights=True, channel_axis=0, data_range=1.0)

                try:
                    label_view = label[b, :, u, :, v, :].detach().cpu()
                    out_view = out[b, :, u, :, v, :].detach().cpu()
                    if label_view.shape[0] == 1:
                        raise ValueError("Expected 3-channel RGB input")
                    label_rgb_t = label_view[:3, :, :].unsqueeze(0)
                    out_rgb_t = out_view[:3, :, :].unsqueeze(0)
                    label_rgb_t = torch.clamp(label_rgb_t.float(), 0.0, 1.0)
                    out_rgb_t = torch.clamp(out_rgb_t.float(), 0.0, 1.0)
                except Exception:
                    label_rgb_t = out_rgb_t = None

                if lpips_model is not None and label_rgb_t is not None:
                    try:
                        a = (label_rgb_t * 2.0 - 1.0).to(device)
                        b_pred = (out_rgb_t * 2.0 - 1.0).to(device)
                        with torch.no_grad():
                            val = lpips_model.forward(a, b_pred)
                        LPIPS_map[b, u, v] = float(val.mean().cpu().item())
                        del a, b_pred, val
                    except Exception:
                        LPIPS_map[b, u, v] = np.nan

                if niqe_metric is not None and out_rgb_t is not None:
                    try:
                        with torch.no_grad():
                            val = niqe_metric(out_rgb_t.to(device))
                        NIQE_map[b, u, v] = float(val.mean().cpu().item())
                    except Exception:
                        NIQE_map[b, u, v] = np.nan

                if brisque_metric is not None and out_rgb_t is not None:
                    try:
                        with torch.no_grad():
                            val = brisque_metric(out_rgb_t.to(device))
                        BRISQUE_map[b, u, v] = float(val.mean().cpu().item())
                    except Exception:
                        BRISQUE_map[b, u, v] = np.nan

                if musiq_metric is not None and out_rgb_t is not None:
                    try:
                        with torch.no_grad():
                            val = musiq_metric(out_rgb_t.to(device))
                        MUSIQ_map[b, u, v] = float(val.mean().cpu().item())
                    except Exception:
                        MUSIQ_map[b, u, v] = np.nan

    PSNR_mean = PSNR.sum() / np.sum(PSNR > 0) if np.sum(PSNR > 0) > 0 else 0.0
    SSIM_mean = SSIM.sum() / np.sum(SSIM > 0) if np.sum(SSIM > 0) > 0 else 0.0

    def safe_mean(arr):
        arrf = np.array(arr, dtype=np.float32)
        finite = np.isfinite(arrf)
        if finite.sum() == 0:
            return float('nan')
        return float(arrf[finite].mean())

    LPIPS_mean = safe_mean(LPIPS_map)
    NIQE_mean = safe_mean(NIQE_map)
    BRISQUE_mean = safe_mean(BRISQUE_map)
    MUSIQ_mean = safe_mean(MUSIQ_map)
    return PSNR_mean, SSIM_mean, LPIPS_mean, NIQE_mean, BRISQUE_mean, MUSIQ_mean

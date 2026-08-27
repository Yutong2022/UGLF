import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import einops

try:
    from DiffusionFreeGuidance.SR_module import matching_group
except:
    from SR_module import matching_group


class ResNet_ASR(nn.Module):
    def __init__(self, angRes_in=2, angRes_out=5, channels=64, in_channels=3, out_channels=3,
                 warp_ckpt_path='/data1/ytliu/LM_LFSASR/LFdiff/LFdiff_base/Pretrained/ckpt_11000.pt'):
        super().__init__()

        self.angRes_in = angRes_in
        self.angRes_out = angRes_out
        self.channels = channels

        self.conv0 = nn.Conv2d(in_channels=in_channels, out_channels=channels, kernel_size=3, stride=1, padding=1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.res_group = res_group(channels)

        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=angRes_in, stride=angRes_in, padding=0, bias=False),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(channels, channels * angRes_out * angRes_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.PixelShuffle(angRes_out),
            nn.Conv2d(channels, out_channels, kernel_size=3, stride=1, dilation=angRes_out, padding=angRes_out, bias=False)
        )

        # warpNet: pretrained disparity estimation + view warping module, used as residual branch
        self.warp = warpNet()
        if warp_ckpt_path is not None and os.path.exists(warp_ckpt_path):
            ckpt = torch.load(warp_ckpt_path, map_location='cpu')
            # ckpt contains disp_estimator/lf_conv0/lf_altblock/lf_res_conv;
            # warpNet only defines disp_estimator and lf_conv0, so use strict=False
            # to load matching params only
            missing, unexpected = self.warp.load_state_dict(ckpt, strict=False)
            print(f"[ResNet_ASR] warpNet partial weights loaded: {warp_ckpt_path}")
            if missing:
                print(f"  Unloaded local keys (missing): {len(missing)}")
            if unexpected:
                print(f"  Unused keys in ckpt (unexpected): {len(unexpected)}")
        else:
            print(f"[ResNet_ASR] Warning: invalid warpNet weight path: {warp_ckpt_path}")
        # warpNet is frozen as a prior, not trained
        for p in self.warp.parameters():
            p.requires_grad = False

    def forward(self, img_source):
        """
        Args:
            img_source: [N, C, uH, vW], where u = v = angRes_in

        Returns:
            img_out: [N, out_channels, angRes_out * H, angRes_out * W]
        """

        u = v = self.angRes_in

        # Keep original input for warpNet (warpNet needs [B, 3, 2H, 2W] layout)
        img_source_orig = img_source

        # [N, C, uH, vW] -> [N*u*v, C, H, W]
        img_source = einops.rearrange(img_source, 'N c (u H) (v W) -> (N u v) c H W', u=u, v=v)
        # [N*u*v, C, H, W] -> [N*u*v, channels, H, W]
        lf_fea = self.lrelu(self.conv0(img_source))
        # [N*u*v, channels, H, W] -> [N, channels, uH, vW]
        lf_fea = einops.rearrange(lf_fea, '(N u v) c H W -> N c (u H) (v W)', u=u, v=v)
        lf_fea = self.res_group(lf_fea, self.angRes_in)

        lf_fea = einops.rearrange(lf_fea, 'N c (u H) (v W) -> N c (H u) (W v)', u=u, v=v)
        res = self.upsample(lf_fea)  # [N, 3, 5H, 5W]
        res = einops.rearrange(res, 'N c (u H) (v W) -> N c (u H) (v W)', u=self.angRes_out, v=self.angRes_out)

        # warpNet frozen inference (no_grad), output shape also [N, 3, 5H, 5W]
        with torch.no_grad():
            warp_out = self.warp(img_source_orig)

        img_out = warp_out + res

        return img_out

class ResNet_SSR(nn.Module):
    def __init__(self):

        super(ResNet_SSR, self).__init__()

        # disparity
        self.conv0 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.res_group = res_group(64)
        self.fup1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=64, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )
        self.conv1 = nn.Conv2d(in_channels=64, out_channels=3, kernel_size=3, stride=1, padding=1)
        self.iup1 = nn.ConvTranspose2d(in_channels=3, out_channels=3, kernel_size=4, stride=2, padding=1)

    def forward(self, img_source):

        # Reshape to (B, u, v, h, w)
        lr_LF = einops.rearrange(img_source, "b c (u h) (v w) -> (b u v) c h w", u=5, v=5)

        # Bicubic upsample each view
        lr_LF = F.interpolate(
            lr_LF,
            size=(lr_LF.size(-2)*4, lr_LF.size(-1)*4),
            mode="bicubic",
            align_corners=False
        )
        lr_LF = einops.rearrange(lr_LF, "(b u v) c h w -> b c (u h) (v w)", u=5, v=5)

        img_source = einops.rearrange(img_source, 'N c (u H) (v W) -> (N u v) c H W', u=5, v=5)
        lf_fea = self.lrelu(self.conv0(img_source))  # [N*81,64,h,w]
        lf_fea = einops.rearrange(lf_fea, '(N u v) c H W -> N c (u H) (v W)', u=5, v=5)
        lf_fea = self.res_group(lf_fea, 5)
        lf_fea = einops.rearrange(lf_fea, 'N c (u H) (v W) -> (N u v) c H W', u=5, v=5)
        lf_fea = self.fup1(lf_fea)  # [B, 64, 4, 2H, 2W]
        lf_fea = self.lrelu(self.conv1(lf_fea))  # [B, 64, 4, 2H, 2W]
        lf_fea = self.iup1(lf_fea)
        img_out = einops.rearrange(lf_fea, '(N u v) c H W -> N c (u H) (v W)', u=5, v=5)
        img_out += lr_LF

        return img_out

class ResNet_RR(nn.Module):
    def __init__(self):

        super(ResNet_RR, self).__init__()

        # disparity
        self.conv0 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.res_group = res_group(64)
        self.conv1 = nn.Conv2d(in_channels=64, out_channels=3, kernel_size=3, stride=1, padding=1)

    def forward(self, img_source):

        img_source = einops.rearrange(img_source, 'N c (u H) (v W) -> (N u v) c H W', u=5, v=5) # [B, 64, 2, 2, H, W]
        lf_fea = self.lrelu(self.conv0(img_source))  # [N*81,64,h,w]
        lf_fea = einops.rearrange(lf_fea, '(N u v) c H W -> N c (u H) (v W)', u=5, v=5) # [B, 64, 4, H, W]
        lf_fea = self.res_group(lf_fea, 5)
        lf_fea = einops.rearrange(lf_fea, 'N c (u H) (v W) -> (N u v) c H W', u=5, v=5) # [B, 64, 2, 2, H, W]
        lf_fea = self.lrelu(self.conv1(lf_fea))  # [N*81,64,h,w]
        img_out = einops.rearrange(lf_fea, '(N u v) c H W -> N c (u H) (v W)', u=5, v=5) # [B, 64, 4, H, W]

        return img_out

class Resblocks(nn.Module):
    def __init__(self, fn):
        super(Resblocks, self).__init__()
        self.SAS_conv = SAS_conv(act='lrelu', fn=fn)
        self.SAC_conv = SAC_conv(act='lrelu', symmetry=True, max_k_size=3, fn=fn)

    def forward(self, lf_input):
        feat = self.SAS_conv(lf_input)
        res = self.SAC_conv(feat)
        res += lf_input
        return res

class res_group(nn.Module):
    def __init__(self, nf):
        super(res_group, self).__init__()

        alt_blocks = [Resblocks(nf) for _ in range(6)]
        self.alt_blocks = nn.Sequential(*alt_blocks)

    def forward(self, lf_fea, an):

        lf_fea = einops.rearrange(lf_fea, 'N c (u H) (v W) -> N c u v H W', u=an, v=an) # [B, 64, 2, 2, H, W]
        lf_fea = self.alt_blocks(lf_fea)
        lf_fea = einops.rearrange(lf_fea, ' N c u v H W -> N c (u H) (v W)') # [B, 64, 4, H, W]

        return lf_fea

class SAS_conv(nn.Module):
    def __init__(self, act='relu', fn=64):
        super(SAS_conv, self).__init__()

        self.init_indicator = 'relu'
        if act == 'relu':
            self.act = nn.ReLU(inplace=True)
            self.init_indicator = 'relu'
            a = 0
        elif act == 'lrelu':
            self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            self.init_indicator = 'leaky_relu'
            a = 0.2
        else:
            raise Exception("Wrong activation function!")

        self.spaconv = nn.Conv2d(in_channels=fn, out_channels=fn, kernel_size=3, stride=1, padding=1)
        init.kaiming_normal_(self.spaconv.weight, a, 'fan_in', self.init_indicator)
        init.constant_(self.spaconv.bias, 0.0)

        self.angconv = nn.Conv2d(in_channels=fn, out_channels=fn, kernel_size=3, stride=1, padding=1)
        init.kaiming_normal_(self.angconv.weight, a, 'fan_in', self.init_indicator)
        init.constant_(self.angconv.bias, 0.0)


    def forward(self, x):
        N, c, U, V, h, w = x.shape  # [N,c,U,V,h,w]
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
        x = x.view(N*U*V, c, h, w)

        out = self.act(self.spaconv(x))  # [N*U*V,c,h,w]
        out = out.view(N, U*V, c, h * w)
        out = torch.transpose(out, 1, 3).contiguous()
        out = out.view(N * h * w, c, U, V)  # [N*h*w,c,U,V]

        out = self.act(self.angconv(out))  # [N*h*w,c,U,V]
        out = out.view(N, h * w, c, U*V)
        out = torch.transpose(out, 1, 3).contiguous()
        out = out.view(N, U, V, c, h, w)  # [N,U,V,c,h,w]
        out = out.permute(0, 3, 1, 2, 4, 5).contiguous() # [N,c,U,V,h,w]
        return out


class SAC_conv(nn.Module):
    def __init__(self, act='relu', symmetry=True, max_k_size=3, fn=64):
        super(SAC_conv, self).__init__()

        self.init_indicator = 'relu'
        if act == 'relu':
            self.act = nn.ReLU(inplace=True)
            self.init_indicator = 'relu'
            a = 0
        elif act == 'lrelu':
            self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
            self.init_indicator = 'leaky_relu'
            a = 0.2
        else:
            raise Exception("Wrong activation function!")

        if symmetry:
            k_size_ang = max_k_size
            k_size_spa = max_k_size
        else:
            k_size_ang = max_k_size - 2
            k_size_spa = max_k_size

        self.verconv = nn.Conv2d(in_channels=fn, out_channels=fn, kernel_size=(k_size_ang, k_size_spa),
                                 stride=(1,1), padding=(k_size_ang // 2, k_size_spa // 2))
        init.kaiming_normal_(self.verconv.weight, a, 'fan_in', self.init_indicator)
        init.constant_(self.verconv.bias, 0.0)

        self.horconv = nn.Conv2d(in_channels=fn, out_channels=fn, kernel_size=(k_size_ang, k_size_spa),
                                 stride=(1,1), padding=(k_size_ang // 2, k_size_spa // 2))
        init.kaiming_normal_(self.horconv.weight, a, 'fan_in', self.init_indicator)
        init.constant_(self.horconv.bias, 0.0)


    def forward(self, x):
        N, c, U, V, h, w = x.shape  # [N,c,U,V,h,w]
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()
        x = x.view(N*V*w, c, U, h)

        out = self.act(self.verconv(x))  # [N*V*w,c,U,h]
        out = out.view(N, V * w, c, U * h)
        out = torch.transpose(out, 1, 3).contiguous()
        out = out.view(N * U * h, c, V, w)  # [N*U*h,c,V,w]

        out = self.act(self.horconv(out))  # [N*U*h,c,V,w]
        out = out.view(N, U * h, c, V * w)
        out = torch.transpose(out, 1, 3).contiguous()
        out = out.view(N, V, w, c, U, h)  # [N,V,w,c,U,h]
        out = out.permute(0, 3, 4, 1, 5, 2).contiguous() # [N,c,U,V,h,w]

        return out


class warpNet(nn.Module):
    def __init__(self):

        super(warpNet, self).__init__()

        an2 = 25

        # disparity
        self.disp_estimator = nn.Sequential(
            nn.Conv2d(4,16,kernel_size=7,stride=1,dilation=2,padding=6),
            nn.ReLU(inplace=True),
            nn.Conv2d(16,32,kernel_size=7,stride=1,dilation=2,padding=6),
            nn.ReLU(inplace=True),
            nn.Conv2d(32,64,kernel_size=5,stride=1,padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,64,kernel_size=5,stride=1,padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,an2,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(an2,an2,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(an2,an2,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(an2,an2,kernel_size=3,stride=1,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(an2,an2,kernel_size=3,stride=1,padding=1),
            )

        # LF
        self.lf_conv0 = nn.Sequential(
            nn.Conv2d(in_channels=12, out_channels=96, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def rgb_to_gray(rgb):  # rgb: [B,3,H,W] -> [B,1,H,W]
        # ITU-R BT.601 luma
        r, g, b = rgb[:,0:1], rgb[:,1:2], rgb[:,2:2+1]
        return 0.299*r + 0.587*g + 0.114*b

    def forward(self, img_source):
        """
        img_source: [B, 3, (2*H), (2*W)]  # 2x2 source light field tiled in spatial dims
        Output:
          lf_rgb: [B, 3, 5H, 5W]  # warped 5x5 LF in SAI layout
        """
        device = img_source.device
        an = 5
        an2 = 25

        # -------- 1) Unfold angular dimensions: 2x2 -> num_source=4, keep 3 RGB channels --------
        # img_source: [B, 3, (2H), (2W)] -> [B, 4, 3, H, W]
        src_rgb = einops.rearrange(
            img_source, 'b c (u h) (v w) -> b (u v) c h w', u=2, v=2
        )  # [B,4,3,H,W]
        B, num_source, _, H, W = src_rgb.shape  # num_source=4

        # -------- 2) Disparity estimation: convert 4 source views to grayscale, concat along channel --------
        # gray_stack: [B, 4, H, W] -> disp_target: [B, 25, H, W]
        gray_views = torch.cat(
            [self.rgb_to_gray(src_rgb[:, i]) for i in range(num_source)], dim=1
        )  # [B,4,H,W]
        disp_target = self.disp_estimator(gray_views)  # [B,25,H,W]

        # -------- 3) Select 2x2 source to 5x5 target indices (four corners) --------
        ind_all = torch.arange(an2, device=device).reshape(an, an)  # 0..24
        delt = 4  # 0,4,20,24
        ind_source = ind_all[0:an2:delt, 0:an2:delt].reshape(-1).to(torch.long)  # [4]

        # Pre-generate coordinate grid (B,H,W), matching align_corners=True
        XX = torch.arange(0, W, device=device).view(1, 1, W).expand(B, H, W).float()
        YY = torch.arange(0, H, device=device).view(1, H, 1).expand(B, H, W).float()

        # -------- 4) Build sampling grid for each (target, source) pair (shared across RGB) --------
        # grid: [B * 25 * 4, H, W, 2]
        grids = []
        for k_t in range(an2):
            ind_t = torch.tensor(k_t, device=device)
            ind_t_h = torch.div(ind_t, an, rounding_mode='floor').float()
            ind_t_w = (ind_t % an).float()

            disp = disp_target[:, k_t, :, :]  # [B,H,W], independent of RGB channels

            for k_s in range(num_source):
                ind_s = ind_source[k_s]
                ind_s_h = torch.div(ind_s, an, rounding_mode='floor').float()
                ind_s_w = (ind_s % an).float()

                # Target coordinates (pixel coordinate system)
                grid_w_t = XX + disp * (ind_t_w - ind_s_w)  # [B,H,W]
                grid_h_t = YY + disp * (ind_t_h - ind_s_h)  # [B,H,W]

                # Normalize to [-1,1], paired with align_corners=True
                grid_w_t_norm = 2.0 * grid_w_t / (W - 1) - 1.0
                grid_h_t_norm = 2.0 * grid_h_t / (H - 1) - 1.0

                grid_t = torch.stack((grid_w_t_norm, grid_h_t_norm), dim=3)  # [B,H,W,2]
                grids.append(grid_t)

        grid = torch.cat(grids, dim=0)  # [B*25*4, H, W, 2]

        # -------- 5) grid_sample all 3 RGB channels (same grid applied to 3 channels) --------
        # warp_in: [B*4, 3, H, W] -> repeat for each target 25 times -> [B*4*25, 3, H, W]
        warp_in = src_rgb.reshape(B * num_source, 3, H, W)
        warp_in = warp_in.repeat_interleave(an2, dim=0)  # Replicate for each target

        warp_out = F.grid_sample(
            warp_in, grid,
            mode='bilinear', padding_mode='border', align_corners=True
        )  # [B*25*4, 3, H, W]

        # Restore dimensions: [B, 25, 4, 3, H, W]
        warped_img_rgb = warp_out.view(B, an2, num_source, 3, H, W)

        # Take warp result from first source view as 5x5 LF output [B, 25, 3, H, W]
        lf_rgb = warped_img_rgb[:, :, 0, :, :, :]
        # Rearrange to SAI layout [B, 3, 5H, 5W], matching res shape in ResNet_ASR
        lf_rgb = einops.rearrange(
            lf_rgb, 'b (u v) c h w -> b c (u h) (v w)', u=an, v=an
        )

        return lf_rgb

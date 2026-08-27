
import math
import torch
from torch import nn
from torch.nn import init
from torch.nn import functional as F
from einops import rearrange
from DiffusionFreeGuidance.adapter_DA import ResNet_ASR, ResNet_SSR, ResNet_RR
from DiffusionFreeGuidance.gda_moe import GDA
from DiffusionFreeGuidance.tua_moe import TUA

# ============================================================
# Helpers: SAI <-> per-view <-> MacPI (U=V=5 fixed here)
# ============================================================
def sai_to_views(sai: torch.Tensor, U: int = 5, V: int = 5) -> torch.Tensor:
    """
    sai: (B, C, U*H, V*W)  ->  views: (B*U*V, C, H, W)
    """
    B, C, UH, VW = sai.shape
    assert UH % U == 0 and VW % V == 0
    H, W = UH // U, VW // V
    x = sai.view(B, C, U, H, V, W).permute(0, 2, 4, 1, 3, 5).contiguous()  # (B,U,V,C,H,W)
    return x.view(B * U * V, C, H, W)

def views_to_macpi(views: torch.Tensor, B: int, U: int = 5, V: int = 5) -> torch.Tensor:
    """
    views: (B*U*V, C, H, W) -> macpi: (B, C, U*H, V*W)
    """
    N, C, H, W = views.shape
    assert N == B * U * V, f"N={N}, expected {B}*{U}*{V}"
    x = views.view(B, U, V, C, H, W).permute(0, 3, 1, 4, 2, 5).contiguous()  # (B,C,U,H,V,W)
    return x.view(B, C, U * H, V * W)


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class TimeEmbedding(nn.Module):
    def __init__(self, T, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, d_model // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, d_model // 2, 2]
        emb = emb.view(T, d_model)

        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb, freeze=False),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        emb = self.timembedding(t)
        return emb




class DownSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(in_ch, in_ch, 5, stride=2, padding=2)

    def forward(self, x, temb, cemb=None):
        x = self.c1(x) + self.c2(x)
        return x


class UpSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.c = nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1)
        self.t = nn.ConvTranspose2d(in_ch, in_ch, 5, 2, 2, 1)

    def forward(self, x, temb, cemb=None):
        _, _, H, W = x.shape
        x = self.t(x)
        x = self.c(x)
        return x


class AttnBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, in_ch)
        self.proj_q = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_k = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_v = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x)
        q = self.proj_q(h)
        k = self.proj_k(h)
        v = self.proj_v(h)

        q = q.permute(0, 2, 3, 1).view(B, H * W, C)
        k = k.view(B, C, H * W)
        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        assert list(w.shape) == [B, H * W, H * W]
        w = F.softmax(w, dim=-1)

        v = v.permute(0, 2, 3, 1).view(B, H * W, C)
        h = torch.bmm(w, v)
        assert list(h.shape) == [B, H * W, C]
        h = h.view(B, H, W, C).permute(0, 3, 1, 2)
        h = self.proj(h)

        return x + h


#---------------------------------------------------------------------------------------------------------------------------------------
class PixelShuffle1D(nn.Module):
    """
    1D pixel shuffler
    Upscales the last dimension (i.e., W) of a tensor by reducing its channel length
    inout: x of size [b, factor*c, h, w]
    output: y of size [b, c, h, w*factor]
    """
    def __init__(self, factor):
        super(PixelShuffle1D, self).__init__()
        self.factor = factor

    def forward(self, x):
        b, fc, h, w = x.shape
        c = fc // self.factor
        x = x.contiguous().view(b, self.factor, c, h, w)
        x = x.permute(0, 2, 3, 4, 1).contiguous()           # b, c, h, w, factor
        y = x.view(b, c, h, w * self.factor)
        return y


def MacPI2SAI(x, angRes):
    out = []
    for i in range(angRes):
        out_h = []
        for j in range(angRes):
            out_h.append(x[:, :, i::angRes, j::angRes])
        out.append(torch.cat(out_h, 3))
    out = torch.cat(out, 2)
    return out


def SAI2MacPI(x, angRes):
    b, c, hu, wv = x.shape
    h, w = hu // angRes, wv // angRes
    tempU = []
    for i in range(h):
        tempV = []
        for j in range(w):
            tempV.append(x[:, :, i::h, j::w])
        tempU.append(torch.cat(tempV, dim=3))
    out = torch.cat(tempU, dim=2)
    return out

class DisentgBlock(nn.Module):
    def __init__(self, angRes, channels, out_ch):
        super(DisentgBlock, self).__init__()
        self.channels = channels
        self.out_ch = out_ch
        SpaChannel, AngChannel, EpiChannel = channels, channels//4, channels//2

        self.SpaConv = nn.Sequential(
            nn.Conv2d(channels, SpaChannel, kernel_size=3, stride=1, dilation=int(angRes), padding=int(angRes), bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(SpaChannel, SpaChannel, kernel_size=3, stride=1, dilation=int(angRes), padding=int(angRes), bias=False),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.AngConv = nn.Sequential(
            nn.Conv2d(channels, AngChannel, kernel_size=angRes, stride=angRes, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(AngChannel, angRes * angRes * AngChannel, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.PixelShuffle(angRes),
        )
        self.EPIConv = nn.Sequential(
            nn.Conv2d(channels, EpiChannel, kernel_size=[1, angRes * angRes], stride=[1, angRes], padding=[0, angRes * (angRes - 1)//2], bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(EpiChannel, angRes * EpiChannel, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            PixelShuffle1D(angRes),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(SpaChannel + AngChannel + 2 * EpiChannel, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, out_ch, kernel_size=3, stride=1, dilation=int(angRes), padding=int(angRes), bias=False),
        )
        if self.channels != self.out_ch:
            self.adjust = nn.Conv2d(channels, out_ch, kernel_size=1, stride=1)
        

    def forward(self, x):
        feaSpa = self.SpaConv(x)
        feaAng = self.AngConv(x)
        feaEpiH = self.EPIConv(x)
        feaEpiV = self.EPIConv(x.permute(0, 1, 3, 2).contiguous()).permute(0, 1, 3, 2)
        buffer = torch.cat((feaSpa, feaAng, feaEpiH, feaEpiV), dim=1)
        buffer = self.fuse(buffer)
        if self.channels == self.out_ch:
            return buffer + x
        else:
            return buffer + self.adjust(x)


#---------------------------------------------------------------------------------------------------------------------------------------
        
# (b c uh vw) -> (b c uh vw)
class DistgResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            Swish(),
            DisentgBlock(5, in_ch, out_ch),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tdim, out_ch),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_ch),
            Swish(),
            nn.Dropout(dropout),
            DisentgBlock(5, out_ch, out_ch),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0)
        else:
            self.shortcut = nn.Identity()
        if attn:
            self.attn = AttnBlock(out_ch)
        else:
            self.attn = nn.Identity()
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                init.xavier_uniform_(module.weight)
                #init.zeros_(module.bias)
        #init.xavier_uniform_(self.block2[-1].weight, gain=1e-5)

    def forward(self, x, temb):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None, None]
        h = self.block2(h)

        h = h + self.shortcut(x)
        h = self.attn(h)
        return h


class PositionEncoding(nn.Module):
    def __init__(self, temperature):
        super(PositionEncoding, self).__init__()
        self.temperature = temperature

    def forward(self, x, dim: list, token_dim):
        self.token_dim = token_dim
        assert len(x.size()) == 5, 'the object of position encoding requires 5-dim tensor! '
        grid_dim = torch.linspace(0, self.token_dim - 1, self.token_dim, dtype=torch.float32)
        grid_dim = 2 * (grid_dim // 2) / self.token_dim
        grid_dim = self.temperature ** grid_dim
        position = None
        for index in range(len(dim)):
            pos_size = [1, 1, 1, 1, 1, self.token_dim]
            length = x.size(dim[index])
            pos_size[dim[index]] = length

            pos_dim = (torch.linspace(0, length - 1, length, dtype=torch.float32).view(-1, 1) / grid_dim).to(x.device)
            pos_dim = torch.cat([pos_dim[:, 0::2].sin(), pos_dim[:, 1::2].cos()], dim=1)
            pos_dim = pos_dim.view(pos_size)

            if position is None:
                position = pos_dim
            else:
                position = position + pos_dim
            pass

        position = rearrange(position, 'b 1 a h w dim -> b dim a h w')

        return position / len(dim)

class DistgUNet(nn.Module):
    def __init__(self, T, ch, ch_mult, attn, num_res_blocks, dropout, mod, patchsize=96):
        super().__init__()
        assert all([i < len(ch_mult) for i in attn]), 'attn index out of bound'
        tdim = ch * 4
        self.time_embedding = TimeEmbedding(T, ch, tdim)
        self.angRes = 5
        self.patchsize = patchsize
        
        self.head = nn.Conv2d(3 + 3 + 16, ch, kernel_size=3, stride=1, dilation=self.angRes, padding=self.angRes)
        
        # Down blocks
        self.downblocks = nn.ModuleList()
        chs = [ch]  # record output channel when downsample for upsample
        now_ch = ch
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downblocks.append(DistgResBlock(
                    in_ch=now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
                now_ch = out_ch
                chs.append(now_ch)
            if i != len(ch_mult) - 1:
                self.downblocks.append(DownSample(now_ch))
                chs.append(now_ch)
        
        # Middle blocks
        self.middleblocks = nn.ModuleList([
            DistgResBlock(now_ch, now_ch, tdim, dropout, attn=True),
            DistgResBlock(now_ch, now_ch, tdim, dropout, attn=False),
        ])

        # Up blocks
        self.upblocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                self.upblocks.append(DistgResBlock(
                    in_ch=chs.pop() + now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
                now_ch = out_ch
            if i != 0:
                self.upblocks.append(UpSample(now_ch))
        assert len(chs) == 0

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            Swish(),
            nn.Conv2d(now_ch, 3, 3, stride=1, padding=1)
        )

        # =====================================================
        # ✅ GDA
        # =====================================================
        self.U = self.angRes
        self.V = self.angRes
        tdim = ch * 4  # already defined above, kept for clarity

        gda_kwargs = dict(in_ch=3, stem_ch=64, pyr_channels=(64, 128, 192, 256),
                          te_dim=tdim, num_experts=4, top_k=2, expert_hidden=128,
                          U=self.U, V=self.V)

        if mod == "SR":
            self.DA = ResNet_SSR()
            self.gda = GDA(**gda_kwargs)
            self._task_key = "SSR"
        elif mod == "AR":
            self.DA = ResNet_ASR()
            self.gda = GDA(**gda_kwargs)
            self._task_key = "ASR"
        elif mod == "RR":
            self.DA = ResNet_RR()
            self.gda = GDA(**gda_kwargs)
            self._task_key = "RR"

        self.tua = TUA(
            in_ch=256,
            pyr_channels=(256, 192, 128, 64),
            te_dim=ch * 4,
            U=self.U,
            V=self.V,
        )

        self.mod = mod

    def get_2d_pos_embedding(self, x, embeding_dim = 16):
        pos_encoding = PositionEncoding(temperature=10000)
        b,c,_,_ = x.shape
        x = rearrange(x, 'b c (u h) (v w) -> b c u v (h w)', u=5,v=5)
        pe = pos_encoding(x, dim=[2, 3], token_dim = embeding_dim)
        pe1 = pe.repeat(b,1,1,1,self.patchsize*self.patchsize).reshape(b, embeding_dim, self.angRes*self.patchsize, self.angRes*self.patchsize)
        
        return pe1
        
    def forward(self, x, t, condition):
        # Timestep embedding
        temb = self.time_embedding(t)
        
        # Position embedding
        pe = self.get_2d_pos_embedding(x)  # (b 16 uh vw)
        pe = SAI2MacPI(pe, self.angRes)
        
        # Downsampling
        x = SAI2MacPI(x, self.angRes)
        
        # Condition
        if condition is not None and self.mod == "RR":
            with torch.no_grad():
                c = self.DA(condition)
            c = SAI2MacPI(c, self.angRes)
            x = torch.cat([x, c, pe], dim=1) # (b 3+3+16 uh vw)
        elif condition is not None and self.mod == "SR":
            # with torch.no_grad():
            c = self.DA(condition)
            c = SAI2MacPI(c, self.angRes)
            x = torch.cat([x, c, pe], dim=1) # (b 3+3+16 uh vw)
        elif condition is not None and self.mod == "AR":
            with torch.no_grad():
                c = self.DA(condition)

            if (not self.training) and (condition is not None):
                # h: [B, C, (U*H), (V*W)] with U=V=self.angRes (e.g., 5)
                # --------------------------------------------------------------------------- #
                # condition: [B, C, (2*H), (2*W)] -> TL, TR, BL, BR
                U = V = self.angRes
                B, C, UH, VW = c.shape
                H = UH // U
                W = VW // V

                # 2x2 slices from condition
                cH = condition.shape[2] // 2
                cW = condition.shape[3] // 2

                # avoid in-place on autograd graph
                c_out = c.clone()
                # top-left -> (0,0)
                c_out[:, :, 0:H, 0:W] = condition[:, :, 0:cH, 0:cW]
                # top-right -> (0, V-1)
                c_out[:, :, 0:H, (V-1)*W: V*W] = condition[:, :, 0:cH, cW:2*cW]
                # bottom-left -> (U-1, 0)
                c_out[:, :, (U-1)*H: U*H, 0:W] = condition[:, :, cH:2*cH, 0:cW]
                # bottom-right -> (U-1, V-1)
                c_out[:, :, (U-1)*H: U*H, (V-1)*W: V*W] = condition[:, :, cH:2*cH, cW:2*cW]
                c = c_out
                # --------------------------------------------------------------------------- #
            # save_tiles_as_images(condition, out_dir=f"debug_tiles_inp{1:03d}", prefix=f"inp_b{1:03d}", auto_normalize=False)
            c = SAI2MacPI(c, self.angRes)
            x = torch.cat([x, c, pe], dim=1) # (b 3+3+16 uh vw)
        else:
            try:                
                c = SAI2MacPI(condition, self.angRes)
                x = torch.cat([x, c, pe], dim=1) # (b 3+3+16 uh vw)
            except:
                c = torch.zeros((x.shape[0], 3, x.shape[2], x.shape[3])).cuda()
                x = torch.cat([x, c, pe], dim=1)

        # Norm
        h = self.head(x)
        hs = [h]

        # =====================================================
        # ✅ Build InjectionMoE embeds (MacPI shapes)
        # =====================================================
        B = h.shape[0]
        U, V = self.U, self.V

        # select task-specific GDA and run
        task_key = self._task_key
        # condition is already in SAI layout; convert to MacPI for GDA input
        cond_sai = MacPI2SAI(c, self.angRes)  # (B,3,U*H,V*W) SAI
        embeds_views, lb_loss = self.gda(cond_sai, temb, task_key)
        embeds = [views_to_macpi(ev, B=B, U=U, V=V) for ev in embeds_views]
        # embeds[0]: (B,64,  320,320)
        # embeds[1]: (B,128, 160,160)
        # embeds[2]: (B,192,  80, 80)
        # embeds[3]: (B,256,  40, 40)
            
        for idx, layer in enumerate(self.downblocks):
            h = layer(h, temb)

            if idx == 3:
                h = h + embeds[0]   # (B, 64, 320, 320)
            elif idx == 8:
                h = h + embeds[1]   # (B,128, 160, 160)
            elif idx == 13:
                h = h + embeds[2]   # (B,192, 80, 80)
            elif idx == 18:
                h = h + embeds[3]   # (B,256, 40, 40)
            hs.append(h)

        # Middle
        for layer in self.middleblocks:
            h = layer(h, temb)
        
        # Upsampling
        # TUA: bottleneck feature (MacPI) -> per-view for TUA input
        h_views = sai_to_views(MacPI2SAI(h, self.angRes), U=U, V=V)  # (N,256,h,w)
        tua_feats, tua_lb = self.tua(h_views, temb, task_key)
        # tua_feats[i]: (N, C_i, H_i, W_i) per-view -> convert to MacPI
        tua_embeds = [views_to_macpi(f, B=B, U=U, V=V) for f in tua_feats]

        for idx, layer in enumerate(self.upblocks):
            if isinstance(layer, DistgResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb)
            if idx == 5:
                h = h + tua_embeds[0]
            elif idx == 11:
                h = h + tua_embeds[1]
            elif idx == 17:
                h = h + tua_embeds[2]
            elif idx == 22:
                h = h + tua_embeds[3]
        h = self.tail(h)
        h = MacPI2SAI(h, self.angRes)


        assert len(hs) == 0
        return h
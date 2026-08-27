"""
GDA: Geometry-aware Downsampling Adapter
- Task-specific MoE: SSR / ASR / RR each have independent expert pools
- Router branches: TimeMLP(TE), H-EPI MLP(h), V-EPI MLP(h), PoolingMLP(h)
  logits = RouteMLP([t, gh, gv, p])
- Inserted at each encoder level of the diffusion U-Net downsampling path
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

TASKS = ("SSR", "ASR", "RR")


class ExpertMLP2d(nn.Module):
    def __init__(self, ch: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, hidden, 1), nn.GELU(), nn.Conv2d(hidden, ch, 1)
        )

    def forward(self, x):
        return self.net(x)


class GDARouter(nn.Module):
    """
    Router with four branches:
      t  = TimeMLP(TE)
      gh = H-EPI MLP(h)   -- horizontal parallax (V direction)
      gv = V-EPI MLP(h)   -- vertical parallax   (U direction)
      p  = PoolingMLP(h)
      logits = RouteMLP([t, gh, gv, p])
    """
    def __init__(self, ch: int, te_dim: int, num_experts: int,
                 U: int, V: int, branch_dim: int = 32):
        super().__init__()
        self.U, self.V = U, V

        self.time_mlp = nn.Sequential(
            nn.Linear(te_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        self.pool_mlp = nn.Sequential(
            nn.Linear(ch, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        # H-EPI: captures horizontal parallax by aggregating over V views
        self.h_epi_mlp = nn.Sequential(
            nn.Linear(V, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        # V-EPI: captures vertical parallax by aggregating over U views
        self.v_epi_mlp = nn.Sequential(
            nn.Linear(U, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        self.route_mlp = nn.Sequential(
            nn.Linear(4 * branch_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, num_experts),
        )

    def forward(self, h: torch.Tensor, te: torch.Tensor, B: int) -> torch.Tensor:
        """
        h:  (N=B*U*V, C, H, W)
        te: (B, te_dim)
        returns logits: (N, num_experts)
        """
        N, C, Hs, Ws = h.shape
        U, V = self.U, self.V

        # pooling branch: (N, C) -> (N, bd)
        p = self.pool_mlp(h.mean(dim=(2, 3)))

        # time branch: (B, te_dim) -> broadcast to (N, bd)
        t = self.time_mlp(te)[:, None, :].expand(B, U * V, -1).reshape(N, -1)

        hv = h.view(B, U, V, C, Hs, Ws)

        # H-EPI: mean over C,W -> (B,U,V,Hs); MLP over V dim
        rh = hv.mean(dim=(3, 5)).permute(0, 1, 3, 2).reshape(B * U * Hs, V)   # (B*U*Hs, V)
        gh = self.h_epi_mlp(rh).view(B, U, Hs, -1).mean(dim=2)                # (B, U, bd)
        gh = gh[:, :, None, :].expand(B, U, V, -1).reshape(N, -1)             # (N, bd)

        # V-EPI: mean over C,H -> (B,U,V,Ws); MLP over U dim
        rv = hv.mean(dim=(3, 4)).permute(0, 2, 3, 1).reshape(B * V * Ws, U)   # (B*V*Ws, U)
        gv = self.v_epi_mlp(rv).view(B, V, Ws, -1).mean(dim=2)                # (B, V, bd)
        gv = gv[:, None, :, :].expand(B, U, V, -1).reshape(N, -1)             # (N, bd)

        return self.route_mlp(torch.cat([t, gh, gv, p], dim=-1))               # (N, E)


class GDAMoEBlock(nn.Module):
    """Task-specific MoE block. Soft MoE in train, top-k sparse in eval."""
    def __init__(self, ch: int, te_dim: int, num_experts: int, top_k: int,
                 expert_hidden: int, U: int, V: int, branch_dim: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.experts = nn.ModuleList(
            [ExpertMLP2d(ch, expert_hidden) for _ in range(num_experts)]
        )
        self.router = GDARouter(ch, te_dim, num_experts, U, V, branch_dim)

    def forward(self, x: torch.Tensor, te: torch.Tensor, B: int
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(x)
        probs = F.softmax(self.router(h, te, B), dim=-1)               # (N, E)
        lb_loss = (probs.mean(0) ** 2).sum() * self.num_experts

        if self.training:
            out = sum(
                probs[:, e].view(-1, 1, 1, 1) * self.experts[e](h)
                for e in range(self.num_experts)
            )
        else:
            topk_val, topk_idx = torch.topk(probs, self.top_k, dim=-1)
            topk_val = topk_val / topk_val.sum(-1, keepdim=True).clamp_min(1e-8)
            out = torch.zeros_like(h)
            for k in range(self.top_k):
                w = topk_val[:, k].view(-1, 1, 1, 1)
                for e in range(self.num_experts):
                    mask = topk_idx[:, k] == e
                    if mask.any():
                        out[mask] += w[mask] * self.experts[e](h[mask])

        return x + out, lb_loss


class GDALevel(nn.Module):
    """One encoder level: optional stride-2 downsample + task-specific MoE."""
    def __init__(self, in_ch: int, out_ch: int, te_dim: int,
                 num_experts: int, top_k: int, expert_hidden: int,
                 U: int, V: int, branch_dim: int, downsample: bool = True):
        super().__init__()
        self.down = (
            nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1) if downsample
            else (nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity())
        )
        self.act = nn.SiLU()
        kw = dict(ch=out_ch, te_dim=te_dim, num_experts=num_experts, top_k=top_k,
                  expert_hidden=expert_hidden, U=U, V=V, branch_dim=branch_dim)
        self.moe_blocks = nn.ModuleDict({task: GDAMoEBlock(**kw) for task in TASKS})

    def forward(self, x: torch.Tensor, te: torch.Tensor, task: str, B: int
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.moe_blocks[task](self.act(self.down(x)), te, B)


class GDA(nn.Module):
    """
    Geometry-aware Downsampling Adapter.

    Input:
      lf_sai: (B, C_in, U*H, V*W)  SAI layout
      te:     (B, te_dim)           time embedding from diffusion U-Net
      task:   str in {"SSR", "ASR", "RR"}

    Output:
      feats:   [f1, f2, f3, f4]  each (B*U*V, C_i, H_i, W_i)
      lb_loss: scalar
    """
    def __init__(
        self,
        in_ch: int = 3,
        stem_ch: int = 64,
        pyr_channels: Tuple[int, int, int, int] = (64, 128, 192, 256),
        te_dim: int = 256,
        num_experts: int = 4,
        top_k: int = 2,
        expert_hidden: int = 128,
        U: int = 5,
        V: int = 5,
        branch_dim: int = 32,
    ):
        super().__init__()
        self.U, self.V = U, V
        c1, c2, c3, c4 = pyr_channels

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, stem_ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(stem_ch, stem_ch, 3, padding=1),
        )

        kw = dict(te_dim=te_dim, num_experts=num_experts, top_k=top_k,
                  expert_hidden=expert_hidden, U=U, V=V, branch_dim=branch_dim)
        self.level1 = GDALevel(stem_ch, c1, downsample=False, **kw)
        self.level2 = GDALevel(c1,      c2, downsample=True,  **kw)
        self.level3 = GDALevel(c2,      c3, downsample=True,  **kw)
        self.level4 = GDALevel(c3,      c4, downsample=True,  **kw)

    def forward(self, lf_sai: torch.Tensor, te: torch.Tensor, task: str
                ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        B, C, UH, VW = lf_sai.shape
        U, V = self.U, self.V
        H, W = UH // U, VW // V

        # SAI -> per-view: (B*U*V, C, H, W)
        x = lf_sai.view(B, C, U, H, V, W).permute(0, 2, 4, 1, 3, 5).reshape(B * U * V, C, H, W)
        x = self.stem(x)

        lb = 0.0
        f1, lb1 = self.level1(x,  te, task, B); lb = lb + lb1
        f2, lb2 = self.level2(f1, te, task, B); lb = lb + lb2
        f3, lb3 = self.level3(f2, te, task, B); lb = lb + lb3
        f4, lb4 = self.level4(f3, te, task, B); lb = lb + lb4

        return [f1, f2, f3, f4], lb


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    B, U, V, H, W = 1, 5, 5, 64, 64
    model = GDA(te_dim=256, U=U, V=V).eval()
    lf = torch.randn(B, 3, U * H, V * W)
    te = torch.randn(B, 256)
    for task in TASKS:
        feats, lb = model(lf, te, task)
        print(f"[{task}]", [tuple(f.shape) for f in feats], f"lb={lb:.4f}")
    tot, tr = count_parameters(model)
    print(f"Total: {tot/1e6:.3f}M  Trainable: {tr/1e6:.3f}M")

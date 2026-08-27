"""
TUA: Task-collaborative Upsampling Adapter
- Task-shared MoE: SSR / ASR / RR share the same expert pool and router
- Router branches: TimeMLP(TE), DegradationMLP(DE), TaskMLP(z_task)
  logits = RouteMLP([t, d, m])
- z_task: learnable task embeddings initialized from CLIP text features
- Inserted at each decoder level of the diffusion U-Net upsampling path
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

TASKS = ("SSR", "ASR", "RR")
TASK2IDX = {t: i for i, t in enumerate(TASKS)}


# ─── helpers ────────────────────────────────────────────────────────────────

def _get_clip_text_features(prompts: List[str], dim: int) -> torch.Tensor:
    """
    Try to init task embeddings from CLIP; fall back to random if unavailable.
    Returns (len(prompts), dim) float32 tensor.
    """
    try:
        import clip
        model, _ = clip.load("ViT-B/32", device="cpu")
        with torch.no_grad():
            tokens = clip.tokenize(prompts)
            feats = model.encode_text(tokens).float()          # (N, 512)
        if feats.shape[1] != dim:
            feats = nn.Linear(feats.shape[1], dim, bias=False)(feats)
        return feats.detach()
    except Exception:
        return torch.randn(len(prompts), dim)


class ExpertMLP2d(nn.Module):
    def __init__(self, ch: int, hidden: int):
        super().__init__()
        last = nn.Conv2d(hidden, ch, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(nn.Conv2d(ch, hidden, 1), nn.GELU(), last)

    def forward(self, x):
        return self.net(x)


# ─── shared router ──────────────────────────────────────────────────────────

class TUARouter(nn.Module):
    """
    Shared router for all tasks.
      t = TimeMLP(TE)
      d = DegradationMLP(DE)
      m = TaskMLP(z_task)
      logits = RouteMLP([t, d, m])
    """
    def __init__(self, ch: int, te_dim: int, de_dim: int, task_emb_dim: int,
                 num_experts: int, branch_dim: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(te_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        self.deg_mlp = nn.Sequential(
            nn.Linear(de_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        self.task_mlp = nn.Sequential(
            nn.Linear(task_emb_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
        )
        self.route_mlp = nn.Sequential(
            nn.Linear(3 * branch_dim, branch_dim), nn.SiLU(),
            nn.Linear(branch_dim, num_experts),
        )

    def forward(self, te: torch.Tensor, de: torch.Tensor,
                z_task: torch.Tensor) -> torch.Tensor:
        """
        te:     (N, te_dim)
        de:     (N, de_dim)
        z_task: (N, task_emb_dim)
        returns logits: (N, num_experts)
        """
        t = self.time_mlp(te)
        d = self.deg_mlp(de)
        m = self.task_mlp(z_task)
        return self.route_mlp(torch.cat([t, d, m], dim=-1))


# ─── shared MoE block ───────────────────────────────────────────────────────

class TUAMoEBlock(nn.Module):
    """
    Task-shared MoE block.
    All tasks use the same experts and router.
    Soft MoE in train, top-k sparse in eval.
    """
    def __init__(self, ch: int, te_dim: int, de_dim: int, task_emb_dim: int,
                 num_experts: int, top_k: int, expert_hidden: int,
                 branch_dim: int = 32):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.experts = nn.ModuleList(
            [ExpertMLP2d(ch, expert_hidden) for _ in range(num_experts)]
        )
        self.router = TUARouter(ch, te_dim, de_dim, task_emb_dim,
                                num_experts, branch_dim)
        # degradation feature extractor: pool spatial dims of feature map
        self.de_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, de_dim),
        )

    def forward(self, x: torch.Tensor, te: torch.Tensor,
                z_task: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x:      (N, C, H, W)
        te:     (N, te_dim)
        z_task: (N, task_emb_dim)
        """
        h = self.norm(x)

        # degradation feature from current decoder feature map
        de = self.de_proj(h)                                    # (N, de_dim)

        logits = self.router(te, de, z_task)
        probs = F.softmax(logits, dim=-1)                       # (N, E)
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

        # return x + out, lb_loss
        return out, lb_loss


# ─── upsampling level ────────────────────────────────────────────────────────

class TUALevel(nn.Module):
    """One decoder level: MoE block + optional bilinear upsample."""
    def __init__(self, in_ch: int, out_ch: int, te_dim: int, de_dim: int,
                 task_emb_dim: int, num_experts: int, top_k: int,
                 expert_hidden: int, branch_dim: int, upsample: bool = True):
        super().__init__()
        self.up = (
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
            ) if upsample
            else (nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity())
        )
        self.act = nn.SiLU()
        self.moe = TUAMoEBlock(out_ch, te_dim, de_dim, task_emb_dim,
                               num_experts, top_k, expert_hidden, branch_dim)

    def forward(self, x: torch.Tensor, te: torch.Tensor,
                z_task: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.act(self.up(x))
        return self.moe(x, te, z_task)


# ─── TUA main module ─────────────────────────────────────────────────────────

class TUA(nn.Module):
    """
    Task-collaborative Upsampling Adapter.

    Input:
      feat:   (N=B*U*V, C_in, H, W)  deepest encoder/bottleneck feature (per-view)
      te:     (B, te_dim)             time embedding from diffusion U-Net
      task:   str in {"SSR", "ASR", "RR"}

    Output:
      feats:   [f1, f2, f3, f4]  progressively upsampled, each (N, C_i, H_i, W_i)
      lb_loss: scalar
    """
    def __init__(
        self,
        in_ch: int = 256,
        pyr_channels: Tuple[int, int, int, int] = (192, 128, 64, 64),
        te_dim: int = 256,
        de_dim: int = 64,
        task_emb_dim: int = 64,
        num_experts: int = 9,
        top_k: int = 3,
        expert_hidden: int = 128,
        U: int = 5,
        V: int = 5,
        branch_dim: int = 32,
        task_prompts: Tuple[str, ...] = ("super-resolution", "angular super-resolution", "reflection removal"),
    ):
        super().__init__()
        self.U, self.V = U, V

        # learnable task embeddings, CLIP-initialized
        raw = _get_clip_text_features(list(task_prompts), task_emb_dim)  # (3, task_emb_dim)
        self.task_emb = nn.Embedding(len(TASKS), task_emb_dim)
        self.task_emb.weight = nn.Parameter(raw)

        # te broadcast projection: (B, te_dim) -> (N, te_dim) handled in forward
        # de_dim is derived inside each MoEBlock from the feature map

        c1, c2, c3, c4 = pyr_channels
        kw = dict(te_dim=te_dim, de_dim=de_dim, task_emb_dim=task_emb_dim,
                  num_experts=num_experts, top_k=top_k, expert_hidden=expert_hidden,
                  branch_dim=branch_dim)

        self.level1 = TUALevel(in_ch, c1, upsample=True,  **kw)
        self.level2 = TUALevel(c1,    c2, upsample=True,  **kw)
        self.level3 = TUALevel(c2,    c3, upsample=True,  **kw)
        self.level4 = TUALevel(c3,    c4, upsample=False, **kw)

    def forward(self, feat: torch.Tensor, te: torch.Tensor, task: str
                ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        feat: (N=B*U*V, C_in, H, W)
        te:   (B, te_dim)
        """
        N = feat.shape[0]
        B = N // (self.U * self.V)

        # broadcast te to per-view: (B, te_dim) -> (N, te_dim)
        te_n = te[:, None, :].expand(B, self.U * self.V, -1).reshape(N, -1)

        # task embedding: scalar index -> (1, task_emb_dim) -> (N, task_emb_dim)
        idx = torch.tensor(TASK2IDX[task], device=feat.device)
        z_task = self.task_emb(idx).unsqueeze(0).expand(N, -1)  # (N, task_emb_dim)

        lb = 0.0
        f1, lb1 = self.level1(feat, te_n, z_task); lb = lb + lb1
        f2, lb2 = self.level2(f1,   te_n, z_task); lb = lb + lb2
        f3, lb3 = self.level3(f2,   te_n, z_task); lb = lb + lb3
        f4, lb4 = self.level4(f3,   te_n, z_task); lb = lb + lb4

        return [f1, f2, f3, f4], lb


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    B, U, V = 1, 5, 5
    N = B * U * V
    te_dim = 256

    model = TUA(in_ch=256, pyr_channels=(192, 128, 64, 64),
                te_dim=te_dim, U=U, V=V).eval()

    feat = torch.randn(N, 256, 8, 8)   # deepest bottleneck feature
    te   = torch.randn(B, te_dim)

    for task in TASKS:
        feats, lb = model(feat, te, task)
        print(f"[{task}]", [tuple(f.shape) for f in feats], f"lb={lb:.4f}")

    tot, tr = count_parameters(model)
    print(f"Total: {tot/1e6:.3f}M  Trainable: {tr/1e6:.3f}M")

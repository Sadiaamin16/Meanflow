"""Networks for MeanFlow.

- `DiT`: the paper's backbone (DiT / ViT with adaLN-Zero conditioning, App. A). The two time
  variables are embedded separately (sinusoidal positional embedding + 2-layer MLP) and summed.
  By default the network is conditioned on (t, t - r), the paper's best choice (Tab. 1c).
- `MLP`: a small residual MLP for 2D toy data, using the same time conditioning.

All networks are called as net(z, r, t, y) and return u with the same shape as z.
Attention is written out explicitly (no fused kernels) so torch.func.jvp works everywhere.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000.0, scale=1000.0):
    """Sinusoidal embedding of a scalar in [0, 1], multiplied by `scale` first (DiT uses 1000)."""
    half = dim // 2
    dtype = t.dtype if t.is_floating_point() else torch.float32
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=dtype) / half)
    args = (t.to(dtype) * scale)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimeEmbedder(nn.Module):
    def __init__(self, hidden, freq_dim=256, scale=1000.0):
        super().__init__()
        self.freq_dim, self.scale = freq_dim, scale
        self.mlp = nn.Sequential(nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        return self.mlp(timestep_embedding(t, self.freq_dim, scale=self.scale))


class TwoTimeEmbedder(nn.Module):
    """Embeds (r, t) according to `mode`: "t,t-r" (default), "t,r", "t,r,t-r", or "t-r"."""

    def __init__(self, hidden, mode="t,t-r", scale=1000.0):
        super().__init__()
        self.mode = mode
        n = len(mode.split(","))
        self.embs = nn.ModuleList([TimeEmbedder(hidden, scale=scale) for _ in range(n)])

    def forward(self, r, t):
        vals = {"t": t, "r": r, "t-r": t - r}
        return sum(emb(vals[k]) for emb, k in zip(self.embs, self.mode.split(",")))


# ---------------------------------------------------------------------------- DiT


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        x = attn.softmax(dim=-1) @ v
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class DiTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(approximate="tanh"), nn.Linear(h, dim))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(c).chunk(6, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x


class FinalLayer(nn.Module):
    def __init__(self, dim, patch, out_ch):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, patch * patch * out_ch)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(self, x, c):
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm(x), shift, scale))


def sincos_pos_embed(dim, grid):
    """Fixed 2D sin-cos positional embedding, shape (grid*grid, dim)."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (torch.arange(d // 2, dtype=torch.float64) / (d / 2.0))
        out = pos.reshape(-1)[:, None].double() * omega[None]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    gy, gx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    return torch.cat([one_d(dim // 2, gy), one_d(dim // 2, gx)], dim=1).float()


class DiT(nn.Module):
    """DiT with adaLN-Zero, conditioned on two times and (optionally) a class label.

    Presets (from the paper, Tab. 4): B = depth 12, dim 768, heads 12; M = 16/1024/16;
    L = 24/1024/16; XL = 28/1152/16. For CPU tests / small GPUs use something like
    depth 6, dim 256, heads 4.
    """

    def __init__(self, img_size=32, patch=2, in_ch=3, dim=384, depth=12, heads=6,
                 num_classes=None, time_cond="t,t-r", mlp_ratio=4.0, time_scale=1.0):
        super().__init__()
        self.in_ch, self.patch, self.img_size = in_ch, patch, img_size
        self.grid = img_size // patch
        self.x_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.register_buffer("pos", sincos_pos_embed(dim, self.grid)[None], persistent=False)
        self.t_embed = TwoTimeEmbedder(dim, time_cond, time_scale)
        self.num_classes = num_classes
        if num_classes is not None:
            self.y_embed = nn.Embedding(num_classes + 1, dim)  # last index = null class (CFG)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.final = FinalLayer(dim, patch, in_ch)
        self._init()

    def _init(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        w = self.x_embed.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_embed.bias)
        if self.num_classes is not None:
            nn.init.normal_(self.y_embed.weight, std=0.02)
        for emb in self.t_embed.embs:
            nn.init.normal_(emb.mlp[0].weight, std=0.02)
            nn.init.normal_(emb.mlp[2].weight, std=0.02)
        # adaLN-Zero: zero the modulation and output layers
        for blk in self.blocks:
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.zeros_(blk.adaLN[-1].bias)
        nn.init.zeros_(self.final.adaLN[-1].weight)
        nn.init.zeros_(self.final.adaLN[-1].bias)
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    def unpatchify(self, x):
        B, p, c, g = x.shape[0], self.patch, self.in_ch, self.grid
        x = x.reshape(B, g, g, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, c, g * p, g * p)

    def forward(self, z, r, t, y=None):
        x = self.x_embed(z).flatten(2).transpose(1, 2) + self.pos
        c = self.t_embed(r, t)
        if self.num_classes is not None:
            if y is None:
                y = torch.full((z.shape[0],), self.num_classes, device=z.device, dtype=torch.long)
            c = c + self.y_embed(y)
        for blk in self.blocks:
            x = blk(x, c)
        return self.unpatchify(self.final(x, c))


# ---------------------------------------------------------------------------- toy MLP


class MLP(nn.Module):
    """Residual MLP for low-dimensional (e.g. 2D) data."""

    def __init__(self, data_dim=2, hidden=256, depth=4, time_cond="t,t-r", time_scale=1.0):
        super().__init__()
        self.inp = nn.Linear(data_dim, hidden)
        self.t_embed = TwoTimeEmbedder(hidden, time_cond, time_scale)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(depth)
        ])
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, data_dim))

    def forward(self, z, r, t, y=None):
        h = self.inp(z)
        c = self.t_embed(r, t)
        for blk in self.blocks:
            h = h + blk(h + c)
        return self.out(h)

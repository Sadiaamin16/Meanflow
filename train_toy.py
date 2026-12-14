"""2D toy experiment: MeanFlow vs. Flow Matching under 1-step sampling.

Reproduces the spirit of Tab. 1a on a 2D dataset: with ratio_r_neq_t = 0 the objective is plain
Flow Matching, and its 1-step samples collapse toward the data mean; MeanFlow (ratio > 0) gives
good 1-step samples. Runs in a few minutes on a CPU.

    python train_toy.py --out results/toy --steps 20000
"""

import argparse
import copy
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from meanflow import MeanFlow, MeanFlowConfig
from models import MLP


def sample_data(name, n, device):
    if name == "checkerboard":
        x1 = torch.rand(n, device=device) * 4 - 2
        x2 = torch.rand(n, device=device) - torch.randint(0, 2, (n,), device=device).float() * 2
        x2 = x2 + (torch.floor(x1) % 2)
        return torch.stack([x1, x2], 1) * 1.0
    if name == "moons":
        t = torch.rand(n, device=device) * math.pi
        which = torch.randint(0, 2, (n,), device=device)
        x = torch.where(which == 0, torch.cos(t), 1 - torch.cos(t))
        y = torch.where(which == 0, torch.sin(t), 0.5 - torch.sin(t))
        pts = torch.stack([x - 0.5, y - 0.25], 1) * 1.5
        return pts + 0.05 * torch.randn_like(pts)
    if name == "gaussians":  # 8 gaussians on a circle
        ang = torch.randint(0, 8, (n,), device=device).float() * (2 * math.pi / 8)
        c = torch.stack([torch.cos(ang), torch.sin(ang)], 1) * 2.0
        return c + 0.1 * torch.randn(n, 2, device=device)
    raise ValueError(name)



def swd(a, b, n_proj=256):
    """Sliced Wasserstein distance between two point clouds (lower is better)."""
    d = a.shape[1]
    proj = torch.randn(d, n_proj)
    proj = proj / proj.norm(dim=0, keepdim=True)
    pa = (a @ proj).sort(dim=0).values
    pb = (b @ proj).sort(dim=0).values
    return (pa - pb).abs().mean().item()


def train(args, ratio, device):
    torch.manual_seed(args.seed)
    net = MLP(2, args.hidden, args.depth, time_scale=args.time_scale).to(device)
    ema = copy.deepcopy(net).eval()
    cfg = MeanFlowConfig(time_sampler="lognorm", time_mu=args.mu, time_sigma=args.sigma,
                         ratio_r_neq_t=ratio, adaptive_p=args.p)
    mf = MeanFlow(cfg)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x = sample_data(args.data, args.batch, device)
        loss, logs = mf.loss(net, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - args.ema)
        if step % 1000 == 0:
            print(f"[ratio={ratio}] step {step} loss {logs['loss']:.4f} mse {logs['mse']:.4f}", flush=True)
    return ema, mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="checkerboard", choices=["checkerboard", "moons", "gaussians"])
    ap.add_argument("--out", default="results/toy")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--mu", type=float, default=-0.4)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=0.0, help="adaptive loss power (0 = plain L2; works best in 2D)")
    ap.add_argument("--ratios", default="0.0,0.25,0.75", help="ratios of r!=t to compare; 0 = Flow Matching")
    ap.add_argument("--time-scale", type=float, default=1.0, help="t is multiplied by this before the sinusoidal embedding")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ratios = [float(r) for r in args.ratios.split(",")]
    n_eval = 20000
    real = sample_data(args.data, n_eval, "cpu")
    noise = torch.randn(n_eval, 2)
    step_list = [1, 2, 4]
    fig, axes = plt.subplots(len(ratios), len(step_list) + 1, figsize=(3.2 * (len(step_list) + 1), 3.2 * len(ratios)))
    axes = np.atleast_2d(axes)
    metrics = {}
    for i, ratio in enumerate(ratios):
        ema, mf = train(args, ratio, device)
        ema.cpu()
        name = "Flow Matching (r=t always)" if ratio == 0 else f"MeanFlow ({int(ratio*100)}% r!=t)"
        axes[i, 0].scatter(real[:5000, 0], real[:5000, 1], s=1, c="tab:red")
        axes[i, 0].set_title("data" if i == 0 else "")
        axes[i, 0].set_ylabel(name, fontsize=9)
        metrics[name] = {}
        for j, s in enumerate(step_list):
            x = mf.sample(ema, (n_eval, 2), steps=s, noise=noise)
            d = swd(x, real)
            metrics[name][f"{s}-step SWD"] = round(d, 4)
            axes[i, j + 1].scatter(x[:5000, 0], x[:5000, 1], s=1)
            axes[i, j + 1].set_title(f"{s}-NFE, SWD={d:.3f}", fontsize=9)
        for ax in axes[i]:
            ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xticks([]); ax.set_yticks([])
        torch.save(ema.state_dict(), os.path.join(args.out, f"mlp_ratio{ratio}.pt"))
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, f"toy_{args.data}.png"), dpi=110)
    with open(os.path.join(args.out, f"toy_{args.data}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

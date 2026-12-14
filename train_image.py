"""Train a MeanFlow DiT on MNIST or CIFAR-10 (pixel space, 1-NFE generation).

Examples
--------
# quick CPU smoke test
python train_image.py --dataset mnist --model tiny --steps 500 --batch 64

# MNIST, class-conditional with 1-NFE CFG (single GPU, ~1 hour)
python train_image.py --dataset mnist --model small --steps 50000 --batch 128 --cfg-omega 1.0 --cfg-kappa 0.5

# CIFAR-10, class-conditional (single GPU; longer is better)
python train_image.py --dataset cifar10 --model base --steps 200000 --batch 128 --lr 1e-4 \
    --ratio 0.25 --mu -0.4 --sigma 1.0 --p 1.0 --cfg-omega 1.0 --cfg-kappa 0.5

# CIFAR-10 unconditional with the paper's CIFAR hyperparameters (App. A)
python train_image.py --dataset cifar10 --model base --uncond --ratio 0.75 --mu -2.0 --sigma 2.0 --p 0.75 \
    --lr 6e-4 --warmup 10000 --beta2 0.999 --ema 0.99995
"""

import argparse
import copy
import json
import os
import time

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from meanflow import MeanFlow, MeanFlowConfig
from models import DiT

PRESETS = {
    # name: (dim, depth, heads)
    "tiny": (128, 4, 4),
    "small": (256, 8, 4),
    "base": (768, 12, 12),  # paper's "B" (with patch 2 on 32x32 input)
}


def get_data(name, root, train=True):
    if name == "mnist":
        tf = T.Compose([T.Resize(32), T.ToTensor(), T.Normalize([0.5], [0.5])])
        ds = torchvision.datasets.MNIST(root, train=train, download=True, transform=tf)
        return ds, 1, 10
    if name == "cifar10":
        tf = T.Compose([T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True, transform=tf)
        return ds, 3, 10
    raise ValueError(name)


def build_model(args, in_ch, num_classes):
    dim, depth, heads = PRESETS[args.model]
    return DiT(img_size=32, patch=args.patch, in_ch=in_ch, dim=dim, depth=depth, heads=heads,
               num_classes=num_classes, time_cond=args.time_cond,
               time_scale=getattr(args, "time_scale", 1.0))


@torch.no_grad()
def save_samples(mf, net, path, in_ch, num_classes, device, steps, n=100, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(n, in_ch, 32, 32, generator=g)
    y = torch.arange(n, device=device) % num_classes if num_classes else None
    x = mf.sample(net, (n, in_ch, 32, 32), y=y, steps=steps, device=device, noise=noise)
    # with y = i % 10 and nrow=10, each column is one class
    save_image((x.clamp(-1, 1) + 1) / 2, path, nrow=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist", choices=["mnist", "cifar10"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="small", choices=list(PRESETS))
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--time-cond", default="t,t-r", help='"t,t-r" | "t,r" | "t,r,t-r" | "t-r"')
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="t is multiplied by this before the sinusoidal embedding (DiT uses 1000; 1 was more stable in our tests)")
    ap.add_argument("--uncond", action="store_true", help="class-unconditional model")
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    # MeanFlow hyperparameters (defaults = paper's ImageNet defaults, Tab. 4)
    ap.add_argument("--ratio", type=float, default=0.25, help="fraction of r != t (0 = Flow Matching)")
    ap.add_argument("--sampler", default="lognorm", choices=["lognorm", "uniform"])
    ap.add_argument("--mu", type=float, default=-0.4)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--p", type=float, default=1.0, help="adaptive loss weight power")
    ap.add_argument("--cfg-omega", type=float, default=1.0)
    ap.add_argument("--cfg-kappa", type=float, default=0.0)
    ap.add_argument("--cfg-tmin", type=float, default=0.0)
    ap.add_argument("--cfg-tmax", type=float, default=1.0)
    ap.add_argument("--class-dropout", type=float, default=0.1)
    # logging
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--sample-every", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out = args.out or f"results/{args.dataset}_{args.model}"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    ds, in_ch, n_cls = get_data(args.dataset, args.data_root)
    num_classes = None if args.uncond else n_cls
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, pin_memory=device == "cuda", persistent_workers=args.workers > 0)

    net = build_model(args, in_ch, num_classes).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    print(f"params: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M  device: {device}")

    cfg = MeanFlowConfig(time_sampler=args.sampler, time_mu=args.mu, time_sigma=args.sigma,
                         ratio_r_neq_t=args.ratio, adaptive_p=args.p,
                         cfg_omega=args.cfg_omega, cfg_kappa=args.cfg_kappa,
                         cfg_t_min=args.cfg_tmin, cfg_t_max=args.cfg_tmax,
                         class_dropout=args.class_dropout)
    mf = MeanFlow(cfg, num_classes)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, args.beta2), weight_decay=0.0)

    step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        net.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")

    net.train()
    t0 = time.time()
    hist = []
    while step < args.steps:
        for x, y in loader:
            if step >= args.steps:
                break
            x = x.to(device, non_blocking=True)
            y = None if args.uncond else y.to(device, non_blocking=True)
            if args.warmup:
                for gr in opt.param_groups:
                    gr["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
            loss, logs = mf.loss(net, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            # EMA with a short warm start so early samples are meaningful
            decay = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - decay)
            step += 1

            if step % args.log_every == 0:
                el = time.time() - t0
                rec = {"step": step, "loss": logs["loss"].item(), "mse": logs["mse"].item(), "sec": round(el, 1)}
                hist.append(rec)
                print(f"step {step} loss {rec['loss']:.4f} mse {rec['mse']:.4f} ({el / step:.3f}s/it)", flush=True)
            if step % args.sample_every == 0 or step == args.steps:
                for s in (1, 2):
                    save_samples(mf, ema, os.path.join(out, f"samples_{step:07d}_{s}nfe.png"),
                                 in_ch, num_classes, device, steps=s)
            if step % args.ckpt_every == 0 or step == args.steps:
                torch.save({"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "step": step, "args": vars(args)}, os.path.join(out, "ckpt.pt"))
                with open(os.path.join(out, "log.json"), "w") as f:
                    json.dump(hist, f)
    print("done")


if __name__ == "__main__":
    main()

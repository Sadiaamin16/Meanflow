"""Generate images from a trained checkpoint and (optionally) compute FID.

    python sample_fid.py --ckpt results/cifar10_base/ckpt.pt --n 50000 --steps 1 --fid

FID uses torch-fidelity (pip install torch-fidelity) against the CIFAR-10 training set.
For MNIST there is no standard FID reference; the script just writes images and a grid.
"""

import argparse
import os
from types import SimpleNamespace

import torch
from torchvision.utils import save_image

from meanflow import MeanFlow, MeanFlowConfig
from train_image import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--steps", type=int, default=1, help="number of function evaluations (NFE)")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--fid", action="store_true")
    ap.add_argument("--no-ema", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device)
    targs = SimpleNamespace(**ck["args"])
    in_ch = 1 if targs.dataset == "mnist" else 3
    num_classes = None if targs.uncond else 10
    net = build_model(targs, in_ch, num_classes).to(device).eval()
    net.load_state_dict(ck["model"] if args.no_ema else ck["ema"])
    mf = MeanFlow(MeanFlowConfig(), num_classes)

    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"gen_{args.steps}nfe")
    os.makedirs(out, exist_ok=True)
    idx = 0
    while idx < args.n:
        b = min(args.batch, args.n - idx)
        y = torch.randint(0, 10, (b,), device=device) if num_classes else None
        x = mf.sample(net, (b, in_ch, 32, 32), y=y, steps=args.steps, device=device)
        x = ((x.clamp(-1, 1) + 1) / 2).cpu()
        if idx == 0:
            save_image(x[:100], os.path.join(out, "..", f"grid_{args.steps}nfe.png"), nrow=10)
        for im in x:
            if in_ch == 1:
                im = im.repeat(3, 1, 1)
            save_image(im, os.path.join(out, f"{idx:06d}.png"))
            idx += 1
    print(f"wrote {idx} images to {out}")

    if args.fid:
        import torch_fidelity
        m = torch_fidelity.calculate_metrics(input1=out, input2="cifar10-train", cuda=device == "cuda",
                                             fid=True, isc=False, verbose=False)
        print(f"FID ({args.steps}-NFE): {m['frechet_inception_distance']:.2f}")


if __name__ == "__main__":
    main()

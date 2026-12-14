"""Sanity tests: python test_meanflow.py"""

import torch
from torch.func import jvp

from meanflow import MeanFlow, MeanFlowConfig
from models import DiT, MLP


def test_jvp_matches_finite_difference():
    """du/dt along (dz/dt, dr/dt, dt/dt) = (v, 0, 1) equals a finite difference of u(z + h v, r, t + h)."""
    torch.manual_seed(0)
    net = DiT(img_size=8, patch=2, in_ch=3, dim=64, depth=2, heads=4, num_classes=10).double()
    # make adaLN-Zero layers non-zero so the test is meaningful
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    z = torch.randn(4, 3, 8, 8, dtype=torch.float64)
    v = torch.randn_like(z)
    r = torch.rand(4, dtype=torch.float64) * 0.4
    t = 0.5 + torch.rand(4, dtype=torch.float64) * 0.4
    y = torch.randint(0, 10, (4,))
    f = lambda z_, r_, t_: net(z_, r_, t_, y)
    _, dudt = jvp(f, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    h = 1e-6
    fd = (f(z + h * v, r, t + h) - f(z - h * v, r, t - h)) / (2 * h)
    err = (dudt - fd).abs().max().item()
    assert err < 1e-5, err
    print("jvp vs finite difference max err:", err)


def test_ratio_zero_is_flow_matching():
    """With r = t everywhere the MeanFlow target reduces to the Flow Matching target v = e - x."""
    torch.manual_seed(0)
    net = MLP(2, 64, 2)
    mf = MeanFlow(MeanFlowConfig(ratio_r_neq_t=0.0, adaptive_p=0.0))
    r, t = mf._sample_times(1000, "cpu")
    assert torch.equal(r, t)
    loss, _ = mf.loss(net, torch.randn(64, 2))
    loss.backward()
    print("ratio=0 reduces to r=t: ok")


def test_time_sampler_ratio():
    mf = MeanFlow(MeanFlowConfig(ratio_r_neq_t=0.25))
    r, t = mf._sample_times(10000, "cpu")
    assert (r <= t).all()
    frac = (r != t).float().mean().item()
    assert abs(frac - 0.25) < 0.01, frac
    print("fraction r!=t:", frac)


def test_cfg_loss_runs():
    torch.manual_seed(0)
    net = DiT(img_size=8, patch=2, in_ch=1, dim=64, depth=2, heads=4, num_classes=10)
    mf = MeanFlow(MeanFlowConfig(cfg_omega=1.0, cfg_kappa=0.5), num_classes=10)
    x = torch.randn(8, 1, 8, 8)
    y = torch.randint(0, 10, (8,))
    loss, logs = mf.loss(net, x, y)
    loss.backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)
    out = mf.sample(net, (8, 1, 8, 8), y=y, steps=1)
    assert out.shape == x.shape
    print("cfg loss + 1-step sample: ok, loss", logs["loss"].item())


if __name__ == "__main__":
    test_jvp_matches_finite_difference()
    test_ratio_zero_is_flow_matching()
    test_time_sampler_ratio()
    test_cfg_loss_runs()
    print("all tests passed")

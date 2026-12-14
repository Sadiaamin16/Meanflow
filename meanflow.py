"""MeanFlow: training objective and samplers.

Implements "Mean Flows for One-step Generative Modeling" (Geng et al., arXiv 2505.13447).

The network u_theta(z, r, t) models the *average* velocity between times r <= t:

    u(z_t, r, t) = 1/(t - r) * integral_r^t v(z_tau, tau) d tau          (Eq. 3)

Training uses the MeanFlow identity (Eq. 6):

    u(z_t, r, t) = v(z_t, t) - (t - r) * d/dt u(z_t, r, t)

where the total derivative is a Jacobian-vector product with tangent (v, 0, 1) (Eq. 8).
The regression target is stop-gradient'ed (Eq. 9-11), so no double backprop is needed.

Conventions (as in the paper): z_t = (1 - t) * x + t * eps, so t = 0 is data and
t = 1 is noise, and the conditional velocity is v_t = eps - x.
"""

from dataclasses import dataclass

import torch
from torch.func import jvp


@dataclass
class MeanFlowConfig:
    # (r, t) sampler: "lognorm" (logit-normal) or "uniform"  (Sec. 4.3, Tab. 1d)
    time_sampler: str = "lognorm"
    time_mu: float = -0.4
    time_sigma: float = 1.0
    # fraction of the batch with r != t (Tab. 1a). 0.0 reduces to Flow Matching.
    ratio_r_neq_t: float = 0.25
    # adaptive loss weight w = 1 / (||delta||^2 + c)^p  (Sec. 4.3, App. B.2). p=0 is plain L2.
    adaptive_p: float = 1.0
    adaptive_c: float = 1e-3
    # classifier-free guidance folded into the target (Sec. 4.2, App. B.1).
    # omega is the weight on the sample velocity, kappa the weight on the class-conditional
    # network output; effective guidance scale is omega / (1 - kappa). omega=1, kappa=0 is no CFG.
    cfg_omega: float = 1.0
    cfg_kappa: float = 0.0
    cfg_t_min: float = 0.0  # CFG only applied when t is in [cfg_t_min, cfg_t_max]
    cfg_t_max: float = 1.0
    class_dropout: float = 0.1  # probability of replacing the label with the null class


class MeanFlow:
    """Loss and sampling for a network called as net(z, r, t, y) -> u.

    `y` may be None for unconditional models. For class-conditional models the network must
    accept label index `num_classes` as the "null" (unconditional) class.
    """

    def __init__(self, cfg: MeanFlowConfig, num_classes: int | None = None):
        self.cfg = cfg
        self.num_classes = num_classes

    # ------------------------------------------------------------------ time sampling
    def _sample_times(self, n, device):
        c = self.cfg
        if c.time_sampler == "lognorm":
            s = torch.sigmoid(torch.randn(n, 2, device=device) * c.time_sigma + c.time_mu)
        elif c.time_sampler == "uniform":
            s = torch.rand(n, 2, device=device)
        else:
            raise ValueError(c.time_sampler)
        # larger value is t, smaller is r
        t = s.max(dim=1).values
        r = s.min(dim=1).values
        # keep r != t only for a fraction of the batch, set r = t for the rest
        n_neq = int(round(c.ratio_r_neq_t * n))
        keep = torch.zeros(n, dtype=torch.bool, device=device)
        keep[torch.randperm(n, device=device)[:n_neq]] = True
        r = torch.where(keep, r, t)
        return r, t

    # ------------------------------------------------------------------ loss
    def loss(self, net, x, y=None):
        """Returns (loss, logs). x: data batch, y: integer labels or None."""
        c = self.cfg
        n = x.shape[0]
        device = x.device
        r, t = self._sample_times(n, device)
        bshape = (n,) + (1,) * (x.dim() - 1)
        t_ = t.view(bshape)
        r_ = r.view(bshape)

        e = torch.randn_like(x)
        z = (1 - t_) * x + t_ * e
        v = e - x  # conditional (instantaneous) velocity

        if y is not None:
            # CFG label dropout: replace label with null class index
            drop = torch.rand(n, device=device) < c.class_dropout
            y_in = torch.where(drop, torch.full_like(y, self.num_classes), y)
        else:
            y_in = None

        # ---- CFG: build the guided velocity v_tilde (Eq. 19 / Eq. 21)
        v_tilde = v
        use_cfg = y is not None and (c.cfg_omega != 1.0 or c.cfg_kappa != 0.0)
        if use_cfg:
            with torch.no_grad():
                null = torch.full_like(y, self.num_classes)
                u_unc = net(z, t, t, null)  # u_cfg(z_t, t, t)       (class-unconditional)
                if c.cfg_kappa != 0.0:
                    u_cond = net(z, t, t, y)  # u_cfg(z_t, t, t | c)  (class-conditional)
                    v_g = c.cfg_omega * v + c.cfg_kappa * u_cond + (1 - c.cfg_omega - c.cfg_kappa) * u_unc
                else:
                    v_g = c.cfg_omega * v + (1 - c.cfg_omega) * u_unc
            # guidance only for samples that kept their label and whose t is in the CFG interval
            apply = (~drop) & (t >= c.cfg_t_min) & (t <= c.cfg_t_max)
            v_tilde = torch.where(apply.view(bshape), v_g, v)

        # ---- u and du/dt via one JVP with tangent (v_tilde, 0, 1)   (Eq. 8, Alg. 1)
        def fn(z_, r_in, t_in):
            return net(z_, r_in, t_in, y_in)

        u, dudt = jvp(fn, (z, r, t), (v_tilde, torch.zeros_like(r), torch.ones_like(t)))

        u_tgt = (v_tilde - (t_ - r_) * dudt).detach()  # stop-gradient target   (Eq. 10/18)

        # ---- adaptively weighted squared L2 loss  (App. B.2)
        delta = u - u_tgt
        sq = delta.pow(2).flatten(1).sum(dim=1)  # ||delta||_2^2 per sample
        if c.adaptive_p > 0:
            w = 1.0 / (sq.detach() + c.adaptive_c).pow(c.adaptive_p)
            loss = (w * sq).mean()
        else:
            loss = sq.mean()

        logs = {"loss": loss.detach(), "mse": (sq / delta[0].numel()).mean().detach()}
        return loss, logs

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, net, shape, y=None, steps=1, device="cpu", noise=None):
        """Few-step sampling with z_r = z_t - (t - r) u(z_t, r, t)  (Eq. 12, Alg. 2).

        steps=1 gives the 1-NFE sampler x = eps - u(eps, 0, 1). CFG is already inside the
        model (Sec. 4.2), so a class-conditional model is sampled with a single pass per step.
        """
        z = torch.randn(shape, device=device) if noise is None else noise.to(device)
        n = shape[0]
        times = torch.linspace(1.0, 0.0, steps + 1, device=device)
        for i in range(steps):
            t = torch.full((n,), times[i].item(), device=device)
            r = torch.full((n,), times[i + 1].item(), device=device)
            u = net(z, r, t, y)
            z = z - (t - r).view((n,) + (1,) * (z.dim() - 1)) * u
        return z

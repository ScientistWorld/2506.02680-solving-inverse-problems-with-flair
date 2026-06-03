from __future__ import annotations

from dataclasses import dataclass

import torch

from .empirical_flow import EmpiricalOTFlow


@dataclass
class FlairConfig:
    n_steps: int = 50
    ts_min: float = 0.2
    regularizer_weight: float = 0.4
    likelihood_weight: float = 1.0
    likelihood_steps: int = 8
    data_lr: float = 1.0
    reg_lr: float = 1.0
    noise_std: float = 0.005
    use_dta: bool = True
    use_hdc: bool = True
    use_calibration: bool = True


def _data_consistency(mu, y, operator, cfg: FlairConfig):
    if not cfg.use_hdc:
        return mu
    if hasattr(operator, "project"):
        try:
            return operator.project(mu, y, steps=cfg.likelihood_steps, lr=cfg.data_lr).detach()
        except TypeError:
            return operator.project(mu, y).detach()
    z = mu.detach().clone().requires_grad_(True)
    opt = torch.optim.SGD([z], lr=cfg.data_lr)
    threshold = 1e-4 * y.numel()
    for _ in range(cfg.likelihood_steps):
        loss = (operator.forward(z) - y).pow(2).sum()
        if float(loss.detach()) < threshold:
            break
        (cfg.likelihood_weight * loss).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            z.clamp_(0.0, 1.0)
    return z.detach()


def solve_flair(y, operator, flow: EmpiricalOTFlow, cfg: FlairConfig, reg_weights, seed: int = 0):
    device = y.device
    timesteps = torch.linspace(1.0, cfg.ts_min, cfg.n_steps, device=device)
    mu = operator.pseudo_inverse(y).clamp(0.0, 1.0)
    gen = torch.Generator(device=device).manual_seed(seed)
    optim_noise = torch.randn(mu.shape, generator=gen, device=device, dtype=mu.dtype)

    for step, t in enumerate(timesteps):
        t_tensor = t.reshape(1)
        alpha = 1.0 - t if cfg.use_dta else torch.tensor(0.0, device=device, dtype=mu.dtype)
        mixed_noise = alpha * optim_noise + torch.sqrt(torch.clamp(1 - alpha * alpha, min=0.0)) * torch.randn(
            mu.shape, generator=gen, device=device, dtype=mu.dtype
        )
        x_t = (1 - t) * mu + t * mixed_noise
        u_t = (mixed_noise - x_t) / torch.clamp(1 - t, min=1e-4)
        v_t = flow.velocity_at(x_t, t_tensor)
        weight = reg_weights[step] if cfg.use_calibration else torch.ones((), device=device)
        grad_r = weight * (v_t - u_t)
        mu = (mu - cfg.reg_lr * cfg.regularizer_weight * grad_r).detach().clamp(0.0, 1.0)

        mu = _data_consistency(mu, y, operator, cfg)

        with torch.no_grad():
            x1_hat = x_t + (1 - t) * v_t
            alpha_next = 1.0 - t
            fresh = torch.randn(mu.shape, generator=gen, device=device, dtype=mu.dtype)
            optim_noise = alpha_next * x1_hat + torch.sqrt(torch.clamp(1 - alpha_next * alpha_next, min=0.0)) * fresh

    return mu.clamp(0.0, 1.0)

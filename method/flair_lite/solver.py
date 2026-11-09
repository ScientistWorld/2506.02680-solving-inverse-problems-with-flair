from __future__ import annotations

import math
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
    """Hard data consistency: argmin_mu ||y - A(mu)||^2, decoupled from the regularizer."""
    if not cfg.use_hdc:
        return mu
    if hasattr(operator, "project"):
        try:
            return operator.project(mu, y, steps=cfg.likelihood_steps, lr=cfg.data_lr).detach()
        except TypeError:
            # Inpainting: the minimiser is the exact replacement of observed pixels.
            return operator.project(mu, y).detach()
    z = mu.detach().clone().requires_grad_(True)
    opt = torch.optim.SGD([z], lr=cfg.data_lr)
    threshold = 1e-4 * y[0].numel()
    for _ in range(cfg.likelihood_steps):
        loss = (operator.forward(z) - y).pow(2).sum(dim=1)
        if float(loss.max().detach()) < threshold:
            break
        (cfg.likelihood_weight * loss.sum()).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            z.clamp_(0.0, 1.0)
    return z.detach()


def draw_solver_noise(num: int, n_steps: int, image_shape, seed: int, ensemble_idx: int,
                      ensemble_size: int, index_offset: int = 0) -> torch.Tensor:
    """Per-instance Gaussian draws for one FLAIR run.

    Row ``i`` is seeded by ``(seed, instance index, ensemble member)`` only, so a
    reconstruction never depends on which other instances share the batch.
    Layout along dim 1: [initial noise, (mixing noise, fresh noise) per step].
    """
    shape = (1 + 2 * n_steps,) + tuple(image_shape)
    out = torch.empty((num,) + shape)
    for i in range(num):
        gen = torch.Generator().manual_seed(int(seed) + 1000 + (index_offset + i) * int(ensemble_size) + int(ensemble_idx))
        out[i] = torch.randn(shape, generator=gen)
    return out


def solve_flair(y, operator, flow: EmpiricalOTFlow, cfg: FlairConfig, reg_weights, noise: torch.Tensor):
    """Algorithm 1 of the paper for a batch of measurements ``y`` (B, M).

    ``noise`` has shape (B, 1 + 2 * n_steps, C, H, W) (see ``draw_solver_noise``).
    """
    timesteps = torch.linspace(1.0, cfg.ts_min, cfg.n_steps)
    mu = operator.pseudo_inverse(y).clamp(0.0, 1.0)  # adjoint-based initialisation
    optim_noise = noise[:, 0]

    for step, t_tensor in enumerate(timesteps):
        t = float(t_tensor)
        alpha = (1.0 - t) if cfg.use_dta else 0.0
        mixed_noise = alpha * optim_noise + math.sqrt(max(1.0 - alpha * alpha, 0.0)) * noise[:, 1 + 2 * step]
        x_t = (1.0 - t) * mu + t * mixed_noise
        u_t = (mixed_noise - x_t) / max(1.0 - t, 1e-4)  # reference velocity of q(x_t | y)
        v_t = flow.velocity_at(x_t, t)  # learned (prior) velocity
        weight = float(reg_weights[step]) if cfg.use_calibration else 1.0
        grad_r = weight * (v_t - u_t)  # flow-matching regulariser gradient (Eq. 10)
        mu = (mu - cfg.reg_lr * cfg.regularizer_weight * grad_r).detach().clamp(0.0, 1.0)

        mu = _data_consistency(mu, y, operator, cfg)

        with torch.no_grad():
            # Deterministic trajectory adjustment (Eq. 15-16): next noise mixes the
            # model-predicted endpoint with fresh noise, alpha = 1 - t.
            x1_hat = x_t + (1.0 - t) * v_t
            alpha_next = 1.0 - t
            optim_noise = alpha_next * x1_hat + math.sqrt(max(1.0 - alpha_next * alpha_next, 0.0)) * noise[:, 2 + 2 * step]

    return mu.clamp(0.0, 1.0)


def solve_flair_ensemble(y, operator, flow: EmpiricalOTFlow, cfg: FlairConfig, reg_weights, seed: int,
                         ensemble_size: int, image_shape, batch_size: int = 512):
    """Average ``ensemble_size`` posterior samples (paper A.11) and re-impose consistency."""
    num = y.shape[0]
    preds = []
    for start in range(0, num, batch_size):
        y_chunk = y[start:start + batch_size]
        acc = None
        for e in range(ensemble_size):
            noise = draw_solver_noise(y_chunk.shape[0], cfg.n_steps, image_shape, seed, e, ensemble_size, start)
            sample = solve_flair(y_chunk, operator, flow, cfg, reg_weights, noise)
            acc = sample if acc is None else acc + sample
        pred = (acc / ensemble_size).clamp(0.0, 1.0)
        if cfg.use_hdc:
            pred = _data_consistency(pred, y_chunk, operator, cfg)
        preds.append(pred)
    return torch.cat(preds, dim=0)

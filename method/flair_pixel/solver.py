"""FLAIR (Erbach et al.) in pixel space with a frozen rectified-flow prior.

Algorithm 1 of the paper, following the official implementation
(``method/official_flair/src/flair/var_post_samp.py``) with the VAE replaced by
the identity (the pixel-space variant of Sec. 5.2 / A.9):

* adjoint initialisation ``mu = A^T y``;
* per step t (descending from 1 to ``ts_min``): mix the noise with the
  deterministic trajectory adjustment (DTA), ``eps_hat = alpha * x1_hat +
  sqrt(1 - alpha^2) * eps`` with ``alpha = 1 - t``; form
  ``x_t = (1 - t) mu + t eps_hat``; evaluate the prior velocity ``v``;
  regulariser gradient ``lambda(t) (v - u_t)`` with ``u_t = (eps_hat - x_t)/(1-t)``
  (Eq. 10/16), one SGD step;
* hard data consistency (HDC): SGD on ``||y - A mu||^2`` (sum over
  measurements) until it drops below ``1e-4 * len(y)`` (early stopping so the
  observation noise is not fitted);
* next DTA endpoint ``x1_hat = x_t + (1 - t) v``.

``lambda(t)`` is the calibrated regulariser weight (CRW): the reciprocal of the
offline conditional-flow-matching error, normalised to mean one, times the
regulariser weight (Eq. 14, A.6). Images are in [-1, 1] inside the solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class FlairConfig:
    n_steps: int = 50
    ts_min: float = 0.2
    regularizer_weight: float = 0.4
    likelihood_weight: float = 0.5
    likelihood_steps: int = 15
    early_stopping: float = 1e-4  # per measurement, [-1, 1] units (A.4)
    data_lr: float = 1.0
    reg_lr: float = 1.0
    reg_shift: float = 0.0
    weighting: str = "calibrated"  # "calibrated" (CRW) | "calibrated_shift" (A.6 lambda_shift) | "t" (ablation)
    alpha_schedule: str = "1-t"  # DTA mixing alpha(t); the paper uses 1 - t
    use_dta: bool = True
    use_hdc: bool = True
    ensemble_size: int = 1
    seed: int = 0
    batch_size: int = 8


def regularizer_weights(cfg: FlairConfig, lcfm: np.ndarray | None) -> np.ndarray:
    """lambda(t) on the calibration grid ``linspace(1, 0, len)`` (index 0 is t = 1)."""
    if cfg.weighting == "calibrated":
        if lcfm is None:
            raise ValueError("calibrated weighting needs the calibration curve")
        w = 1.0 / (np.asarray(lcfm, dtype=np.float64) + 1e-7)
        w = w / np.nansum(w) * w.shape[0]
        w = np.clip(w + cfg.reg_shift, 0.0, None)
    elif cfg.weighting == "calibrated_shift":
        # A.6: lambda_shift = L^-1(t) - L^-1(t=0), so the weight vanishes at t = 0.
        if lcfm is None:
            raise ValueError("calibrated weighting needs the calibration curve")
        w = 1.0 / (np.asarray(lcfm, dtype=np.float64) + 1e-7)
        w = w / np.nansum(w) * w.shape[0]
        w = np.clip(w - w[-1], 0.0, None)
    elif cfg.weighting == "t":
        n = 100 if lcfm is None else len(lcfm)
        w = np.linspace(1.0, 0.0, n)
    else:
        raise ValueError(f"unknown weighting {cfg.weighting}")
    return w * cfg.regularizer_weight


def dta_alpha(schedule: str, t: float) -> float:
    if schedule == "1-t":
        return 1.0 - t
    if schedule == "sqrt(1-t)":
        return math.sqrt(1.0 - t)
    if schedule == "(1-t)^2":
        return (1.0 - t) ** 2
    raise ValueError(f"unknown alpha schedule {schedule}")


def _closest(grid: np.ndarray, t: float) -> int:
    ts = np.linspace(1.0, 0.0, grid.shape[0])
    return int(np.argmin(np.abs(ts - t)))


def flair_timesteps(cfg: FlairConfig) -> list[float]:
    # Official schedule: linspace(1, ts_min, n + 2) without its two end points.
    return [float(t) for t in torch.linspace(1.0, cfg.ts_min, cfg.n_steps + 2)[1:-1]]


class _NoiseSource:
    """Per-instance generators: a reconstruction never depends on its batch mates."""

    def __init__(self, seeds: list[int], shape, device):
        self.shape = tuple(shape)
        self.device = device
        gen_device = device if device.type == "cuda" else "cpu"
        self.gens = [torch.Generator(device=gen_device).manual_seed(int(s)) for s in seeds]
        self.gen_device = gen_device

    def randn(self) -> torch.Tensor:
        out = [torch.randn(self.shape, generator=g, device=self.gen_device) for g in self.gens]
        return torch.stack(out).to(self.device)


def instance_seed(seed: int, index: int, member: int) -> int:
    return (int(seed) * 1_000_003 + int(index) * 257 + int(member)) % (2 ** 62)


def _data_term(mu, y, m, lw, cfg: FlairConfig, steps: int, early_stop: bool):
    """SGD on lw * sum ||m * (mu - y)||^2 per image, with the official early stopping."""
    n_meas = 3.0 * m.sum(dim=(1, 2, 3))
    for _ in range(steps):
        r = m * (mu - y)
        loss = r.pow(2).sum(dim=(1, 2, 3))
        active = (loss >= cfg.early_stopping * n_meas) if early_stop else torch.ones_like(loss, dtype=torch.bool)
        if not bool(active.any()):
            break
        mu = mu - cfg.data_lr * (2.0 * lw * r) * active.view(-1, 1, 1, 1).to(mu.dtype)
    return mu


@torch.no_grad()
def solve_flair_batch(prior, y, m, cfg: FlairConfig, weights: np.ndarray, seeds: list[int]) -> torch.Tensor:
    """One FLAIR posterior sample per instance. ``y`` (B,3,H,W) and output in [-1, 1]."""
    noise = _NoiseSource(seeds, y.shape[1:], y.device)
    mu = m * y  # adjoint initialisation A^T y
    optim_noise = noise.randn()
    for t in flair_timesteps(cfg):
        fresh = noise.randn()
        if cfg.use_dta:
            alpha = dta_alpha(cfg.alpha_schedule, t)
            eps_hat = alpha * optim_noise + math.sqrt(max(1.0 - alpha * alpha, 0.0)) * fresh
        else:
            eps_hat = fresh
        x_t = t * eps_hat + (1.0 - t) * mu
        v = prior.velocity(x_t, t)
        optim_noise = x_t + (1.0 - t) * v  # x1_hat: one-step predicted noise end point (DTA)
        u_t = (eps_hat - x_t) / (1.0 - t)
        w = float(weights[_closest(weights, t)])
        mu = mu - cfg.reg_lr * w * (v - u_t)  # regulariser update (Eq. 10)
        lw = w * cfg.likelihood_weight  # likelihood weight follows lambda(t) (official default)
        if cfg.use_hdc:
            mu = _data_term(mu, y, m, lw, cfg, cfg.likelihood_steps, early_stop=True)
        else:
            mu = _data_term(mu, y, m, lw, cfg, 1, early_stop=False)  # soft, single data step
    return mu


def solve_flair(prior, measurements01: np.ndarray, masks: np.ndarray, cfg: FlairConfig, weights: np.ndarray,
                index_offset: int = 0, log=print) -> np.ndarray:
    """Reconstruct all instances; inputs/outputs in [0, 1] (N,3,H,W)."""
    device = next(prior.parameters()).device
    n = measurements01.shape[0]
    out = np.zeros(measurements01.shape, dtype=np.float32)
    bs = max(1, int(cfg.batch_size))
    start = 0
    while start < n:
        end = min(n, start + bs)
        y = torch.from_numpy(measurements01[start:end]).to(device).float()
        m = torch.from_numpy(masks[start:end]).to(device).float()
        y = m * (2.0 * y - 1.0)
        try:
            acc = None
            for member in range(cfg.ensemble_size):
                seeds = [instance_seed(cfg.seed, index_offset + i, member) for i in range(start, end)]
                sample = solve_flair_batch(prior, y, m, cfg, weights, seeds)
                acc = sample if acc is None else acc + sample
            pred = acc / cfg.ensemble_size
            if cfg.ensemble_size > 1 and cfg.use_hdc:
                pred = _data_term(pred, y, m, cfg.likelihood_weight * cfg.regularizer_weight, cfg,
                                  cfg.likelihood_steps, early_stop=True)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log(f"[flair] out of memory, batch size -> {bs}")
            continue
        out[start:end] = ((pred.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu().numpy()
        log(f"[flair] {end}/{n} done (nfe so far {prior.nfe})")
        start = end
    return out

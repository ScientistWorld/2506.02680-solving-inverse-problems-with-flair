"""Pixel-space baselines of the paper's Table 5, rephrased for the flow prior.

All three run a 50-step Euler flow ODE from noise (t = 1) to data (t = 0) with
the same frozen rectified-flow prior FLAIR uses, and differ in how the
measurements steer it (cf. FlowDPS, Kim et al. 2025, for the flow rephrasing):

* DDNM (Wang et al. 2023): range-null-space correction of the clean estimate,
  ``x0 <- x0 - gamma * A^+ (A x0 - y)`` at every step, then re-noising along the
  flow (``eta`` mixes in fresh noise).
* DPS (Chung et al. 2023): Euler step, then a gradient step of size ``zeta`` on
  ``|| y - A x0_hat(x_t) ||`` w.r.t. ``x_t`` (back-propagated through the prior).
* PiGDM (Song et al. 2023) in its flow form, OT-ODE (Pokle et al., TMLR 2024):
  pseudo-inverse guidance ``g = J^T A^+ (y - A x0_hat) / (r_t^2 + sigma_y^2)``
  with ``r_t^2 = t^2 / (t^2 + (1-t)^2)``, added to the velocity as
  ``v - weight * t/(1-t) * g``; integration starts at ``t_start = 0.8`` (their
  t0 = 0.2 in data-time) from ``x = (1 - t_start) A^+ y + t_start * eps``.

DPS and PiGDM satisfy the measurements only approximately; with
``final_projection`` (default) their last iterate gets the observed pixels
replaced by the measurements, so they are scored under the same consistency
constraint as every other method. Images are in [-1, 1] inside the samplers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SamplerConfig:
    method: str = "ddnm"  # ddnm | dps | pigdm
    n_steps: int = 50
    gamma: float = 1.0  # DDNM correction strength (1 = exact range-null-space projection)
    eta: float = 0.0  # DDNM fresh-noise fraction
    zeta: float = 16.0  # DPS step size
    weight: float = 1.0  # PiGDM guidance weight (1 = OT-ODE's unadaptive gamma_t = 1)
    t_start: float = 0.8  # PiGDM / OT-ODE start time (noise level of the initialisation)
    final_projection: bool = True
    seed: int = 0
    batch_size: int = 8


def instance_seed(seed: int, index: int, member: int = 0) -> int:
    return (int(seed) * 1_000_003 + int(index) * 257 + int(member)) % (2 ** 62)


class _NoiseSource:
    def __init__(self, seeds, shape, device):
        self.shape = tuple(shape)
        self.gen_device = device if device.type == "cuda" else torch.device("cpu")
        self.device = device
        self.gens = [torch.Generator(device=self.gen_device).manual_seed(int(s)) for s in seeds]

    def randn(self):
        return torch.stack([torch.randn(self.shape, generator=g, device=self.gen_device) for g in self.gens]).to(self.device)


def _grid(n: int) -> list[float]:
    return [float(t) for t in torch.linspace(1.0, 0.0, n + 1)]


@torch.no_grad()
def ddnm_batch(prior, y, m, cfg: SamplerConfig, noise: _NoiseSource):
    x = noise.randn()
    ts = _grid(cfg.n_steps)
    for t, tn in zip(ts[:-1], ts[1:]):
        v = prior.velocity(x, t)
        x0 = x - t * v
        eps = x + (1.0 - t) * v
        x0 = x0 - cfg.gamma * m * (x0 - y)  # range-null-space correction (A^+ = A^T for inpainting)
        if cfg.eta > 0:
            eps = math.sqrt(1.0 - cfg.eta ** 2) * eps + cfg.eta * noise.randn()
        x = (1.0 - tn) * x0 + tn * eps
    return x


def dps_batch(prior, y, m, cfg: SamplerConfig, noise: _NoiseSource):
    x = noise.randn()
    ts = _grid(cfg.n_steps)
    for t, tn in zip(ts[:-1], ts[1:]):
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            v = prior.velocity(xg, t)
            x0 = xg - t * v
            norm = (m * (y - x0)).flatten(1).norm(dim=1)
            (g,) = torch.autograd.grad(norm.sum(), xg)
        x = (x + (tn - t) * v.detach() - cfg.zeta * g).detach()
    return x


def pigdm_batch(prior, y, m, cfg: SamplerConfig, noise: _NoiseSource, sigma_y: float):
    ts = [float(t) for t in torch.linspace(cfg.t_start, 0.0, cfg.n_steps + 1)]
    x = (1.0 - cfg.t_start) * (m * y) + cfg.t_start * noise.randn()  # OT-ODE initialisation from A^+ y
    for t, tn in zip(ts[:-1], ts[1:]):
        r2 = t * t / ((1.0 - t) ** 2 + t * t)
        with torch.enable_grad():
            xg = x.detach().requires_grad_(True)
            v = prior.velocity(xg, t)
            x0 = xg - t * v
            resid = (m * (y - x0) / (r2 + sigma_y ** 2)).detach()
            (g,) = torch.autograd.grad((resid * x0).sum(), xg)  # J^T A^+ (y - A x0) / (r^2 + s^2)
        v_corr = v.detach() - cfg.weight * (t / (1.0 - t)) * g  # Tweedie correction of the velocity
        x = (x + (tn - t) * v_corr).detach()
    return x


def solve_flow_baseline(prior, measurements01: np.ndarray, masks: np.ndarray, noise_std: float,
                        cfg: SamplerConfig, log=print) -> np.ndarray:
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
        noise = _NoiseSource([instance_seed(cfg.seed, i) for i in range(start, end)], y.shape[1:], device)
        try:
            if cfg.method == "ddnm":
                x = ddnm_batch(prior, y, m, cfg, noise)
            elif cfg.method == "dps":
                x = dps_batch(prior, y, m, cfg, noise)
            elif cfg.method == "pigdm":
                x = pigdm_batch(prior, y, m, cfg, noise, sigma_y=2.0 * noise_std)
            else:
                raise ValueError(cfg.method)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            log(f"[{cfg.method}] out of memory, batch size -> {bs}")
            continue
        if cfg.final_projection:
            x = m * y + (1.0 - m) * x
        out[start:end] = ((x.clamp(-1.0, 1.0) + 1.0) / 2.0).cpu().numpy()
        log(f"[{cfg.method}] {end}/{n} done (nfe so far {prior.nfe})")
        start = end
    return out

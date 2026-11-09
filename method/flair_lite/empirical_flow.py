from __future__ import annotations

import math

import torch


class EmpiricalOTFlow:
    """Optimal-transport flow-matching velocity for an empirical image prior.

    For the OT path x_t=(1-t)x0+t*x1, x1~N(0,I), the ideal velocity is
    E[x1-x0 | x_t]. We approximate that conditional expectation by a soft
    posterior over a fixed bank of training images paired with fixed Gaussian
    endpoints. This gives an explicit flow-matching velocity field v(x_t, t)
    that plays the role of the paper's pretrained flow model; it is frozen
    once the bank and its noise endpoints are drawn.
    """

    def __init__(self, clean_bank: torch.Tensor, noise_bank: torch.Tensor, temperature: float = 0.18):
        self.clean = clean_bank.float()
        self.noise = noise_bank.float()
        self.velocity = self.noise - self.clean
        self.temperature = float(temperature)
        self.dim = int(self.clean[0].numel())
        self.scale = max(float(self.dim), 1.0) ** 0.5
        self._refresh_flat()

    def _refresh_flat(self) -> None:
        self._clean_flat = self.clean.reshape(self.clean.shape[0], -1)
        self._noise_flat = self.noise.reshape(self.noise.shape[0], -1)
        self._velocity_flat = self.velocity.reshape(self.velocity.shape[0], -1)

    def to(self, device):
        self.clean = self.clean.to(device)
        self.noise = self.noise.to(device)
        self.velocity = self.velocity.to(device)
        self._refresh_flat()
        return self

    def velocity_at(self, x_t: torch.Tensor, t) -> torch.Tensor:
        """Velocity at a shared time ``t`` for a batch ``x_t`` of shape (B, C, H, W)."""
        t = float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)
        atoms = ((1.0 - t) * self._clean_flat + t * self._noise_flat).double()  # (N, D)
        x = x_t.reshape(x_t.shape[0], -1).double()  # (B, D)
        # Mean squared distance to every atom, ||x-a||^2 / D, computed in float64
        # without a (B, N, D) intermediate.
        sq = (x * x).sum(dim=1, keepdim=True) - 2.0 * (x @ atoms.T) + (atoms * atoms).sum(dim=1)[None, :]
        dist = sq.clamp_min(0.0) / self.dim
        logits = -dist / (self.temperature * (0.25 + t) / self.scale)
        weights = torch.softmax(logits, dim=1).to(self._velocity_flat.dtype)
        return (weights @ self._velocity_flat).reshape(x_t.shape).to(x_t.dtype)


def calibrate_regularizer(flow: EmpiricalOTFlow, clean: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    """Offline accuracy calibration (paper Eq. 14): weight = 1 / E||v - u||^2, zero for t < 0.2."""
    losses = []
    gen = torch.Generator(device=clean.device).manual_seed(1234)
    eps = torch.randn(clean.shape, generator=gen, device=clean.device, dtype=clean.dtype)
    for t in timesteps:
        x_t = (1 - t) * clean + t * eps
        target_v = eps - clean
        pred_v = flow.velocity_at(x_t, t)
        losses.append((pred_v - target_v).pow(2).flatten(1).mean())
    loss = torch.stack(losses)
    weights = 1.0 / (loss + 1e-6)
    weights = weights / weights.mean()
    weights = torch.where(timesteps >= 0.2, weights, torch.zeros_like(weights))
    return weights


def build_prior(train_images: torch.Tensor, bank_size: int, calibration_size: int, n_steps: int,
                ts_min: float, temperature: float, seed: int) -> dict:
    """Draw the frozen prior (bank + noise endpoints) and its calibrated weights."""
    bank = train_images[:bank_size].float()
    bank_gen = torch.Generator().manual_seed(int(seed) + 17)
    bank_noise = torch.randn(bank.shape, generator=bank_gen, dtype=bank.dtype)
    flow = EmpiricalOTFlow(bank, bank_noise, temperature)
    timesteps = torch.linspace(1.0, ts_min, n_steps)
    reg_weights = calibrate_regularizer(flow, train_images[:calibration_size].float(), timesteps)
    if not torch.isfinite(reg_weights).all():
        raise RuntimeError("non-finite calibration weights")
    return {
        "clean": bank.contiguous(),
        "noise": bank_noise.contiguous(),
        "temperature": float(temperature),
        "timesteps": timesteps,
        "reg_weights": reg_weights,
    }


def flow_from_prior(prior: dict) -> EmpiricalOTFlow:
    return EmpiricalOTFlow(prior["clean"], prior["noise"], float(prior["temperature"]))


def isfinite_scalar(value: float) -> bool:
    return math.isfinite(float(value))

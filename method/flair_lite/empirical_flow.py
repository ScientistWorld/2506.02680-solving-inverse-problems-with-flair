from __future__ import annotations

import torch


class EmpiricalOTFlow:
    """Optimal-transport flow-matching velocity for an empirical image prior.

    For the OT path x_t=(1-t)x0+t*x1, x1~N(0,I), the ideal velocity is
    E[x1-x0 | x_t]. We approximate that conditional expectation by a soft
    posterior over a fixed bank of calibration samples and fixed Gaussian
    endpoints. This gives an explicit flow-matching velocity field rather than
    a generic restoration network.
    """

    def __init__(self, clean_bank: torch.Tensor, noise_bank: torch.Tensor, temperature: float = 0.18):
        self.clean = clean_bank
        self.noise = noise_bank
        self.velocity = noise_bank - clean_bank
        self.temperature = temperature

    def to(self, device):
        self.clean = self.clean.to(device)
        self.noise = self.noise.to(device)
        self.velocity = self.velocity.to(device)
        return self

    def velocity_at(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_view = t.reshape(-1, 1, 1, 1)
        atoms = (1 - t_view) * self.clean[None] + t_view * self.noise[None]
        diff = x_t[:, None] - atoms
        dist = diff.flatten(2).pow(2).mean(dim=-1)
        scale = max(float(self.clean[0].numel()), 1.0) ** 0.5
        weights = torch.softmax(-dist / (self.temperature * (0.25 + t_view.flatten()) / scale), dim=1)
        return torch.einsum("bn,nchw->bchw", weights, self.velocity)


def calibrate_regularizer(flow: EmpiricalOTFlow, clean: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    losses = []
    gen = torch.Generator(device=clean.device).manual_seed(1234)
    eps = torch.randn(clean.shape, generator=gen, device=clean.device, dtype=clean.dtype)
    for t in timesteps:
        x_t = (1 - t) * clean + t * eps
        target_v = eps - clean
        pred_v = flow.velocity_at(x_t, t[None])
        losses.append((pred_v - target_v).pow(2).flatten(1).mean())
    loss = torch.stack(losses)
    weights = 1.0 / (loss + 1e-6)
    weights = weights / weights.mean()
    weights = torch.where(timesteps >= 0.2, weights, torch.zeros_like(weights))
    return weights


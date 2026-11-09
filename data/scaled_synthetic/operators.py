from __future__ import annotations

import torch
import torch.nn.functional as F


class InpaintingOperator:
    def __init__(self, size: int, hole_fraction: float = 0.56):
        mask = torch.ones(1, size, size, dtype=torch.bool)
        h = int(size * hole_fraction)
        w = int(size * hole_fraction)
        top = size // 2 - h // 2
        left = size // 2 - w // 2
        mask[:, top:top + h, left:left + w] = False
        self.mask = mask

    def to(self, device):
        self.mask = self.mask.to(device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.mask].reshape(x.shape[0], -1)

    def pseudo_inverse(self, y: torch.Tensor) -> torch.Tensor:
        size = self.mask.shape[-1]
        out = torch.zeros(y.shape[0], 1, size, size, dtype=y.dtype, device=y.device)
        out[:, self.mask] = y
        return out

    def project(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Exact hard data-consistency projection for observed pixels."""
        out = x.clone()
        out[:, self.mask] = y
        return out


class MaskInpaintingOperator(InpaintingOperator):
    """Inpainting operator built from an explicit observation mask.

    Solvers should build their operator from the mask the evaluator passes in
    ``inputs.npz`` rather than from the default geometry above.
    """

    def __init__(self, mask):
        mask = torch.as_tensor(mask, dtype=torch.bool)
        if mask.ndim == 2:
            mask = mask[None]
        self.mask = mask


class SuperResolutionOperator:
    def __init__(self, scale: int = 4):
        self.scale = scale

    def to(self, device):
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x, scale_factor=1 / self.scale, mode="bicubic",
            align_corners=False, antialias=True,
        )

    def pseudo_inverse(self, y: torch.Tensor) -> torch.Tensor:
        return F.interpolate(y, scale_factor=self.scale, mode="bicubic", align_corners=False)

    def project(self, x: torch.Tensor, y: torch.Tensor, steps: int = 8, lr: float = 0.04) -> torch.Tensor:
        z = x.detach().clone().requires_grad_(True)
        opt = torch.optim.SGD([z], lr=lr)
        for _ in range(steps):
            loss = (self.forward(z) - y).pow(2).sum()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                z.clamp_(0.0, 1.0)
        return z.detach()


def make_operator(task: str, size: int):
    if task == "inpainting":
        return InpaintingOperator(size)
    if task == "sr4":
        return SuperResolutionOperator(scale=4)
    raise ValueError(f"unknown task: {task}")

"""Prior-free baselines: zero fill (the adjoint A^T y) and harmonic (Laplace) fill."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def zero_fill(measurements01: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """A^T y in [-1, 1] (hole = 0), i.e. mid-grey holes in [0, 1]: FLAIR's initialisation."""
    return np.where(masks, measurements01, 0.5).astype(np.float32)


def _jacobi(x, y, m, iters):
    for _ in range(iters):
        p = F.pad(x, (1, 1, 1, 1), mode="replicate")
        avg = 0.25 * (p[..., :-2, 1:-1] + p[..., 2:, 1:-1] + p[..., 1:-1, :-2] + p[..., 1:-1, 2:])
        x = m * y + (1.0 - m) * avg
    return x


@torch.no_grad()
def harmonic_fill(measurements01: np.ndarray, masks: np.ndarray, device=None, chunk: int = 50) -> np.ndarray:
    """Solve Laplace's equation in the hole with the observed pixels as boundary (coarse to fine)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = np.zeros(measurements01.shape, dtype=np.float32)
    for s in range(0, measurements01.shape[0], chunk):
        y = torch.from_numpy(measurements01[s:s + chunk]).to(device).double()
        m = torch.from_numpy(masks[s:s + chunk]).to(device).double()
        pyramid = [(y, m)]
        for _ in range(3):
            yc, mc = pyramid[-1]
            num = F.avg_pool2d(yc * mc, 2)
            den = F.avg_pool2d(mc, 2)
            mc2 = (den > 0.999).double()
            pyramid.append((num / den.clamp_min(1e-6) * mc2, mc2))
        x = None
        for level, (yc, mc) in enumerate(reversed(pyramid)):
            if x is None:
                mean = (yc * mc).sum(dim=(2, 3), keepdim=True) / mc.sum(dim=(2, 3), keepdim=True).clamp_min(1)
                x = mc * yc + (1 - mc) * mean
            else:
                x = F.interpolate(x, size=yc.shape[-2:], mode="bilinear", align_corners=False)
                x = mc * yc + (1 - mc) * x
            x = _jacobi(x, yc, mc, 400 if level < 3 else 1200)
        out[s:s + chunk] = x.clamp(0.0, 1.0).float().cpu().numpy()
    return out

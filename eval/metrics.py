from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def mse(x, y):
    return F.mse_loss(x, y).item()


def psnr(x, y):
    value = mse(x, y)
    if value <= 0:
        return float("inf")
    return 10.0 * math.log10(1.0 / value)


def ssim_simple(x, y):
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel = torch.ones(1, 1, 7, 7, device=x.device, dtype=x.dtype) / 49.0
    mu_x = F.conv2d(x, kernel, padding=3)
    mu_y = F.conv2d(y, kernel, padding=3)
    sigma_x = F.conv2d(x * x, kernel, padding=3) - mu_x * mu_x
    sigma_y = F.conv2d(y * y, kernel, padding=3) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, kernel, padding=3) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )
    return score.mean().item()


def high_frequency_l1(x, y):
    lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=x.device).view(1, 1, 3, 3)
    return (F.conv2d(x, lap, padding=1) - F.conv2d(y, lap, padding=1)).abs().mean().item()


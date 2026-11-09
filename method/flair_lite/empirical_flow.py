from __future__ import annotations

import torch


class EmpiricalFlow:
    """Flow-matching velocity of the empirical training-image distribution.

    Rectified-flow path x_t = (1 - t) x0 + t x1 with x1 ~ N(0, I) drawn
    independently of the data x0. The optimal (marginal) velocity is

        v(x, t) = E[x1 - x0 | x_t = x] = (x - E[x0 | x_t = x]) / t,
        E[x0 | x_t = x] = sum_i w_i c_i,
        w_i ∝ exp(-||x - (1 - t) c_i||^2 / (2 tau t^2)),

    over the bank of training images c_i. ``tau = 1`` is the exact velocity of
    the empirical distribution; ``tau > 1`` softens the posterior over
    training images (a stand-in for the generalisation of a learned flow
    model, which does not memorise its training set). The field is fully
    determined by the bank and ``tau``: it is a frozen prior and plays the role
    of the paper's pretrained flow model v_theta.
    """

    def __init__(self, clean_bank: torch.Tensor, tau: float = 1.0):
        self.clean = clean_bank.float().contiguous()
        self.tau = float(tau)
        self._flat = self.clean.reshape(self.clean.shape[0], -1).double()
        self._sqnorm = (self._flat * self._flat).sum(dim=1)

    def denoise(self, x_t: torch.Tensor, t) -> torch.Tensor:
        """Posterior mean E[x0 | x_t] under the (tempered) empirical prior."""
        t = float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)
        x = x_t.reshape(x_t.shape[0], -1).double()
        s = 1.0 - t
        # ||x - s c_i||^2 up to a per-row constant (which softmax ignores)
        sq = -2.0 * s * (x @ self._flat.T) + (s * s) * self._sqnorm[None, :]
        logits = -sq / (2.0 * self.tau * max(t, 1e-6) ** 2)
        weights = torch.softmax(logits, dim=1)
        return (weights @ self._flat).reshape(x_t.shape).to(x_t.dtype)

    def velocity_at(self, x_t: torch.Tensor, t) -> torch.Tensor:
        t = float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)
        return (x_t - self.denoise(x_t, t)) / max(t, 1e-4)


def calibrate_regularizer(flow: EmpiricalFlow, clean: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    """Offline accuracy calibration (paper Eq. 14): lambda(t) = 1 / E||v - u||^2, zero for t < 0.2.

    ``clean`` must be held out from the prior bank, otherwise the prior is
    trivially exact on it at small t.
    """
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
                ts_min: float, tau: float) -> dict:
    """Freeze the prior (bank of training images) and calibrate on disjoint held-out training images."""
    if bank_size + calibration_size > train_images.shape[0]:
        raise ValueError("bank and calibration images must be disjoint subsets of the training images")
    bank = train_images[:bank_size].float()
    calibration = train_images[bank_size:bank_size + calibration_size].float()
    flow = EmpiricalFlow(bank, tau)
    timesteps = torch.linspace(1.0, ts_min, n_steps)
    reg_weights = calibrate_regularizer(flow, calibration, timesteps)
    if not torch.isfinite(reg_weights).all():
        raise RuntimeError("non-finite calibration weights")
    return {"clean": bank.contiguous(), "tau": float(tau), "timesteps": timesteps, "reg_weights": reg_weights}


def flow_from_prior(prior: dict) -> EmpiricalFlow:
    return EmpiricalFlow(prior["clean"], float(prior["tau"]))

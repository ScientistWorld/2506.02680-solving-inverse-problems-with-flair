"""The frozen pretrained flow prior shared by every method on this benchmark.

The prior is the 1-rectified-flow model of Liu, Gong & Liu (ICLR 2023)
trained on CelebA-HQ at 256x256 (the model the FLAIR paper uses for its
pixel-space experiment). Network: NCSN++ (score_sde), weights: the published
``checkpoint_10.pth`` (EMA parameters), fetched by ``scripts/download.sh``.

Convention exposed here (the inverse-problem convention used in the briefing):

* images live in [-1, 1];
* ``x_t = (1 - t) * x_0 + t * eps`` with ``t = 1`` pure noise and ``t = 0`` data;
* ``velocity(x_t, t)`` returns the model's estimate of ``d x_t / d t``,
  i.e. of ``eps - x_0``. Hence ``x_0_hat = x_t - t * v`` and
  ``eps_hat = x_t + (1 - t) * v``.

The original model uses the opposite time direction (``s = 1 - t``, ``s = 1``
data) and is called with ``s * 999``; the conversion is done here.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import torch

from .ncsnpp import NCSNpp

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO_ROOT / "data" / "downloads" / "rf_celebahq256" / "checkpoint_10.pth"
IMAGE_SIZE = 256
# The RF training code samples s in [1e-3, 1]; s = 0 would feed log(0) to the
# Fourier time embedding.
_S_MIN = 1e-3


def _celebahq_config() -> SimpleNamespace:
    """``configs/rectified_flow/celeba_hq_pytorch_rf_gaussian.py`` of the RF repo."""
    model = SimpleNamespace(
        sigma_max=378, sigma_min=0.01, num_scales=2000, dropout=0.0, embedding_type="fourier",
        scale_by_sigma=True, normalization="GroupNorm", nonlinearity="swish", nf=128,
        ch_mult=(1, 1, 2, 2, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16,), resamp_with_conv=True,
        conditional=True, fir=True, fir_kernel=[1, 3, 3, 1], skip_rescale=True, resblock_type="biggan",
        progressive="output_skip", progressive_input="input_skip", progressive_combine="sum",
        attention_type="ddpm", init_scale=0.0, fourier_scale=16, conv_size=3, num_classes=None,
    )
    data = SimpleNamespace(image_size=IMAGE_SIZE, num_channels=3, centered=True)
    training = SimpleNamespace(sde="rectified_flow", continuous=False)
    return SimpleNamespace(model=model, data=data, training=training)


def checkpoint_path() -> Path:
    override = os.environ.get("FLOW_PRIOR_CHECKPOINT")
    return Path(override) if override else DEFAULT_CHECKPOINT


def default_device() -> torch.device:
    name = os.environ.get("SOLVER_DEVICE")
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlowPrior(torch.nn.Module):
    """Frozen velocity field ``v(x_t, t)`` in the [-1, 1], t=1-is-noise convention."""

    def __init__(self, network: NCSNpp):
        super().__init__()
        self.network = network.eval()
        for p in self.network.parameters():
            p.requires_grad_(False)
        self.nfe = 0  # number of network evaluations (one per image per call)

    def velocity(self, x: torch.Tensor, t) -> torch.Tensor:
        """Estimated ``eps - x_0`` at ``x_t = x`` and time ``t`` (scalar or (B,) tensor)."""
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        s = (1.0 - t).clamp(min=_S_MIN, max=1.0)
        self.nfe += int(x.shape[0])
        return -self.network(x, s * 999.0)

    def denoise(self, x: torch.Tensor, t) -> torch.Tensor:
        """Clean-image estimate ``x_0_hat = x_t - t * v``."""
        v = self.velocity(x, t)
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, *([1] * (x.ndim - 1)))
        return x - t * v


def load_flow_prior(device=None, checkpoint: Path | None = None) -> FlowPrior:
    device = torch.device(device) if device is not None else default_device()
    path = Path(checkpoint) if checkpoint is not None else checkpoint_path()
    if not path.is_file():
        raise FileNotFoundError(f"flow prior checkpoint missing: {path} (run scripts/download.sh)")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - older pickles; scripts/download.sh pins the file's SHA-256
        state = torch.load(path, map_location="cpu", weights_only=False)
    network = NCSNpp(_celebahq_config())
    model_state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state["model"].items()}
    network.load_state_dict(model_state, strict=True)
    # Use the EMA weights, as the RF sampler does (ema.copy_to on trainable params).
    shadow = state["ema"]["shadow_params"]
    trainable = [p for p in network.parameters() if p.requires_grad]
    if len(shadow) != len(trainable):
        raise RuntimeError(f"EMA has {len(shadow)} tensors, model has {len(trainable)} trainable params")
    with torch.no_grad():
        for p, s in zip(trainable, shadow):
            p.copy_(s.to(p.dtype))
    del state
    if device.type == "cuda":
        # Deterministic kernels so a fixed seed gives a fixed reconstruction.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return FlowPrior(network.to(device))

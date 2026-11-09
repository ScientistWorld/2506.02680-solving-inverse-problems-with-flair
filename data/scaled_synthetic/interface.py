"""Submission interface helpers for the scaled inpainting benchmark.

A method is a directory ``outputs/<name>/`` containing an executable
``solve.sh``. The evaluator calls

    bash outputs/<name>/solve.sh <inputs.npz> <predictions.npy>

with the repository root as working directory. ``inputs.npz`` holds only what
the solver may see:

* ``measurements``: float32 ``(N, M)`` noisy observed pixel values, ordered
  like ``image[:, mask]`` (row-major over the True entries of ``mask``).
* ``mask``: bool ``(1, H, W)``; True where a pixel is observed.
* ``noise_std``: float32 scalar, standard deviation of the observation noise.

The solver must write a float array of shape ``(N, 1, H, W)`` to
``predictions.npy``, one reconstruction per measurement row, in the same order.

These helpers are a convenience for methods. The evaluator does not import
them; it owns its own copy of the instance data and the mask.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_inputs(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        measurements = np.asarray(data["measurements"], dtype=np.float32)
        mask = np.asarray(data["mask"], dtype=bool)
        noise_std = float(np.asarray(data["noise_std"]).reshape(()))
    if mask.ndim == 2:
        mask = mask[None]
    if measurements.ndim != 2 or measurements.shape[1] != int(mask.sum()):
        raise ValueError(
            f"measurements shape {measurements.shape} does not match mask with {int(mask.sum())} observed pixels"
        )
    return {"measurements": measurements, "mask": mask, "noise_std": noise_std}


def save_predictions(path: str | Path, predictions) -> None:
    arr = np.asarray(predictions, dtype=np.float32)
    with open(path, "wb") as f:
        np.save(f, arr, allow_pickle=False)


def write_inputs(path: str | Path, measurements, mask, noise_std: float) -> None:
    """Write an inputs file in the evaluator's format (useful for local tests)."""
    with open(path, "wb") as f:
        np.savez(
            f,
            measurements=np.asarray(measurements, dtype=np.float32),
            mask=np.asarray(mask, dtype=bool),
            noise_std=np.asarray(noise_std, dtype=np.float32),
        )

"""Solver I/O contract for the face-inpainting benchmark.

A method is a directory ``outputs/<name>/`` containing ``solve.sh``. The
evaluator runs, from the repository root,

    bash outputs/<name>/solve.sh <inputs.npz> <predictions.npy>

``inputs.npz`` holds only what a solver may see:

* ``measurements``: float32 ``(N, 3, 256, 256)``, the noisy observed pixels in
  [0, 1] (plus noise); entries outside the mask are 0.
* ``mask``: bool ``(N, 1, 256, 256)``; True where a pixel is observed.
* ``noise_std``: float32 scalar, std of the additive Gaussian observation noise.

The solver writes one reconstruction per instance, in order, as a float array
``(N, 3, 256, 256)`` in [0, 1] to ``predictions.npy``. These helpers are a
convenience for methods; the evaluators keep their own copy of the contract.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_inputs(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        measurements = np.asarray(data["measurements"], dtype=np.float32)
        mask = np.asarray(data["mask"], dtype=bool)
        noise_std = float(np.asarray(data["noise_std"]).reshape(()))
    if measurements.ndim != 4 or measurements.shape[1] != 3:
        raise ValueError(f"unexpected measurement shape {measurements.shape}")
    if mask.shape != (measurements.shape[0], 1) + measurements.shape[2:]:
        raise ValueError(f"mask shape {mask.shape} does not match measurements {measurements.shape}")
    return {"measurements": measurements, "mask": mask, "noise_std": noise_std}


def save_predictions(path: str | Path, predictions) -> None:
    arr = np.asarray(predictions, dtype=np.float32)
    with open(path, "wb") as f:
        np.save(f, arr, allow_pickle=False)


def write_inputs(path: str | Path, measurements, mask, noise_std: float) -> None:
    with open(path, "wb") as f:
        np.savez(f, measurements=np.asarray(measurements, dtype=np.float32),
                 mask=np.asarray(mask, dtype=bool), noise_std=np.asarray(noise_std, dtype=np.float32))

"""Build the hidden test instances once (``eval/test/hidden_inpainting.npz``).

The clean images come from the same procedural generator as the public data,
but with generator seeds drawn from OS entropy that are never written down, so
nothing outside this directory can regenerate them. The observation noise is
drawn once here and frozen in the file, so every method sees exactly the same
measurements. Run only when the file is missing; rebuilding changes the test.
"""

from __future__ import annotations

import argparse
import secrets

import numpy as np

from data.scaled_synthetic.generate import make_image
from eval.test.evaluate import HIDDEN_FILE, IMAGE_SIZE, NOISE_STD, evaluator_mask

NUM_INSTANCES = 256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="overwrite an existing hidden set")
    parser.add_argument("--public", default="data/scaled_synthetic/synthetic_faces.npz")
    args = parser.parse_args()
    if HIDDEN_FILE.exists() and not args.force:
        print(f"{HIDDEN_FILE} exists; not rebuilding")
        return

    seeds: list[int] = []
    while len(seeds) < NUM_INSTANCES:
        seed = secrets.randbits(62)
        if seed > 1_000_000 and seed not in seeds:
            seeds.append(seed)
    targets = np.stack([make_image(seed, IMAGE_SIZE) for seed in seeds]).astype(np.float32)
    del seeds

    with np.load(args.public, allow_pickle=False) as pub:
        public = np.concatenate([np.asarray(pub[k], dtype=np.float32) for k in pub.files], axis=0)
    flat_pub = public.reshape(public.shape[0], -1)
    for i, img in enumerate(targets.reshape(targets.shape[0], -1)):
        if np.abs(flat_pub - img[None]).max(axis=1).min() < 1e-3:
            raise RuntimeError(f"hidden instance {i} duplicates a public image")

    mask = evaluator_mask()
    rng = np.random.default_rng(secrets.randbits(62))
    clean_obs = targets[:, mask].astype(np.float64)
    measurements = clean_obs + NOISE_STD * rng.standard_normal(clean_obs.shape)
    np.savez_compressed(
        HIDDEN_FILE,
        targets=targets,
        measurements=measurements.astype(np.float32),
        mask=mask,
        noise_std=np.asarray(NOISE_STD, dtype=np.float32),
    )
    print(f"wrote {HIDDEN_FILE}: {targets.shape[0]} instances, {int(mask.sum())} observed pixels each")


if __name__ == "__main__":
    main()

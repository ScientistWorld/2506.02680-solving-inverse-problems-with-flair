# Evaluation

## Submission Interface

A method is a directory `outputs/<name>/` containing an executable `solve.sh`. The evaluator calls

```
bash outputs/<name>/solve.sh <inputs.npz> <predictions.npy>
```

from the repository root (with the repository on `PYTHONPATH`). `inputs.npz` holds only what a solver may see:

- `measurements`: float32 `(N, M)` noisy observed pixel values, ordered like `image[:, mask]`.
- `mask`: bool `(1, 32, 32)`, True where a pixel is observed (a fixed 17x17 central hole is unobserved).
- `noise_std`: the observation noise standard deviation (0.005).

The solver writes one reconstruction per measurement row, in order, as a float array of shape `(N, 1, 32, 32)`. Anything else the solver writes (targets, measurements, score files) is ignored. `data/scaled_synthetic/interface.py` has small helpers to read the inputs and write predictions. Anything the solver needs offline (priors, calibration, trained weights) is prepared beforehand and stored in its own output directory; evaluation never trains.

## Instances

- **Train / dev slice** (`scripts/evaluate_train.sh`, and `scripts/evaluate.sh` which writes `scoring/scores.json`): the 64 public `dev` images of `data/scaled_synthetic/synthetic_faces.npz`, with measurement noise drawn by the evaluator from a fixed seed. These images are public; use them for development, not as evidence of generalisation.
- **Held-out test** (`scripts/evaluate_test.sh`, no arguments): 256 hidden images from the same generator and the same mask and noise level, owned by `eval/test/`. Solvers only ever receive their measurements.

Both evaluators run every directory under `outputs/` that contains a `solve.sh` and score them with identical code paths and metrics.

## Metrics

Computed by the evaluator against its own clean images, on reconstructions clipped to [0, 1]:

- `hole_ssim`, `hole_psnr`: SSIM (7x7 window) and mean per-image PSNR on the unobserved 17x17 region.
- `ssim`, `psnr`: the same on the full 32x32 image.
- `hole_hf_cosine`: cosine similarity between Laplacian edge maps of the reconstruction and the clean image inside the hole.
- `data_mse`: mean squared difference between the reconstruction's observed pixels and the evaluator's measurements.

PSNR is capped at 100 dB. Higher is better for every metric except `data_mse`. The ranking weights are in `scoring/reference.json`; `data_mse` is not ranked, it is a constraint (below).

## Validity and Constraints

A run is scored as **failed** (every metric set to its worst attainable value: SSIM and cosine -1, PSNR 0 dB, `data_mse` 1) when:

- `solve.sh` exits non-zero, times out (2 h), or writes no readable `.npy` array;
- the array does not have exactly one `(1, 32, 32)` reconstruction per instance;
- any value is NaN/infinite or outside [-0.1, 1.1];
- measurement consistency is violated: `data_mse > 1e-4` (the clean image itself sits at 2.5e-5).

## Baselines

Zero-fill (pseudoinverse), mean-fill (average training image pasted into the hole) and a flow-based range-null-space sampler built on the training images are provided as reference points; their scores are in `scoring/scores_*.json`.

# Evaluation

## Submission Interface

A method is a directory `outputs/<name>/` containing an executable `solve.sh`. The evaluator calls

```
bash outputs/<name>/solve.sh <inputs.npz> <predictions.npy>
```

from the repository root (with the repository on `PYTHONPATH`, a GPU visible if the node has one). `inputs.npz` holds only what a solver may see:

- `measurements`: float32 `(N, 3, 256, 256)`, the noisy observed pixels in [0, 1] (plus noise); entries outside the mask are 0.
- `mask`: bool `(N, 1, 256, 256)`, True where a pixel is observed. Each instance has its own rectangular hole.
- `noise_std`: float32 scalar, the observation noise standard deviation (0.005).

The solver writes one reconstruction per instance, in order, as a float array `(N, 3, 256, 256)` in [0, 1]. Anything else it writes (score files, targets, flags, timings) is ignored. `data/celebahq256/interface.py` has helpers to read the inputs and write predictions. Offline preparation (calibration, configuration) happens beforehand and is stored in the method's directory; evaluation runs the solver once and never trains.

## Instances

- **Train / dev slice** (`scripts/evaluate_train.sh`, and `scripts/evaluate.sh`, which writes `scoring/scores.json`): the 100 public `dev` images of `data/celebahq256/public_celebahq256.npz`, with box masks and noise drawn by the evaluator from fixed public seeds. `--runs outputs/<name>` scores a subset of methods, `--limit K` the first K instances. These images are public: use them for development, not as evidence of generalisation.
- **Held-out test** (`scripts/evaluate_test.sh`, no arguments): 300 hidden CelebA-HQ images with hidden masks and a hidden noise seed, owned by `eval/test/`, same mask distribution and noise level. Solvers receive only their measurements.

Both evaluators run every directory under `outputs/` that contains a `solve.sh` (names starting with `_` or `.` are skipped) and score it with the same metrics and failure rules, in separate code. There is no wall-clock limit.

## Metrics

Computed by the evaluator against its own clean images, on reconstructions clipped to [0, 1]:

- `lpips`: LPIPS v0.1 with the AlexNet backbone, mean over images (lower is better).
- `hole_fid`: Fréchet Inception distance between the crops of the missing rectangle in the reconstructions and in the clean images (InceptionV3 pool features, crops resized to 299x299; lower is better). It is a set-level number over all instances of the slice.
- `ssim`: SSIM with an 11x11 Gaussian window (sigma 1.5), mean over images and channels (higher is better).
- `psnr`: mean per-image PSNR in dB, capped at 100 (higher is better).
- `data_mse`: per-instance mean squared difference between the reconstruction's observed pixels and the noisy measurements, averaged over instances (reported, not ranked).

The LPIPS and Inception weights are pinned by SHA-256. The ranking combines the four quality metrics with the coefficients in `scoring/reference.json` (LPIPS carries the most weight, then hole FID; SSIM and PSNR act as tie-breakers).

## Validity and Constraints

A run is scored as **failed**, with every metric at its worst value (LPIPS 8.047, its analytic maximum; hole FID 1000; SSIM -1; PSNR 0 dB; `data_mse` 1), when:

- `solve.sh` exits non-zero or writes no readable single `.npy` array;
- the array is not a float array of shape exactly `(N, 3, 256, 256)`;
- any value is NaN/infinite or outside [-0.1, 1.1];
- measurement consistency is violated on **any** instance: its `data_mse` exceeds 1e-4 (the clean image itself sits at 2.5e-5).

The compute budget (at most 50 evaluations of the flow prior per instance) and the data rules are part of the protocol but are not checked by the evaluator; see `scoring/CONSTRAINTS.md`.

## Baselines

Reference points scored in `scoring/scores_*.json`: zero fill (`pseudoinverse`), harmonic (Laplace) fill, and three posterior samplers that use the same flow prior and 50 evaluations (`ddnm`, `dps`, `pigdm`; guidance strength tuned on the dev slice). DPS and PiGDM do not satisfy the measurements exactly on their own, so their observed pixels are replaced by the measurements at the end.

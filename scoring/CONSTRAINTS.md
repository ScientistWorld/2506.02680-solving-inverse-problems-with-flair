# Scientist Constraints

## Data

Use only the 512 `train` images of `data/scaled_synthetic/synthetic_faces.npz` to build priors, calibrate, or train anything. The 64 `dev` images are for development scoring, not training data. Do not add external image datasets, generate additional images with the procedural generator, or try to recover held-out test images.

## Forward Operator

The mask, noise level and measurements are fixed by the evaluator and passed to your solver. Do not change the measurement process; build your operator from the mask you are given.

## Submission

A method is `outputs/<name>/solve.sh`, which reads `inputs.npz` and writes `predictions.npy` (one `(1, 32, 32)` reconstruction per measurement, in order). The solver must not read evaluator files (`eval/`), score files, or anything other than its own artifacts, the public data archive and the inputs it is given. Offline preparation (priors, calibration, training on the train images) happens before evaluation and is stored in the method's directory.

## Evaluation

Score with `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`). Do not edit `eval/` or `scoring/reference.json` when reporting an improved method.

## Compliance Checklist

- [ ] Priors / models built only from the 512 training images.
- [ ] Solver uses the mask, measurements and noise level it is given.
- [ ] Observed pixels stay consistent with the measurements (`data_mse <= 1e-4`).
- [ ] One finite reconstruction in [0, 1] per measurement.
- [ ] Scores come from the unmodified evaluators.

# Scientist Constraints

## Prior

The only learned model a method may use is the frozen rectified-flow CelebA-HQ 256 prior provided in `data/flow_prior/` (weights fetched by `scripts/download.sh`). Do not fine-tune it, train new networks, or use any other pretrained model (other generative models, classifiers, the evaluator's LPIPS or Inception networks, ...).

## Compute Budget

At most **50 evaluations of the flow prior per test image**, counting every forward pass of the network on that image (the paper compares all methods at 50 NFE). Back-propagating through those evaluations is allowed. Several samples per image (ensembles, restarts, best-of-k) share the same 50. Offline work on the public images (e.g. calibration curves) does not count. `FlowPrior.nfe` counts evaluations; report it.

## Data

Use only the 64 calibration and 100 development images in `data/celebahq256/public_celebahq256.npz`. Do not download or use any other face images (CelebA, CelebA-HQ, FFHQ, ...) or datasets, and do not try to recover the held-out test images.

## Forward Operator

The masks, noise level and measurements are fixed by the evaluator and passed to the solver. Use them as given; do not change the measurement process.

## Submission

A method is `outputs/<name>/solve.sh`, which reads `inputs.npz` and writes `predictions.npy` (one `(3, 256, 256)` reconstruction in [0, 1] per instance, in order). The solver must not read evaluator files (`eval/`, including through git history), score files, or anything other than its own directory, `data/`, the code it imports and the inputs it is given. It must not access the network.

## Evaluation

Score with `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`). Do not edit `eval/`, `data/flow_prior/` or `scoring/reference.json` when reporting an improved method.

## Compliance Checklist

- [ ] The flow prior is the only learned model, used frozen.
- [ ] At most 50 prior evaluations per image, all samples included.
- [ ] Only the public calibration/dev images are used.
- [ ] The solver uses the masks, measurements and noise level it is given and reads nothing from `eval/`.
- [ ] Every reconstruction agrees with the measurements on observed pixels (per-image `data_mse <= 1e-4`).
- [ ] One finite float reconstruction in [0, 1] per instance.
- [ ] Scores come from the unmodified evaluators.

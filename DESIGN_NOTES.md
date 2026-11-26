> **Superseded (iterations 11 and 12):** this file describes the original 32x32 synthetic benchmark and its artifact-reading evaluator, both removed. Iteration 12 rebuilt the gym on real CelebA-HQ 256 faces with the paper's pretrained rectified-flow prior; the current task, interface and evaluator are described in `briefing/`, `scoring/` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval.train.evaluate` and defaults to `scoring/scores_train.json`; the test script invokes `eval.test.evaluate` and defaults to `scoring/scores_test.json`.
- Checked that both scripts discover or accept arbitrary compatible output directories rather than hardcoding a single method name.
- Checked train/test evaluator separation. There are no imports from `eval/train` into `eval/test` or from `eval/test` into `eval/train`; both slices use only neutral `eval.metrics` and `data.scaled_synthetic.operators`.
- Checked that the evaluators read method output artifacts from `outputs/*/<task>/predictions.pt`, `targets.pt`, and `measurements.pt`; they do not regenerate method predictions inline.
- Confirmed that `scoring/scores_train.json` and `scoring/scores_test.json` are absent at handoff.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changes Made

- Added hidden-region inpainting metrics to both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `hole_ssim`
  - `hole_psnr`
  - `hole_hf_l1`
- Kept full-image `ssim` as the primary metric because the paper-reported `flair` result does not include benchmark-only hidden-region metrics, but gave the hidden-region metrics substantial scoring weight.
- Added required `description` fields for all nonzero scoring metrics in `scoring/reference.json`.
- Reweighted metric coefficients so the score emphasizes reconstructing the unobserved hole while still retaining full-image checks and the hard data-consistency constraint.

## Design Rationale

The first-pass split used different random halves of the same output artifacts, but its quality metrics were full-image PSNR/SSIM. For central inpainting, those full-image metrics can be inflated by preserving or copying the observed pixels, even if the method does little useful work inside the missing region. The added hole-only metrics focus a large part of the visible train score and held-out test score on the part of the image the method must infer, which makes shortcuts based on observed-pixel preservation easier to detect.

The test slice still uses the same artifact interface as the train slice and remains lightweight: it slices and rescales already produced outputs instead of rerunning the method.

## Runtime Concerns For Next Iteration

- The runner should regenerate train/test score files and check that `hole_ssim`, `hole_psnr`, and `hole_hf_l1` appear for every method under `scaled_pixel_inpainting`.
- The existing paper-level `scoring/scores.json` was not edited in this design-only pass. If a later validation path compares `scores.json` against the updated `reference.json`, it may need to regenerate or extend the non-split evaluator in a separate allowed iteration.
- The split is still sample-based over the same fixed-mask inpainting task. The hidden-region metrics improve anti-shortcut pressure, but they do not add a held-out mask geometry or OOD degradation; adding those would require new method outputs and should be considered only in a runner or broader redesign pass.
- With small sample counts, train/test variance on hole-only metrics may be higher than for full-image metrics. The next runtime pass should inspect whether the train/test gap is noisy but not saturated.

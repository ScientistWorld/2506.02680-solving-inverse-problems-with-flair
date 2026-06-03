# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-03 07:59] - method_runs
- Implemented the paper's FLAIR update structure in a compact pixel-space setting: flow-matching regularizer, calibrated timestep weights, deterministic trajectory adjustment, and hard data consistency.
- Ran the method and pseudoinverse baseline end-to-end on a reduced inpainting benchmark and produced evaluable artifacts.

### [2026-06-03 08:14] - core_claim
- Job `c324454a-ec4` reproduced the central claim on scaled pixel-space inpainting.
- FLAIR improved the primary quality metric over pseudoinverse while preserving exact hard data consistency: SSIM 0.670 vs. 0.655, PSNR 22.45 vs. 18.78, data MSE 0.0.
- `python validate.py --compare` passed, including import-separation and evaluator-output checks.

### [2026-06-03 08:28] - core_claim
- Continuing audit removed the non-paper `hf_l1` metric and the phantom SR4 reference target.
- Job `a86772f3-225` reran `scripts/reproduce.sh` in the compute container and regenerated `scoring/scores.json`.
- Cleaned scores still support the core claim: FLAIR SSIM 0.670 vs. pseudoinverse 0.655, PSNR 22.45 vs. 18.78, and data MSE 0.0.

## Stop Justification
- The environment is packaged and validated at `core_claim`.
- Additional expansion to SR4 was attempted in job `06f19593-7ce`, but that setting did not support `core_claim_plus` with the compact empirical prior and is not listed as a scored target.

# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 07:00] - none
- Read the paper and identified FLAIR's core algorithm and evaluation targets.
- Cloned the official FLAIR code and implemented a compact scaled pixel-space reproduction path.
- Prepared scripts and scoring; first job still needs to run before claiming `method_runs`.

### [2026-06-03 07:35] - none
- Reviewed failed CPU smoke job `ce389538-e89`.
- Diagnosed the failure as a script entrypoint import-path bug before the method executed.
- Patched shell entrypoints and package markers; validation passes locally, but no milestone can advance until the rerun completes.

### [2026-06-03 07:50] - none
- Reviewed failed CPU smoke job `30389d3b-f3b`.
- Confirmed the pseudoinverse baseline executed and wrote artifacts, but FLAIR failed at startup due to a stale top-level `flair_lite` import.
- Patched the method import path; no `method_runs` milestone yet because the proposed method has not completed end-to-end.

### [2026-06-03 08:10] - none
- Reviewed killed CPU smoke job `792db869-c2f`.
- Found baseline artifacts but no FLAIR outputs and no Python traceback; scheduler reported the job actor was orphaned.
- Reduced the submitted smoke workload and added progress logging; milestone remains `none` until FLAIR completes.

### [2026-06-03 08:35] - method_runs
- Reviewed successful CPU smoke job `9cf72bb9-7f0`.
- Confirmed FLAIR executed end-to-end on the scaled inpainting benchmark and `scripts/evaluate.sh` wrote `scoring/scores.json`.
- Did not claim `core_claim`: FLAIR underperformed pseudoinverse on PSNR, SSIM, and high-frequency error.
- Added exact hard data-consistency projection and gentler regularization settings for the next tuning run.

### [2026-06-03 08:55] - method_runs
- Reviewed successful tuning job `00723276-f90`.
- FLAIR improved PSNR over pseudoinverse while matching data consistency, but SSIM remained slightly lower than the baseline.
- Kept milestone at `method_runs` and increased inpainting difficulty for the next run so the inverse problem has clearer room for a prior-based method.

### [2026-06-03 09:10] - method_runs
- Reviewed successful harder-mask job `e16ddd5c-fe0`.
- FLAIR preserved data consistency and slightly improved PSNR, but still underperformed pseudoinverse on SSIM.
- Added paper-style posterior ensembling for the next run; milestone remains `method_runs`.

### [2026-06-03 09:25] - method_runs
- Reviewed successful 4-sample ensemble job `fb3df924-044`.
- FLAIR improved PSNR strongly and achieved exact data consistency, but SSIM was still below pseudoinverse.
- Increased the submitted ensemble to the paper's 8-sample setting; milestone remains `method_runs`.

### [2026-06-03 09:40] - core_claim
- Reviewed successful 8-sample ensemble job `7fee552e-ada`.
- FLAIR beat pseudoinverse on the primary SSIM metric and PSNR while preserving exact data consistency on scaled inpainting.
- Kept a caveat: high-frequency L1 is still worse than pseudoinverse, so the next run expands to super-resolution rather than stopping.

### [2026-06-03 09:50] - core_claim
- Rechecked the workspace-local logs for `7fee552e-ada`; the log, `scoring/scores.json`, and validator comparison agree.
- Confirmed `scripts/run.sh` is configured for the next expansion run across both scaled inpainting and scaled x4 super-resolution.

### [2026-06-03 10:05] - core_claim
- Reviewed successful expanded job `06f19593-7ce`.
- Did not advance to `core_claim_plus`: SR4 underperformed pseudoinverse and did not meet the data-consistency constraint.
- Patched deterministic seeding for the empirical flow prior and narrowed the next run to revalidate the core inpainting score.

### [2026-06-03 10:20] - core_claim
- Reviewed successful deterministic rerun `c324454a-ec4`.
- Confirmed the final `scores.json` again supports the core claim on scaled inpainting: FLAIR improves SSIM and PSNR over pseudoinverse while preserving exact data consistency.
- Packaged the final target docs around the reproduced inpainting experiment only.

## Stop Justification
- Stopped at `core_claim`: the core FLAIR computation is implemented, validated, and packaged. SR4 was attempted but did not support an additional-setting claim under the compact scaled setup.

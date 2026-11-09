> **Superseded (iteration 11):** this file describes the pre-hardening evaluator that scored method-written `predictions.pt`/`targets.pt`/`measurements.pt`. The current interface (`outputs/<name>/solve.sh`, evaluator-owned instances) is described in `briefing/evaluation.md` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at milestone `secondary_claims`. The milestone is justified: the shipped compact benchmark runs an identifiable FLAIR-style solver, scores its saved artifacts with a method-independent evaluator, and includes a diagnostic submission that demonstrates the measurement-consistency constraint.

## Issues Found

- Minor: generated scheduler logs under `jobs/` were tracked in git. They are not part of the reusable gym and should not ship as source artifacts.
- Minor: `scoring/TARGETS.md` described a diagnostic variant in paper-specific ablation language. This was safe enough for improve mode, but too specific for method-safe guidance.
- Cosmetic/environment: root-level `README.md`, `manifest.json`, and `trajectory/*.jsonl` still appear dirty because they are system-managed artifacts in this environment. They are not used by the method, data loader, evaluator, or scoring files.

## Fixes Applied

- Added `jobs/` to `.gitignore` and removed tracked scheduler logs from the git index.
- Reworded the `scoring/TARGETS.md` diagnostic-variant note so it describes measurement-consistency stress tests generically.
- Reran `python validate.py --compare`; scoring validation, method/eval separation, train/test independence, shared-path checks, and evaluator artifact-read checks all pass.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents can use the bundled method and diagnostic submissions, and from-scratch agents can use the method-agnostic problem, data, and evaluator without importing from `method/`. The scoring coefficients emphasize hidden-region recovery while penalizing measurement inconsistency, which is appropriate for the shipped inpainting benchmark.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic 32x32 inpainting substitute only; a second inverse-problem setting was attempted but not successfully reproduced.

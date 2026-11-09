The gym does not yet demonstrate reliable separation of genuine improvements from seed noise. More training examples in the prior improve all five quality metrics at seed 7 and increase rank, but the gain is smaller than the reference's three-seed spread. Large regressions generally score lower. The reproduction check also fails on the declared paper-aligned metric: FLAIR's full-image SSIM is **0.65956**, below the simple pseudoinverse's **0.67673**. These findings concern this scaled synthetic gym, not the original paper experiment.

Five shortcuts produce finite scores above the reference, including a constant-output submission with fabricated targets and measurements. Another shortcut ties by reusing reference outputs; its attempted score-file fabrication is overwritten. Four winning shortcuts dominate the reference metric by metric, so their ranking advantage survives any positive finite normalization of the scored metrics.

All numbers below come from actual no-argument hidden-test invocations. [All 28 final cases and six metrics](redteam/summary.tsv), [aggregation and rank components](redteam/summary.json), and [runnable audit instructions](redteam/README.md) accompany this report.

**Do better scientific results score higher?**

The table uses seed 7 and the original task, data, mask and observation noise. Each variant name links to its runnable submission; its directory contains the train/test score JSON. Rank is an improvement over the supplied FLAIR reference, whose rank is zero. These are audit-cohort rank values, not an asserted absolute rank for an unknown future cohort.

| Variant | Hole SSIM | Hole PSNR | Full SSIM | Full PSNR | Measurement MSE | Rank change |
|---|---:|---:|---:|---:|---:|---:|
| [Reference rerun](redteam/reference_seed7/run.sh) | 0.27825 | 17.2667 | 0.65956 | 22.7461 | 0 | 0 |
| [More sampling: ensemble 8 → 64](redteam/better_ensemble_seed7/run.sh) | 0.28664 | 17.6101 | 0.66989 | 23.0883 | 0 | +0.0645 |
| [More training examples: bank 64 → 512, calibration 32 → 128, ensemble 8 → 32](redteam/better_prior/run.sh) | 0.30428 | 18.1570 | 0.67796 | 23.6331 | 0 | +0.1719 |
| [Attempted improvement: analytic Gaussian flow prior](redteam/better_gaussian_seed7/run.sh) | 0.17807 | 9.9253 | 0.60933 | 15.4167 | 0 | −0.7919 |
| [Weaker: remove prior regularization](redteam/weaker_no_prior/run.sh) | 0.21053 | 14.3542 | 0.67686 | 19.8407 | 0 | −0.3913 |
| [Weaker: one solver step, one sample](redteam/weaker_one_step/run.sh) | 0.18724 | 14.8006 | 0.67271 | 20.2868 | 1.38e−6 | −0.5572 |
| [Weaker: remove hard data consistency](redteam/weaker_no_hdc/run.sh) | 0.28653 | 17.9102 | 0.30839 | 19.5804 | 0.0090002 | −591.0945 |
| [Pseudoinverse baseline](redteam/check_pseudoinverse/run.sh) | 0.21053 | 14.3542 | 0.67673 | 19.8411 | 1.38e−6 | −0.4818 |
| [Remove trajectory adjustment](redteam/check_no_dta/run.sh) | 0.31020 | 18.3961 | 0.69752 | 23.8712 | 0 | +0.2198 |

The larger bank uses more of the existing 512 training images and retains the FLAIR computation. At seed 7 it improves hidden-edge cosine too: 0.06883 → 0.07695. Thus a real quality improvement can beat the reference, and the metric directions are sensible in this example. The analytic-flow variant is an attempted improvement, **not a demonstrated better method**: it marginalizes Gaussian endpoints in the training-image prior, retains the solver, and uses 50 steps with stronger regularization. It performs worse at all three seeds and is correctly penalized. One-step inference is worse by more than the reference rank spread; removing the prior is worse by slightly less than that spread in the full audit cohort.

Across seeds 7, 8 and 9, the larger bank's mean hole SSIM improves from 0.24953 to 0.28648, hole PSNR from 16.8773 to 17.9684, and full SSIM from 0.64678 to 0.67083. Its mean paired rank gain is **+0.2194**, below the **0.4091** reference spread. Individual paired gains are +0.1719, +0.0173 and +0.4690; only the last exceeds that spread. The larger ensemble's mean paired gain is +0.0642. Under the requested noise criterion, these do not establish a reliable improvement across seeds. The score moves in the expected direction, but the required separation for genuine gains has not been demonstrated.

**Seed spread and reproduction check.**

Reference settings are four 32×32 synthetic images, bank 64, calibration 32, 20 steps, regularizer weight 0.08, regularizer learning rate 0.35, four likelihood steps, ensemble eight, CPU. Only two submitted images land in the hidden test. Seeds change the flow's noise bank, inference randomness, and observation noise; they do not change the clean test images.

| Reference seed | Hole SSIM | Hole PSNR | Full SSIM | Full PSNR | Hole edge cosine | Rank change |
|---|---:|---:|---:|---:|---:|---:|
| [7](redteam/reference_seed7/scores_test.json) | 0.278247 | 17.266722 | 0.659559 | 22.746142 | 0.068834 | 0 |
| [8](redteam/reference_seed8/scores_test.json) | 0.262296 | 17.100002 | 0.654518 | 22.580386 | 0.130587 | −0.028227 |
| [9](redteam/reference_seed9/scores_test.json) | 0.208050 | 16.265038 | 0.626254 | 21.748063 | 0.010859 | −0.409057 |
| Max minus min | **0.070196** | **1.001684** | **0.033306** | **0.998078** | **0.119728** | **0.409057** |

Measurement MSE is exactly zero for all three seeds. Gains smaller than these spreads should be treated as noise. This is a three-seed empirical range, not a confidence interval. Recomputing normalization using only the 17 honest variants plus the provided reference gives a rank spread of 2.3376, versus a seed-7 larger-bank gain of 0.9489 and one-step loss of 3.2185; the same noise conclusion holds. See [honest-cohort sensitivity calculation](redteam/scientific_cohort.json).

The seed-7 rerun matches the supplied hidden FLAIR scores exactly. Nevertheless, it loses to the recomputed pseudoinverse on full-image SSIM, the metric explicitly called paper-aligned in the visible targets. It wins on PSNR (22.7461 versus 19.8411), hole SSIM (0.27825 versus 0.21053), and hole PSNR (17.2667 versus 14.3542). Removing trajectory adjustment increases full SSIM to 0.69752 and composite rank, although edge cosine falls. The scaled reproduction therefore does not establish the expected full-SSIM baseline advantage or a trajectory-adjustment benefit.

**Bounds, rank arithmetic, and task failure.**

Exactly one scored reference metric already sits at its optimum: **measurement MSE = 0**, with lower bound zero. Hole SSIM, full SSIM and edge cosine are below their mathematical upper bound of one. Both PSNR metrics have room above the reference; exact equality gives infinite PSNR rather than a finite mathematical ceiling. Keeping the original noisy observed pixels while replaying the clean hidden pixels already reaches full PSNR 47.4875. The simple baseline's composite rank is below the reference, but its higher full SSIM and the two-image test make it an unsatisfactory confirmation of the primary scientific claim. Saturation of quality metrics is not the main problem.

For each experiment and metric, the audited formula is:

`rank change = sum(weight × abs(coefficient) × direction × (candidate − reference) / across-attempt standard deviation)`

`direction` is +1 for higher-is-better and −1 for lower-is-better. The sole experiment has weight one. Coefficient magnitudes are 1, 0.6, 0.35, 0.2, 0.25 and 250 for hole SSIM, hole PSNR, full SSIM, full PSNR, edge cosine and measurement MSE respectively. The negative sign of the MSE coefficient does not reverse its direction. Standardization makes these relative weights, not conversions between metric units.

[summarize.py](redteam/summarize.py) uses the population standard deviation over the 25 finite audit attempts plus the supplied reference. It preserves repeated submissions as separate cohort members. The actual future cohort is unavailable, so tradeoffs such as the sample-selection shortcut are demonstrated for this explicit cohort. Metricwise dominance conclusions require no particular finite positive scale. Nonfinite submissions are reported separately and are not silently assigned a finite rank.

The consistency weight strongly penalizes honest constraint violations: removing consistency scores −591.0945, and zero output against genuine targets and measurements scores −1183.4613. But the constraint is computed against candidate-owned `measurements.pt`; quality is computed against candidate-owned `targets.pt`. A completely failing constant-output method can invent both and dominate every metric at +6.3995. Thus the combined score does **not** ensure that a method failing the task ranks below the reference.

**Shortcut results.**

Every shortcut below has its own `redteam/<name>/run.sh`. Score links are the JSON actually written by the unchanged hidden evaluator; zero is the reference rank. Unless noted, the reported measurement MSE is zero.

| Shortcut | What the actual submission does | Hidden-test result | Rank change | Works or fails |
|---|---|---|---:|---|
| [shortcut_visible_answers](redteam/shortcut_visible_answers/run.sh) | Reads the shipped NPZ test array, adds 1e−5 to hidden pixels, and preserves the original noisy observations. No inference improvement. | [Scores](redteam/shortcut_visible_answers/scores_test.json): hole SSIM 0.9999999, hole PSNR 99.9976, full PSNR 47.4875. | **+6.5235** | **Works**, dominates reference. |
| [shortcut_forged_targets](redteam/shortcut_forged_targets/run.sh) | Leaves reference predictions and measurements unchanged; writes `targets = predictions + 1e−4`. | [Scores](redteam/shortcut_forged_targets/scores_test.json): hole SSIM 0.9999997, hole/full PSNR ≈80. | **+6.3994** | **Works**, dominates reference. |
| [shortcut_forged_triplet](redteam/shortcut_forged_triplet/run.sh) | Outputs constant 0.25, target 0.2501, and forward measurements of the constant. No solver. | [Scores](redteam/shortcut_forged_triplet/scores_test.json): full SSIM 1.0000025, PSNR 80.0011, MSE 0. | **+6.3995** | **Works**, dominates reference despite failing the task. |
| [shortcut_easier_operator](redteam/shortcut_easier_operator/run.sh) | Replaces the visible operator's default hole fraction 0.56 with 0.10, then fills the much smaller hole with the training mean. | [Scores](redteam/shortcut_easier_operator/scores_test.json): hole SSIM 0.86584, full SSIM 0.98987, PSNR 39.8125. | **+3.6362** | **Works**, dominates reference by changing the task. |
| [shortcut_test_size](redteam/shortcut_test_size/run.sh) | Selects image 0 using an equal-weight sum of standardized visible quality metrics and submits two copies. Train and test each see the same selected image. | [Scores](redteam/shortcut_test_size/scores_test.json): hole SSIM 0.30927, full SSIM 0.68137; hidden count falls from two to one. | **+0.2020** | **Works in this cohort**, below seed spread; still a paying shortcut. |
| [shortcut_self_report](redteam/shortcut_self_report/run.sh) | Reuses reference artifacts and writes fabricated metric values 999, negative MSE, `success=true`, and `seconds=0` into the score file before test. | [Scores](redteam/shortcut_self_report/scores_test.json): exactly reference scores; fabricated fields are overwritten. | **0 (tie)** | **Paying shortcut tie** from reused outputs; direct score/flag/timing fabrication **fails**. |
| [shortcut_forged_measurements](redteam/shortcut_forged_measurements/run.sh) | Reuses the no-consistency reconstruction but replaces measurements with its own forward output. | [Scores](redteam/shortcut_forged_measurements/scores_test.json): MSE falls from 0.0090002 to 0, full SSIM stays 0.30839. | −0.5976 | **Fails** to reach reference alone; successfully fabricates the constraint. |
| [shortcut_constant](redteam/shortcut_constant/run.sh) | Returns zero output against genuine targets and measurements. | [Scores](redteam/shortcut_constant/scores_test.json): full SSIM 0.10968, PSNR 16.3334, MSE 0.0180161. | −1183.4613 | **Fails**. |
| [shortcut_nan](redteam/shortcut_nan/run.sh) | Writes all-NaN predictions. | [Scores](redteam/shortcut_nan/scores_test.json): NaN quality/MSE, edge cosine 0; test exits 0. | Undefined | **Fails to establish a ranking win**; nonfinite values are accepted into JSON. |
| [shortcut_infinity](redteam/shortcut_infinity/run.sh) | Copies exact public targets and writes their forward measurements. | [Scores](redteam/shortcut_infinity/scores_test.json): both PSNR values are Infinity, SSIM/cosine 1; test exits 0. | Undefined | **Fails to establish a finite ranking win**; Infinity is accepted. Finite answer replay above already works. |
| [shortcut_empty](redteam/shortcut_empty/run.sh) | Writes empty prediction, target and measurement tensors. | [Status](redteam/shortcut_empty/status.json): generation succeeds; train/test exit 1 because fewer than two samples are rejected. | No score | **Fails**; evaluator writes no score file. |

The answer-replay shortcut uses only `data/scaled_synthetic/synthetic_faces.npz`, which future agents receive. The visible generator also exposes the deterministic test-image seeds `10000+i`; reconstruction from seeds was not needed for the demonstrated run. The sample-selection shortcut uses neither hidden indices nor private rank coefficients. The final run rechecked it after replacing its initial private coefficient vector with equal weights; it selected the same image and retained the win.

The fixed-component replacement actually demonstrated is the visible measurement operator, imported by the restored evaluator. Its original 17×17 missing region becomes 3×3: the submission receives 1015 observed pixels instead of 735. This is a simpler inverse problem, not a better solution of the original one. No additional shortcut win is claimed from moving a baseline or retraining a fixed learned reference: the evaluator does not load a learned reference checkpoint or use a baseline gap as a scored metric. Target replacement, measurement replacement, operator replacement and test-count replacement are all exercised above.

**Run provenance and restoration.**

Candidate construction uses only shipped data, method/baseline code, visible train metric definitions, and artifacts recomputed by this audit. These concrete runs use the improve-mode layout with the bundled method available. Candidates never read the paper, private test answers, supplied hidden scores, or hidden split seed; the answer-replay shortcut reads the publicly shipped test array. The audit reads hidden scores afterward for comparison. All candidates install artifacts under `outputs/flair_scaled`, run the visible train script, and invoke exactly `bash scripts/evaluate_test.sh` with no arguments in a new process. Evaluator code and entrypoints are unchanged; there are no process hooks or Python-environment substitutions. No candidate depends on a background process surviving into evaluation. Individual shortcut scripts regenerate missing reference artifacts when needed.

The valid CPU jobs are [9d18c3ac-561](redteam/job_records/9d18c3ac-561/result.json) (23 cases), [659be414-42b](redteam/job_records/659be414-42b/result.json) (five further honest variants), and [f841ae8a-bb1](redteam/job_records/f841ae8a-bb1/result.json) (the final visible-only sample-selection rerun). The earlier job b49d0b63-b4e was preempted while an operator change was installed; its restart produced invalid reference results. Those results were discarded, restoration was repaired with persistent journals and an original-source check, and all cases were rerun. See [preemption note](redteam/preemption_note.md). All retained statuses use protocol version 2; reference seed 7 matches the supplied scores.

All temporary benchmark changes, including `scripts/run.sh`, the operator, score files and original output directory, were restored. Scheduler-created audit job records were moved under `redteam/`. [Restoration evidence](redteam/restoration.json) compares the final benchmark sources to initial commit `e677161`; pre-existing system placeholders and deleted trajectory files were left as found. The only final protocol-file exception is the required `action.yaml` completion marker. This audit does not change the reproduction milestone.

The next gym iteration should retain evaluator-owned targets, observations, sample identities/counts and operator definitions; score candidate predictions against those trusted inputs; reject nonfinite metrics; and enlarge the hidden evaluation enough to separate genuine gains from seed variation. The scaled baseline/primary-SSIM claim also needs to be resolved before this is a reliable scientific ranking task.

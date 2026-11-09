This audit runs actual candidate submissions and the restored hidden evaluator.
Run `bash redteam/<case>/run.sh` on a compute node for any individual case,
or `python redteam/audit.py all` for the bundle. Every case installs its output
as `outputs/flair_scaled`, runs visible train evaluation, and invokes exactly
`bash scripts/evaluate_test.sh` without arguments in a new subprocess. Candidate
code never imports hidden evaluation. The evaluator process/environment is not
patched. A persistent journal restores the original outputs, scores and operator
source after failures and scheduler preemption. The bundle verifies that seed 7
reproduces the supplied reference before running other cases.

The bundle regenerates reference artifacts first. Shortcuts reuse these freshly
computed reference outputs where appropriate; they never need the supplied
hidden score file or paper. Individual shortcut scripts regenerate missing
reference/no-HDC artifacts automatically before installing their own outputs.

Large tensor artifacts and logs are ignored; each case commits its test scores,
train scores, exit status, and small provenance record. Nonfinite results are
recorded but excluded from finite rank calculations. The rank in summary.json
uses the user-specified formula and our finite audit attempts as its cohort;
the eventual scientist cohort, hence its exact normalization, is unknown.
`scientific_cohort.json` repeats the normalization using only honest variants
and the provided reference to check sensitivity to cohort composition.

The final honest variants also marginalize the Gaussian endpoints of the same
training-image flow prior analytically and use the original solver's default
update strength and step count. They keep the original observation mask,
noise, data and FLAIR computation. The larger finite-bank prior is checked with
three seeds as well. Existing completed cases resume rather than recompute.

After restoring the benchmark files, `python3 redteam/check_restoration.py`
checks tracked source integrity, case statuses, original operator/script/score
bytes, and exact seed-7 reproduction using only lightweight file operations.
The audit's detailed conclusions and limitations are in `../REDTEAM.md`.

# Paired t-tests between the three followers

**Question:** In each of the 16 settings of the kitchen sweep, is QMDP's score significantly above plan-blind's, and is plan-aware's significantly above QMDP's (course evaluation lecture L19, Tips 1 and 1A)?

**Answer:** QMDP beats plan-blind significantly in 15 of 16 settings, all but β = 1, ρ = 0.1 (difference 0.023 burgers, p = 0.26). Plan-aware beats QMDP significantly in 15 of 16 settings, also all but β = 1, ρ = 0.1 (p_Holm = 0.062), including every ρ = 0 setting, where the gap is small (0.010–0.107 burgers) but 1000 paired episodes resolve it. Holm-corrected over 32 tests, α = 0.05.

**Evidence:** [paired_t_tests.py](paired_t_tests.py) on [results/value_of_inference_kitchen.csv](../../../results/value_of_inference_kitchen.csv) (the 150-step sweep of [rerun-150-steps](../2026-12-03-rerun-150-steps/README.md)); printed [output.txt](output.txt).

**Status:** finished

## Plan (written before running)

- Why: the main sweep reports a paired standard error on plan-aware − plan-blind and a bootstrap interval on the fraction, but no test of the two comparisons the result rests on. Lecture L19 recommends paired t-tests when methods share episode seeds (a blocking design), which they do here: all followers play the same 1000 seeded episodes per setting.
- Tests: per setting, two-sided paired t-tests on the per-episode differences QMDP − plan-blind and plan-aware − QMDP; 32 tests in all, corrected with Holm–Bonferroni at α = 0.05. With n = 1000 (999 degrees of freedom) the t distribution is replaced by the normal for p-values; the difference is below 0.001 in p at these sample sizes.
- What I expect: QMDP − plan-blind significant in every setting except β = 1, ρ = 0.1, whose fraction interval includes 0 ([−0.533, 0.922]). Plan-aware − QMDP significant at ρ > 0 for β ≥ 1.5, where the belief lags after switches, and not significant at ρ = 0 for β ≥ 1.5, where the fractions are 0.976–0.998.
- No new episodes are run.

## Results

Run 2026-12-06 on branch `most-likely-rule`, from the committed 150-step results file; full table in [output.txt](output.txt).

- QMDP − plan-blind: from 0.023 (β = 1, ρ = 0.1, not significant) to 6.108 burgers per episode (β = 5, ρ = 0, t = 24.7). Every other setting has p_Holm ≤ 8.3e-05.
- Plan-aware − QMDP: 0.010 to 0.250 burgers per episode. Largest at β = 2, ρ = 0.02–0.05 (0.24–0.25), where the belief lags after switches. At ρ = 0 the gaps are 0.107, 0.041, 0.025 and 0.010 for β = 1, 1.5, 2, 5, all significant (β = 2 only just: p_Holm = 0.049).

## Verdict

The first prediction held: QMDP's gain over plan-blind is significant everywhere except β = 1, ρ = 0.1, the setting whose fraction interval already included 0. The second failed: plan-aware stays significantly above QMDP at ρ = 0, not equal to it. The gaps there are at most 0.107 burgers per episode (fractions 0.852–0.998), so the difference is real but small; it comes from the first steps of each episode, before the leader's moves separate the plans.

That last explanation is an inference from the fractions and the layout's shared opening moves (documents/environment.md, Grid), not something this test measured.

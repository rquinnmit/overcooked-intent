# Isolating the belief update under two decision rules

**Question:** Does updating the belief from the leader's moves (X) raise the score under both decision rules, QMDP (A) and most-likely-plan (B), in every setting of the kitchen sweep? That is, are A + X − A and B + X − B above 0 by paired t-tests (course evaluation lecture L19, Tip 2 with Tip 1A)?

**Answer:** Yes. The belief update raises the score under both rules, significantly in 15 of 16 settings each (all but β = 1, ρ = 0.1), Holm-corrected over 32 tests. Pooled over all 16 000 paired episodes per rule, it adds 1.278 ± 0.049 burgers per episode under QMDP and 1.502 ± 0.056 under most-likely-plan (t = 51.5 and 52.2). It helps the most-likely rule more in 12 of 16 settings, because that rule without the update commits to full cook while QMDP without it hedges.

**Evidence:** [isolate_belief_update.py](isolate_belief_update.py), printed [output.txt](output.txt), the new follower's episodes in [results/isolate_belief_update.csv](../../../results/isolate_belief_update.csv).

**Status:** finished

## Plan (written before running)

- The four followers, all on the same value-iteration Q-table per setting and the same 1000 episode seeds:
  - A = plan-blind: the QMDP rule with the belief fixed at the uniform prior (from `results/most_likely_rule.csv`).
  - A + X = QMDP: the QMDP rule on the updating belief (same file).
  - B = most-likely-plan with the belief fixed at the prior. The prior is uniform and `Belief.most_likely` breaks ties to the first listed plan, so B always acts as the plan-aware follower would under full cook. New in this experiment.
  - B + X = most-likely-plan on the updating belief (same file).
- Tests: per setting, two-sided paired t-tests of (A + X) − A and (B + X) − B; Holm–Bonferroni over the 32 tests at α = 0.05; normal p-values (n = 1000). Then one pooled paired t-test per rule over all 16 000 setting-episode pairs, and one pooled over both rules, as the slide suggests.
- What I expect: B is worse than A in most settings, because B commits to full cook while A hedges across plans, so B + X − B is larger than A + X − A in most settings. Both differences significant everywhere except possibly β = 1, ρ = 0.1, where the value of plan information is 0.064 burgers.
- What would change the conclusion: B + X − B not significant in settings where A + X − A is, which would mean the belief update helps QMDP but not the simpler rule.

## Results

Run 2026-12-06 on branch `most-likely-rule`, about 70 s for the new follower; full tables in [output.txt](output.txt). The blocks of the paired design are the episode seeds: all four followers play the same 1000 episodes per setting.

- (A + X) − A, QMDP: 0.023 (β = 1, ρ = 0.1, p = 0.26) to 6.108 burgers per episode (β = 5, ρ = 0); the same numbers as [paired-t-tests](../2026-12-06-paired-t-tests/README.md), whose first comparison is this one.
- (B + X) − B, most-likely-plan: 0.058 (β = 1, ρ = 0.1, p_Holm = 0.069) to 5.807 (β = 5, ρ = 0); every other setting p_Holm ≤ 4.7e-07.
- B alone (always full cook) scores below A alone (plan-blind) in 14 of 16 settings; the exceptions are β = 5, ρ = 0 (11.013 vs 10.924) and β = 5, ρ = 0.1 (14.309 vs 14.100).
- Pooled: QMDP rule 1.278 ± 0.049 (n = 16 000), most-likely rule 1.502 ± 0.056 (n = 16 000), both rules 1.390 ± 0.037 (n = 32 000, t = 73.1).

## Verdict

Every prediction held: both differences are significant everywhere except β = 1, ρ = 0.1; B scores below A in most settings (14 of 16); and the update's gain is larger under B in most settings (12 of 16). The effect of the belief update does not depend on the decision rule. Together with [most-likely-rule](../2026-12-06-most-likely-rule/README.md), which found that the most-likely rule with the update scores at or below QMDP, the picture is: inference is what drives the score under either rule, and hedging adds to it.

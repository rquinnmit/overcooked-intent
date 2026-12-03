# Sweep four values of β and four of ρ

**Question:** Which leader rationality β and plan-switch probability ρ values does the kitchen study sweep (issue #10)?

**Answer:** Four values of each, chosen by the researcher on 2026-12-03. The agent's proposed values, not yet confirmed: β ∈ {1, 1.5, 2, 5}, ρ ∈ {0, 0.02, 0.05, 0.1}.

**Evidence:** the researcher's words in the session of 2026-12-03 (below); [sweep-range](../experiments/2026-12-03-sweep-range/README.md).

**Status:** decided (count); values proposed

**Next:** the researcher confirms the values; then the sweep is planned as an experiment.

## Situation

The earlier grid, β ∈ {2, 5, 10} × ρ ∈ {0, 0.02, 0.1}, gave fractions near 1 on the old environment. A scratch estimate on the kitchen with cooking time 3 ([sweep-range](../experiments/2026-12-03-sweep-range/README.md)) found the value of plan information near zero at β ≤ 0.5 and at ρ = 0.3, β = 10 within 0.15 of β = 5, and the fraction recovered by QMDP varying most at β = 1.5 and 2.

## Options considered

The agent first proposed β ∈ {1, 1.5, 2, 3, 5} × ρ ∈ {0, 0.01, 0.02, 0.05, 0.1}.

## Choice

The researcher agreed to widen the sweep ("I agree with expanding the parameter to sweep, and I want you to estimate an optimal pair of sets"), then: "Let's restrict to 4 values of beta and rho each."

Agent's choice of values within that limit: β = 3 is dropped because its fraction (0.93–1.00) matches β = 5; β = 1 is kept as the setting where plan information has little value (gap 0.38 at ρ = 0, near 0 from ρ = 0.05). ρ = 0.01 is dropped because it was not measured; ρ = 0.3 is excluded because the gap is at most 0.05 there.

## Revisit if

The sweep's standard errors show that the fraction cannot be resolved at β = 1 or 1.5.

## Addendum 2026-12-03

The researcher confirmed the proposed values ("Sounds good", in reply to the message listing them).

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `e4d1611`, draft.

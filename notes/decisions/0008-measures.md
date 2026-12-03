# Measures, reported followers and the simulator page

**Question:** Which measures and followers does the kitchen study report, what does the simulator page show, and is the consistency bonus a training aid (issue #10)?

**Answer:** The fraction recovered by inference is primary and the value of plan information is the only secondary measure. The main results show the plan-aware, QMDP and plan-blind followers; the simulator page shows the same three. The consistency bonus question is deferred. The researcher chose these on 2026-12-03.

**Evidence:** the researcher's answers in the session of 2026-12-03 (below); issue #10; [sweep-range](../experiments/2026-12-03-sweep-range/README.md).

**Status:** decided

**Next:** issues #11 (measurement) and #12 (simulator page).

## Situation

[Decision 0006](0006-qmdp-followers.md) fixed the three main followers. The scratch estimate in [sweep-range](../experiments/2026-12-03-sweep-range/README.md) found settings where plan-aware − plan-blind is near zero and the fraction takes values from −8 to 4. The spec listed three candidate secondary measures; the learned followers' training aid was still open.

## Options considered

The agent asked four questions, each with its recommendation first:

1. Secondary measures (any of): value of plan information (recommended), belief accuracy over time, plan-conditioned behaviour.
2. The most-likely-plan rule in the main results: as a robustness check (recommended), or left out.
3. The simulator page's followers: the main three (recommended), or those plus the most-likely-plan rule.
4. The consistency bonus as a training aid: defer (recommended), use it, or not.

## Choice

The researcher chose, in the selection dialog: value of plan information only; leave the most-likely-plan rule out; the main three on the simulator page; defer the bonus question. The question took the fraction as the primary measure, and the researcher did not object, so decision 0002's proposed measure is treated as accepted.

Belief accuracy over time, plan-conditioned behaviour, the most-likely-plan rule and the learned followers move to the spec's Future work.

## Revisit if

QMDP's results look like an artifact of the decision rule, which the most-likely-plan rule would test.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `36a066f`, draft.

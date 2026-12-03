# Learning fixes for the kitchen's full-cook plan

**Question:** Does the consistency bonus, longer exploration, or optimistic initial Q-values bring the learned oracle follower within 95 % of value iteration at β = 5, ρ = 0 on the kitchen, and does each close the gap under the full-cook plan?

**Answer:** Partly. The consistency bonus closes the full-cook gap (11.0 burgers per episode against value iteration's 11.86, on 7 of 8 runs), but no arm reaches 0.95 of value iteration on both seeds: the best run is 0.937 (b = 0.1, seed 0, 100k). Longer exploration does not change the full-cook score, and optimistic initial values make every plan worse. A second, unexplained loss remains under prep cook and server, and grows from 100k to 300k episodes in every arm.

**Evidence:** two training seeds per arm and budget, 300 evaluation episodes per plan; [fixes.txt](fixes.txt).

**Status:** finished

**Next:** find why prep-cook and server scores fall with longer training; then decide the training setup for the reruns.

## Plan (written before running)

- Background: in [kitchen-budget](../2026-12-03-kitchen-budget/README.md) the learned oracle reached 0.70–0.76 of value iteration, and its losses were almost all under full cook (5.29 burgers per episode). Candidate cause: the follower's best response under full cook is its own fridge → grill → serve chain, about 15 steps before any reward, which ε-greedy exploration rarely completes.
- Arms (training only; every arm is scored on the default reward, by burgers served): baseline; consistency bonus b = 0.1 and b = 0.25; ε held at 1 for the first half of training, then linear to 0.05 ("explore half"); all Q-values initialised to 20, above the largest discounted return of about 12 ("optimistic 20"). Seeds 0 and 1, 100k and 300k episodes.
- What I expect: if the cause is right, each fix raises the full-cook score and leaves prep cook and server about unchanged; the bonus should help most because it rewards every step of the chain.
- Success: an arm reaches ≥ 0.95 of value iteration's mean over the three plans on both seeds at some budget. The cause is supported if the arms that help do so mainly through the full-cook score.
- Comparison point: value iteration on the same 300 seeded episodes per plan (seeds 1000–1299).

## Setup

- Code: branch `kitchen`, the commit that adds this note (adds `explore_fraction` and `initial_q` to `intent_rl.learning.train`).
- Command: `uv run python notes/experiments/2026-12-03-kitchen-learning-fixes/fixes.py > notes/experiments/2026-12-03-kitchen-learning-fixes/fixes.txt`

## Results

Run 2026-12-03 10:38–10:57 EST from commit `1152885` ([fixes.txt](fixes.txt)). Correction to the plan: the largest value-iteration Q-value at β = 5, ρ = 0 is 14.17 (checked after the plan was committed, printed in the session, not saved), not about 12; the optimistic value 20 is still above it.

Value iteration served 11.860 (full cook), 11.853 (prep cook) and 10.897 (server), mean 11.537. Fractions of that mean:

| Arm | Seed 0, 100k | Seed 0, 300k | Seed 1, 100k | Seed 1, 300k |
|---|---|---|---|---|
| baseline | 0.758 | 0.723 | 0.747 | 0.705 |
| bonus 0.1 | 0.937 | 0.887 | 0.681 | 0.859 |
| bonus 0.25 | 0.911 | 0.855 | 0.862 | 0.883 |
| explore half | 0.761 | 0.644 | 0.760 | 0.646 |
| optimistic 20 | 0.219 | 0.524 | 0.251 | 0.193 |

Full-cook score: 5.357 in all 4 baseline and all 4 explore-half runs; 10.927–11.000 in 7 of 8 bonus runs (bonus 0.1, seed 1, 100k: 5.357). Prep-cook score: 10.927–10.987 in 5 of the 8 runs at 100k outside the optimistic arm, against 9.590–9.793 at 300k for baseline and bonus and 8.000 for explore half.

## Verdict

Fails the success criterion. Supports the candidate cause for the full-cook gap: the bonus, which rewards each step of the follower's fridge → grill → serve chain, raises the full-cook score from 5.357 to about 11.0, while prep cook and server barely change. Holding ε at 1 for half the run does not help, so the chain is not found by more random exploration at this budget. Optimistic initial values fail outright (unexplained; candidate: with the per-visit learning rate, optimism in rarely visited states lasts longer than the run).

The identical 5.357 under full cook across 8 runs suggests the follower takes no part, so the leader's own deterministic-looking routine sets the score; not checked. The fall in prep-cook and server scores from 100k to 300k, in every non-optimistic arm, is a second problem: unexplained. Candidates: the linear ε schedule over a longer run spends more episodes near ε = 0.05, where the follower can settle into a loop with the leader; the learning-rate floor of 0.01 lets late updates overwrite values learned earlier.

## Failed attempts

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `kitchen`, draft.

## Addendum 2026-12-03: instant cooking

These runs used instant cooking. The standard kitchen now cooks a patty for 3 steps ([decision 0005](../../decisions/0005-cooking-time.md)), so these numbers describe the instant-cooking kitchen only.

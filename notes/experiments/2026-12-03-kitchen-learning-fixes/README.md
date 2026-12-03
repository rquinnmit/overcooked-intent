# Learning fixes for the kitchen's full-cook plan

**Question:** Does the consistency bonus, longer exploration, or optimistic initial Q-values bring the learned oracle follower within 95 % of value iteration at β = 5, ρ = 0 on the kitchen, and does each close the gap under the full-cook plan?

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run `fixes.py`.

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

## Verdict

## Failed attempts

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `kitchen`, draft.

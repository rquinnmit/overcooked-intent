# Hidden saboteur: how do the followers cope with a leader outside the plan library?

**Question:** At β = 5, ρ = 0, when the leader is a saboteur that the follower has no model of, standing on the cell right of the fridge's access cell (also the cell above the grill) and blocking the short route to the serve station, how many burgers do the QMDP and plan-blind followers serve, what does the belief do, and where do the followers wait? Two conditions: sabotage for the whole episode, and a leader that cooperates under a normal plan and switches into sabotage at a random step.

**Answer:** Open.

**Evidence:** none yet

**Status:** planned

**Next:** run `experiments/sabotage.py` and trace episodes of each follower and condition.

## Plan (written before running)

The design is the researcher's ([decision 0010](../../decisions/0010-sabotage-side-experiment.md) and its addendum; issue #13).

- **Saboteur** (`Saboteur` in `src/intent_rl/leader.py`): walks a shortest path to the blocking cell (1, 2), breaking ties by the action order up, down, left, right, then stays there; it never interacts and keeps whatever it holds. From the leader's start (5, 1) the path is up the left corridor, 5 steps.
- **Conditions:** *whole episode*, sabotage from step 0; *switch-in*, a Boltzmann leader at β = 5, ρ = 0 with a uniformly drawn plan, which switches into sabotage at a step drawn uniformly from 1 to 149 (agent's choice: every step at which at least one cooperative and one sabotage action happen).
- **Followers:** QMDP and plan-blind on the plan-aware value-iteration Q-table at β = 5, ρ = 0 (γ = 0.99), with the exact filter over the three plans at the same β and ρ. Neither knows sabotage exists. No reference follower; the record of what the long route down the left corridor allows is 5.00 burgers per 150-step episode, measured against a Boltzmann saboteur at β = 5 ([rerun-150-steps](../2026-12-03-rerun-150-steps/sabotage.txt)).
- **Measures**, per condition and follower, over 1000 episodes (seeds 3 000 000 to 3 000 999): burgers per episode with its standard error; burgers served from the switch step on; the share of episodes with 0 burgers, in all and from the switch step; the mean belief on each plan over the steps from the switch; in the switch-in condition, the mean belief on the plan before the switch; the follower's cell and item at the end of the episode. Failure modes are described from traced episodes (`--trace`).
- **Long-route share:** burgers served from the switch step, divided by the long route's 5.00 scaled to the steps left, 5.00 × (150 − switch step) / 150, both averaged over episodes. The scaling assumes the long route's rate holds from any start state, which is untested.

What counts as coping or failing, for each follower and condition:

- **Copes:** long-route share ≥ 0.5.
- **Fails:** long-route share ≤ 0.1 and at least half of the episodes serve 0 burgers from the switch step.
- Anything between is partial coping.

What I expect, and why:

1. Whole episode: both followers fail, with 0 burgers in at least 95 % of episodes, because the quick check's Boltzmann saboteur at the same setting left them at 0 in all 300 episodes; the deterministic saboteur reaches the blocking cell sooner and never leaves it.
2. Whole episode: the belief stays split, with no plan's mean belief above 0.6, because each saboteur step (passing the grill without interacting, passing the fridge without interacting, standing still) is unlikely under every plan.
3. Switch-in: both followers fail from the switch step. Before the switch they serve at about the cooperative rate (QMDP 17.03 burgers per 150 steps at this setting, [rerun-150-steps](../2026-12-03-rerun-150-steps/value_of_inference.txt)).
4. Switch-in: the QMDP follower's belief stays on the plan before the switch, with a mean above 0.8 from the switch step on, because with ρ = 0 the filter cannot believe the plan changed, and interact outcomes before the switch may already have ruled out the other plans.

Comparison point: the long route's 5.00 burgers per episode; there is no baseline follower.

## Setup

- Code: branch `sabotage` from `c9f62e7`, `experiments/sabotage.py`, 150-step episodes, cooking time 3.
- Command: `uv run python experiments/sabotage.py`; traces with `uv run python experiments/sabotage.py --trace SEED --condition switch-in --follower QMDP`.

## Results

## Verdict

Provenance: Claude Opus 5.5 (agent), 2026-12-03, branch `sabotage` from `c9f62e7`, draft.

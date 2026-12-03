# Hidden saboteur: how do the followers cope with a leader outside the plan library?

**Question:** At β = 5, ρ = 0, when the leader is a saboteur that the follower has no model of, standing on the cell right of the fridge's access cell (also the cell above the grill) and blocking the short route to the serve station, how many burgers do the QMDP and plan-blind followers serve, what does the belief do, and where do the followers wait? Two conditions: sabotage for the whole episode, and a leader that cooperates under a normal plan and switches into sabotage at a random step.

**Answer:** Neither follower copes. With sabotage for the whole episode, both serve 0 burgers in all 1000 episodes and wait at the foot of the left corridor. After a switch into sabotage, both serve 0.43–0.51 burgers, which is 0.17–0.21 of what the long route allows and so "partial" by the Plan's thresholds, but every one of those burgers is served within 11 steps of the switch: they finish work in progress, and no burger started after the switch is served. The belief gives no sign of the mismatch: it stays split across the three plans in the whole-episode condition and stays on the plan before the switch (mean 0.97) in the switch-in condition.

**Evidence:** [output.txt](output.txt) and `results/sabotage.csv` from `experiments/sabotage.py`, 1000 episodes per condition and follower; post-hoc checks [post_switch.txt](post_switch.txt) and [corridor_wait.txt](corridor_wait.txt); traced episodes in [traces.txt](traces.txt).

**Status:** finished

**Next:** none planned. A follower that flags a mismatch when the leader's actions are unlikely under every plan is the candidate extension from [sabotage-check](../2026-12-03-sabotage-check/README.md), untested.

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

From [output.txt](output.txt) (figure: `figures/sabotage.png`). Burgers are per 150-step episode with their standard error; "after" counts burgers served from the switch step on; beliefs are averaged over the steps from the switch.

| Condition | Follower | Burgers | After the switch | Episodes with 0 | With 0 after the switch | Long-route share | Mean belief (full cook, prep cook, server) | Belief on the plan before the switch |
|---|---|---|---|---|---|---|---|---|
| whole episode | QMDP | 0.000 ± 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.354, 0.354, 0.291 | |
| whole episode | plan-blind | 0.000 ± 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.354, 0.354, 0.291 | |
| switch-in | QMDP | 8.376 ± 0.169 | 0.513 ± 0.024 | 0.060 | 0.651 | 0.207 | 0.354, 0.341, 0.305 | 0.971 |
| switch-in | plan-blind | 5.837 ± 0.188 | 0.431 ± 0.019 | 0.354 | 0.634 | 0.174 | 0.352, 0.336, 0.312 | 0.977 |

The plan-blind follower ignores the belief; its belief columns are the environment's filter, which runs for every follower.

**When the burgers after the switch are served** (post-hoc, [post_switch.py](post_switch.py), [post_switch.txt](post_switch.txt), the same 1000 switch-in episodes): QMDP's 513 burgers after the switch are all served within 11 steps of it (82.7 % within 10), and plan-blind's 431 within 10 steps (89.1 % within 10). Before the switch, QMDP serves 15.61 burgers per 150 steps and plan-blind 10.73, against 17.03 and 10.92 with a cooperating leader for the whole episode ([rerun-150-steps](../2026-12-03-rerun-150-steps/value_of_inference.txt)).

**Where the followers wait.** End states are from `results/sabotage.csv`; traces are in [traces.txt](traces.txt), from `uv run python experiments/sabotage.py --trace SEED --condition C --follower F`. The CSV does not store the leader's cell, so each mechanism below is seen in its traced episode, and the episode counts are of episodes with the same end state of the follower, its item, the saboteur's item and the grill.

1. *Whole episode, both followers:* in all 1000 episodes the follower ends at (5, 1), the foot of the left corridor, empty-handed with the grill empty. In the QMDP trace of seed 3 000 000 it walks toward the fridge, turns back at step 4 when the saboteur reaches (1, 2), reaches (5, 1) at step 8 and stays there to step 149. With the saboteur on (1, 2), the full-cook and prep-cook models give the leader a probability of 0.974 per step of stepping left to the fridge's access cell, and the server model gives 0.98 for interacting with the grill ([corridor_wait.txt](corridor_wait.txt)). In the corridor, at (4, 1), full cook and prep cook rank moving down first, by margins of 0.074 and 0.108 over the next action, and server ranks moving up first, by 0.111. With belief 0.40, 0.40 and 0.21 on full cook, prep cook and server, the follower stays out of the corridor that the two fridge plans say the leader is about to use. The belief on server rises only from 0.21 to 0.40 by step 149, because standing still has about the same probability, 0.007, under every plan.
2. *Switch-in, waiting for the leader's next interact:* after a prep-cook leader, QMDP ends empty-handed at (1, 3), beside the blocking cell, in 300 episodes, in 210 of them with the saboteur holding a raw patty (trace: seed 3 000 007, belief 1.00 on prep cook); it waits for the leader to load the grill. Plan-blind ends at (4, 3) in 216 episodes with the saboteur holding a raw patty (210 after prep cook), and at (2, 3), beside a grill holding a cooked patty that it does not take, in 221 episodes after full cook or prep cook (trace: seed 3 000 005); under two of the three plans the leader takes that patty.
3. *Switch-in, deadlocks on the blocking cell:* the follower and the saboteur try to enter the same cell, or to swap cells, every step, and the collision rule keeps both in place, so the saboteur never reaches (1, 2). QMDP at (1, 1) moves right into (1, 2) while the saboteur at (1, 3) moves left into it (70 episodes after full cook or server, grill holding a cooked patty; trace: seed 3 000 027). Plan-blind on (1, 2) moves left while the saboteur on (1, 1) moves right (302 episodes, all after a server leader; trace: seed 3 000 001). In 91 more QMDP episodes, after full cook or server, the follower stands on (1, 2) holding a raw patty beside a grill holding a cooked patty, waiting for the leader to take it (trace: seed 3 000 012).

## Verdict

Against the Plan's predictions:

1. Held: both followers serve 0 burgers in every whole-episode run.
2. Held: no plan's mean belief exceeds 0.354 in the whole-episode condition.
3. Failed as stated. By the Plan's thresholds both followers cope partially in the switch-in condition (long-route share 0.207 and 0.174, between 0.1 and 0.5). The post-hoc timing shows that all of these burgers were already in progress at the switch, which the thresholds did not anticipate; no burger started after the switch was served. Before the switch QMDP serves 15.61 burgers per 150 steps, 8 % below its whole-episode cooperative rate of 17.03; this is unexplained, and one candidate cause is the identification cost at the start of each episode, which weighs more in short windows.
4. Held: the mean belief on the plan before the switch is 0.971 for QMDP's episodes.

This shows that both followers built on the three-plan model stop serving once a saboteur outside the library blocks the short route, at β = 5, ρ = 0, and that the filter does not reveal the mismatch: each saboteur action is about equally unlikely under every plan, and in the switch-in condition the interact outcomes before the switch leave weight on one plan only. It does not show what a follower that knows about the saboteur would serve against this deterministic saboteur; the 5.00 burgers per episode comparison was measured against a Boltzmann saboteur. It covers one setting, one blocking cell and one saboteur.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, Plan committed as `031ff8a` on branch `sabotage`; results from the same code, figure restyled afterwards; draft.

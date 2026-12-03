# A hidden sabotage leader: do the followers still score?

**Question:** When the leader follows a plan outside the belief's library, a saboteur standing on the cell right of the fridge's access cell (also the cell above the grill), which blocks the short route to the serve station but leaves the long route down the left corridor, how many burgers do the QMDP and plan-blind followers serve?

**Answer:** Very few. At β = 5, ρ = 0 both serve 0 burgers in all 300 episodes, while a value-iteration follower that knows about the saboteur serves 3.00. At β = 2 with the filter's ρ = 0.05, QMDP serves 1.29 and plan-blind 0.66 against the ceiling's 3.07. In the traced episode at β = 5, the QMDP follower walks to the bottom-left corner once the saboteur arrives and stays there: under every plan in its model the leader is one step from the fridge and about to fetch a patty, so it waits for a teammate that never acts. The belief does not flag the mismatch; it stays split (0.39 full cook, 0.39 prep cook, 0.22 server), because standing still is equally unlikely under full cook and prep cook.

**Evidence:** [output.txt](output.txt) from [sabotage.py](sabotage.py), 300 episodes per follower and setting; the trace is from a scratch run of the same code (episode seed 3 000 000, not saved).

**Status:** finished (quick check)

**Next:** it becomes a side experiment ([decision 0010](../../decisions/0010-sabotage-side-experiment.md)), whose open design choices are listed there.

## Plan

Departure from the template: a quick check the researcher asked for during a discussion; the agent predicted beforehand, in chat, that the filter would become confident the leader is a server and that QMDP would wait for a handoff. The first half of that prediction was wrong.

## Setup

- Code: main at `0cdced0`, 100-step episodes, cooking time 3. The saboteur is a Boltzmann leader with the leader's β, heading for cell (1, 2); it never interacts and never switches. The belief filter, QMDP and plan-blind use the normal three-plan model with the setting's β and ρ. The ceiling is value iteration against the saboteur (γ = 0.99).
- Settings: β = 5, ρ = 0 and β = 2, ρ = 0.05 (ρ is the filter's; the saboteur does not switch). Episode seeds 3 000 000 to 3 000 299.

## Results

See [output.txt](output.txt). The long route lets even the ceiling follower serve only about 3 burgers per 100 steps; with a cooperating leader the followers serve 6.4–10.6 in the sweep.

## Verdict

An unmodelled leader breaks both followers that rely on the three-plan model, and the belief gives no sign of it, because a filter over a closed library only compares the plans with each other. Candidate extension, untested: flag a mismatch when the observed actions are unlikely under every plan, and fall back to a solo policy.

Provenance: Claude Opus 5.5 (agent), 2026-12-03, commit `0cdced0`, draft.

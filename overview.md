# RL final project proposal

Oct 22, 2026 · John Spivey

## Challenge

Autonomous agents often work harder than the human needs because they don't know the human's "good enough" bar. Overshooting is the safe hedge: undershooting fails the task, overshooting only wastes effort.

One clarifying question could remove that uncertainty, but asking has a cost. The agent must decide when to work, when to ask, and when to stop.

**Research question:** when is asking worth it, and can model-free RL learn the optimal ask/stop policy without knowing how the human behaves?

This is RL rather than supervised learning: the decision is sequential, there are no labeled correct actions, and the payoff of asking arrives many steps later (credit assignment).

## Problem formulation

Each episode is one task for one simulated human. The human's quality bar θ is hidden, so this is a POMDP.

| Element | Definition |
| --- | --- |
| Hidden state | θ ∈ {0.5, 0.6, 0.7, 0.8, 0.9}, sampled each episode |
| Observation | quality q, steps used t, answer (θ if asked, else unknown) |
| Action: work | q increases with diminishing returns plus small noise; reward −1 |
| Action: ask | reveals θ; reward −c |
| Action: stop | +R if q ≥ θ, else −R; episode ends |
| Horizon | episode ends with −R if t reaches max steps |

The observation includes the answer, so the agent sees everything it can know about θ. No recurrent policy is needed.

**Modeling assumption:** a human is reduced to a single threshold. This captures the structure (hidden preference, costly query) but not real human behavior; extensions relax it.

**Methods:**

- Value iteration on the known model: the exact optimal policy, used as ground truth.
- Tabular Q-learning: main method on the discretized version (q in ~20 bins).
- DQN (Stable-Baselines3): for the scaled-up version where tabular breaks down.

## Experiments

**Baselines:** random policy, never ask, always ask first, stop at a fixed quality, oracle that knows θ (upper bound).

**Metrics:** true return, wasted effort (steps past what θ required), ask rate, step at which the agent asks.

1. **Sanity check.** Build the environment, run random and baseline policies, confirm rewards behave as expected.
2. **Ground truth.** Solve with value iteration, with and without the ask action. Record optimal return and policy.
3. **Measure overwork (no ask).** Train tabular Q-learning without the ask action. Compare its stopping quality against each θ to quantify overshoot.
4. **Add asking.** Retrain with the ask action. Compare return and wasted effort against step 3 and the baselines.
5. **Ask-cost sweep.** Vary c from 0.5 to 10. Plot ask rate and return against c, find the crossover where asking stops paying off, and check that Q-learning matches value iteration's crossover.
6. **Prior width.** Vary how spread out θ is. Hypothesis: wider uncertainty makes asking worth more.
7. **Noisy answers.** The human's answer is θ plus noise. Test whether the agent asks less, or hedges by working past the stated bar.
8. **Scale up with DQN.** Continuous q and θ. Show where tabular becomes impractical and whether DQN recovers the same ask/stop behavior.

Steps 1–5 are the core project; 6–8 are extensions if time allows.

**Limitations to discuss:** humans as a single threshold, hard cutoff instead of graded satisfaction, a simulated rather than real agent task.

# Environment specification

A two-agent gridworld, modelled on Overcooked, for studying how a learning
agent acts on uncertain intentions. A scripted **leader** carries out a hidden
**plan**; a learning **follower** must infer the plan from the leader's moves
and act to maximize the team's reward.

## Terms

- **Plan**: what the leader intends to do, usually an order in which to
  complete stations, drawn from a fixed **plan library**. The leader's plan is its **intention**:
  following Bratman (1987), the plan it has committed to; inferring it is plan
  recognition over a library, equivalently type-based reasoning (Albrecht &
  Stone, 2018, §4.2 and §4.4). Code and results use only the word "plan".
- **Station**: a wall cell that an agent completes by interacting with it.
- **Round**: the period until all stations are complete; then they reset.
- **Episode**: a fixed horizon of H steps, containing as many rounds as the
  team finishes.
- **Belief**: the follower's posterior probability over the plan library,
  given the leader's actions so far.
- **Confidence**: the belief's largest probability, that is, the posterior
  probability of the most likely plan.

## Grid

A 5×5 floor surrounded by walls. Three stations, A, B and C, are wall cells
on the border, placed so that no floor cell is adjacent to two stations. Both
agents start every episode in the same fixed cells, whatever the plan.

Layout (L = leader start, F = follower start):

```
# # A # # C #
# . . F . . #
# . . . . . B
# . . . . . #
# . . . . . #
# . L . . . #
# # # # # # #
```

The rectangle two cells wide and four tall whose bottom-left cell is the
leader's start must be floor, because the circling plan loops on it.

The final cells must satisfy two conditions, checked with value iteration
before any training:

1. All three plans move the leader in the same direction for its first few
   steps, so the follower must observe before it can tell them apart.
2. The oracle's best response differs between plans, so knowing the plan
   changes what the follower should do.

`experiments/layout_check.py` checks both. All three plans move the leader up
for its first 3 steps. From the start, the oracle steps left toward A under
circling and right toward B and C under the other plans, for β ≥ 2. At β = 1
the leader is noisy enough that the oracle completes A first under every plan.

## Actions and dynamics

Each agent chooses one of: up, down, left, right, stay, interact. Both act
simultaneously.

- Moving into a wall or station leaves the agent in place.
- If both agents would enter the same cell, or swap cells, neither moves.
- Interact completes a station when the agent is orthogonally adjacent to it
  and the station is not yet complete this round. Otherwise it does nothing.
  The leader's interact acts only on its current target, so a specialist
  never completes C. Agents have no facing direction.
- When all three stations are complete, they reset and a new round begins.
- The episode ends by truncation after H = 100 steps.

## Leader

The leader ignores the follower. Its behaviour depends only on its plan, its
own position, and which stations it has itself visited this round.

**Plan library** (three named plans, in this order):

| Plan | What the leader does |
|---|---|
| Nearest-first | completes every station alone, always the nearest one it has not visited this round, by shortest-path distance; ties broken A, B, C |
| Circling | completes no station; loops up three cells from its start cell, right one, down three and left one |
| Specialist | completes A, then B, and leaves C to the follower |

**Target**: for nearest-first and the specialist, the next station in the plan
that the leader has not visited this round. For circling, the next cell of the
loop, or the nearest loop cell when the leader is off the loop (ties broken in
loop order, starting from the start cell). Interacting beside any station counts as a visit, whatever the plan,
so the visited set follows from the leader's observed cells and actions.
Interacting at a station the follower already completed counts as a visit
and has no other effect. Once the leader has visited every station in
its plan for the round, it stays in place until the round resets.

**Rationality β**: the leader scores each action by −d, where d is the
shortest-path distance from the resulting cell to a cell adjacent to the
target station, or to the target cell when circling. Interact scores +1 when the leader is adjacent to the target, and is
scored as stay otherwise. The leader samples an action with probability
proportional to exp(β · score). β = 0 gives a uniform random walk; large β
gives a shortest path.

**Switching ρ**: at each step, with probability ρ, the leader replaces its plan
with a different plan drawn uniformly from the rest of the library. The plan
otherwise persists for the whole episode, across rounds.

The plan is sampled uniformly at the start of each episode. β and ρ are fixed
within an experiment and swept across experiments, with β ≥ 2, because
below that the layout fails its second condition (see Grid).

## Reward

The default reward is shared by both agents: +1 each time either agent
completes a station. There is no step penalty, because under a fixed horizon
it adds the same constant to every episode.

Alternative reward setups are an experimental axis, each a constructor
argument that defaults to off:

- a collision penalty, applied on each step where the agents block each
  other, that is, where the same-cell or swap rule cancels their moves;
- a penalty when both agents target the same station, that is, when the
  follower completes the station that is the leader's current target, so the
  leader's walk to it is wasted;
- a bonus for follower actions consistent with the inferred plan, given as
  potential-based shaping Φ(s′) − Φ(s) (Ng, Harada & Russell, 1999), which
  leaves the optimal policy unchanged and cannot be earned by moving back and
  forth. Φ is −b times the follower's shortest-path distance to the nearest
  incomplete station other than the leader's target under the inferred plan,
  or 0 when there is no such station; b is the bonus. The inferred plan is the
  belief's most likely plan in that state, with ties going to the plan listed
  first in the library. Φ also changes when the inferred target or the
  completed stations change, but the shaping over an episode sums to
  Φ(s_H) − Φ(s_0), whose size is at most b times the largest distance. The
  shaping uses γ = 1, so for a learner with γ < 1 each step also carries the
  non-shaping term (1 − γ)Φ(s′), which is at most zero. The bonus
  uses the belief rather than the true plan, so the reward carries no plan
  information beyond what the leader's actions reveal.

## Interface

A single-agent `gymnasium.Env`. Its `step` advances both agents, and its
constructor takes the layout, H, β, ρ and the reward terms.

- **Observation**: follower cell, leader cell, which stations are complete,
  and the leader's last action.
- **info**: the true plan, for logging only, and the number of stations
  completed on the step, which scores an episode whatever the reward setup.

The plan reaches the follower only through observation wrappers. Each wrapper
defines one experimental condition:

| Wrapper | Plan information added to the observation |
|---|---|
| Plan-blind | none |
| Oracle | the true plan |
| Most likely | the plan with the highest belief |
| Belief level | the plan with the highest belief, and its confidence level |

The confidence level discretizes confidence into three intervals: low below
0.5, medium from 0.5 to 0.85, and high above 0.85. With three plans, this
gives 9 belief states.

The belief update is an exact Bayesian filter that uses the leader model
above as its likelihood. Before each update, it applies the switching
transition:

b'(p) = (1 − ρ) b(p) + ρ (1 − b(p)) / (n − 1), for n plans.

The belief is exact only when the filter's β and ρ equal the leader's.

## Learner and decision rules

Tabular Q-learning is the only learning algorithm. The exact oracle Q-table
Q(s, a, p) comes instead from value iteration over the follower's MDP with the
plan known, with γ = 0.99 and no horizon, so it is optimal for the discounted
objective rather than for exactly H steps. Its state adds the leader's visited
stations to the observation, because the last action alone does not reveal them.

- **Oracle, plan-blind and belief-level followers**: each is a Q-table
  trained on its wrapper's observation.
- **Most-likely-plan rule**: act greedily on the oracle Q-table, using the
  most likely plan.
- **QMDP rule**: choose the action that maximizes Σ_p b(p) Q(s, a, p), using
  the oracle Q-table. QMDP never chooses to wait in order to learn more about
  the plan. The belief-level follower is the condition that can learn to
  wait.

## Measurements

1. **Value of inference**: stations completed per episode, as a fraction of
   the oracle's score, for each follower and decision rule, across β, ρ and
   reward setups. Plan-blind versus belief-based shows what inference gains.
   Belief-based versus oracle shows what uncertainty costs.
2. **Plan-conditioned behaviour**: from the same start state, the follower's
   actions under each plan. A follower that uses the plan acts differently.
3. **Belief accuracy over time**: the belief's probability on the true plan at
   each step, averaged over episodes, for each β and ρ.

## Visualization

An interactive page plays recorded episodes one at a time, and clips from it go
into the presentation. `experiments/simulator.py` trains the learned followers
(one training seed, as in the measurements), runs one episode for every
combination of follower (the three learned followers and the most-likely-plan
and QMDP rules), plan, β ∈ {2, 5, 10}, ρ ∈ {0, 0.02, 0.1} and five episode
seeds, all under the default reward, and writes them into the self-contained
page `figures/simulator.html`. The page cannot simulate new parameters, because
a learned follower needs minutes of training for each β and ρ.

The recording reads only public environment state, so `GridworldEnv.render()`
and the environment are unchanged. Each frame shows:

- **Grid**: walls, floor and stations; a complete station takes the colour of
  the agent that completed it, until the frame after the round resets. Both
  agents, a trail of each agent's last 5 cells, each agent's last action (an
  arrow, ✱ for interact), and a ring on the leader's target from its current
  cell.
- **Belief**: one bar per plan, with the true plan outlined; under ρ > 0 the
  outline moves when the plan switches.
- **Belief timeline**: each plan's probability over all H steps, a cursor at
  the current step, and a background tinted by the true plan.

The frame carries no settings, so a clip needs its caption on the slide. A
side panel holds menus for follower, starting plan, β, ρ, episode (1 to 5,
one per episode seed) and speed (2, 5 or 10 steps per second); changing one loads that episode at step 0. Below
the frame are play and pause (Space) and a step slider (← and →). **Record
clip** (R) captures the frame from the current step until it is pressed
again or the episode ends, and downloads a 1920×1080 WebM, or an MP4 in
browsers without WebM recording; `ffmpeg -i clip.webm clip.mp4` converts a
WebM for Keynote.

## Future work

- A learned leader in place of the scripted one.
- Larger plan libraries, which need function approximation for the belief.
- Model mismatch: a belief filter that assumes the wrong β or ρ.
- A held-out plan that is absent from the library and from training.
- Plan libraries that differ in how early their plans diverge.
- Learning curves for each follower.

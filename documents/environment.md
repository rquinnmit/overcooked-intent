# Environment specification

A two-agent gridworld, modelled on Overcooked, for studying how a learning
agent acts on uncertain intentions. A scripted **leader** carries out a hidden
**plan**; a learning **follower** must infer the plan from the leader's moves
and act to maximize the team's reward.

## Terms

- **Plan**: the role the leader takes in the kitchen, drawn from a fixed
  **plan library**. The leader's plan is its **intention**:
  following Bratman (1987), the plan it has committed to; inferring it is plan
  recognition over a library, equivalently type-based reasoning (Albrecht &
  Stone, 2018, §4.2 and §4.4). Code and results use only the word "plan".
- **Station**: a wall or counter cell that an agent uses by interacting with
  it: the fridge, the grill and the serve station.
- **Burger**: a patty taken from the fridge, cooked on the grill and served at
  the serve station. Each burger served scores for the team.
- **Step**: one tick of the game, in which both agents act once.
- **Episode**: a fixed horizon of H steps. Training budgets are counted in
  episodes, never in steps.
- **Plan-aware**: a follower, or the value-iteration Q-table, that is given
  the true plan. Notes written before 2026-12-03 call it the oracle.
- **Belief**: the follower's posterior probability over the plan library,
  given the leader's actions so far and what its interacts did.
- **Confidence**: the belief's largest probability, that is, the posterior
  probability of the most likely plan.

## Grid

A 5×5 floor surrounded by walls, with three counter cells inside it. The
fridge and the serve station are wall cells on the border; the grill is a
counter cell, so both agents can reach it from different sides. No floor cell
is adjacent to two stations. Both agents start every episode in the same
fixed cells, whatever the plan.

Layout (R = fridge, G = grill, S = serve, # inside the floor = plain counter,
L = leader start, F = follower start):

```
# R # # # # #
# . . . . . #
# . G . . . #
# . # . . . S
# . # . . . #
# L . . F . #
# # # # # # #
```

The two plain counters below the grill make the leader's column a corridor,
so its shortest paths to the fridge and to the grill start the same way.

The final cells must satisfy two conditions, checked with value iteration
before any training:

1. All three plans move the leader in the same direction for its first few
   steps, so the follower must observe before it can tell them apart.
2. The plan-aware follower's best response differs between plans, so knowing the plan
   changes what the follower should do.

`experiments/layout_check.py` checks both, at the cooking time of 3 steps.
All three plans move the leader up for its first 3 steps. At β = 5 and 10 the
plan-aware follower starts at the fridge under server, and takes cooked
patties from the grill to the serve station under full cook and prep cook; at
β = 10 its first step already differs (up under server, left under the
others). At β = 2 it starts at the fridge under prep cook and server, and at
the grill under full cook.

## Actions and dynamics

Each agent chooses one of: up, down, left, right, stay, interact. Both act
simultaneously.

- Moving into a wall, counter or station leaves the agent in place.
- If both agents would enter the same cell, or swap cells, neither moves.
- Each agent holds at most one item: nothing, a raw patty or a cooked patty.
  The grill is empty, cooking one patty with k steps left, or holding one
  cooked patty.
- Interact acts on the station orthogonally adjacent to the agent; agents
  have no facing direction. With an empty hand, the fridge gives a raw patty.
  A raw patty placed on the empty grill cooks for the **cooking time**, 3
  steps (researcher's decision of 2026-12-03,
  `notes/decisions/0005-cooking-time.md`), and then stays there until an agent
  with an empty hand takes it: a patty loaded on step t can be taken from
  step t + 3. A cooked patty given to the serve station is a burger served.
  Any other interact, including one at a grill that is still cooking, does
  nothing.
- Each step, the grill counts down first, then the follower's interact
  resolves, then the leader's, which acts only on its current target.
- The episode ends by truncation after H = 150 steps (decision 0009); results
  recorded before that change use 100.

## Leader

The leader ignores the follower. Its behaviour depends only on its plan, its
own position, its item and the grill.

**Plan library** (three named plans, in this order):

| Plan | What the leader does | What it leaves to the follower |
|---|---|---|
| Full cook | fetches, grills and serves its own burgers | nothing; the follower cooks its own burgers |
| Prep cook | fetches patties and loads the grill; never takes a cooked patty | taking patties from the grill and serving them |
| Server | waits at the grill, takes cooked patties and serves them | fetching patties and loading the grill |

**Target**: the station the leader works at next. Holding a cooked patty it
targets the serve station, and holding a raw patty the grill, under every
plan, so a leader whose plan switched mid-task finishes the item. With an
empty hand, full cook targets the grill when the grill holds a patty, cooking
or cooked, and the fridge otherwise; prep cook targets the fridge; and server
targets the grill. A leader whose interact at its target does nothing, such
as a full cook beside a patty that is still cooking, or a prep cook holding a
patty beside an occupied grill, keeps waiting there.

**Rationality β**: the leader scores each action by −d, where d is the
shortest-path distance from the resulting cell to a cell adjacent to the
target station. Interact scores +1 when the leader is adjacent to the target,
and is scored as stay otherwise. The leader samples an action with probability
proportional to exp(β · score). β = 0 gives a uniform random walk; large β
gives a shortest path.

**Switching ρ**: at each step, with probability ρ, the leader replaces its plan
with a different plan drawn uniformly from the rest of the library. The plan
otherwise persists for the whole episode.

The plan is sampled uniformly at the start of each episode. β and ρ are fixed
within an experiment and swept across experiments (Measurements).

## Reward

The default reward is shared by both agents: +1 each time either agent serves
a burger. There is no step penalty, because under a fixed horizon it adds the
same constant to every episode. Every measurement uses this reward only
(researcher's decision of 2026-12-03, `notes/decisions/0003-single-reward.md`),
so the score and the reward are the same number.

Two further reward terms exist as constructor arguments, off by default, and
are not part of the measurements:

- a **collision penalty**, applied on each step where the agents block each
  other, that is, where the same-cell or swap rule cancels their moves;
- a **consistency bonus** for follower actions consistent with the inferred
  plan, given as potential-based shaping Φ(s′) − Φ(s) (Ng, Harada & Russell,
  1999). The inferred plan is the belief's most likely plan, with ties going
  to the plan listed first in the library. Each plan leaves the follower a
  **role**, itself a plan: full cook leaves full cook, prep cook leaves
  server, and server leaves prep cook. Φ is −b times the follower's
  shortest-path distance to the target that its role would have, given the
  follower's item and the grill; b is the bonus.

The bonus rewards decreases in distance to the inferred role's target. It
depends only on the follower's observations and belief. Over an undiscounted
episode it sums to Φ(s_H) − Φ(s_0), so the final state can affect the return.
For Q-learning with γ = 0.99, the policy-invariant shaping term for the
continuing discounted objective would be γΦ(s′) − Φ(s). The implemented
bonus adds an extra (1 − γ)Φ(s′) to that term and can change which policy
maximizes discounted return. A change in burgers served after training with
the bonus therefore cannot be attributed to easier credit assignment alone.

## Interface

A single-agent `gymnasium.Env`. Its `step` advances both agents, and its
constructor takes the layout, H, β, ρ, the cooking time (default 3; 0 gives
instant cooking) and the reward terms.

- **Observation**: follower cell, leader cell, the item each agent holds,
  the grill's state (empty, steps left while cooking, or cooked), and the
  leader's last action.
- **info**: the true plan, for logging only, and the number of burgers served
  on the step, which scores an episode whatever the reward setup.

For Q-learning, observation wrappers define the plan information available
to each follower. The plan-aware rule reads the plan directly from the
environment, the inference rules read the belief, and the plan-blind rule
uses the uniform prior.

| Wrapper | Plan information added to the observation |
|---|---|
| Plan-blind | none |
| Plan-aware | the true plan |
| Most likely | the plan with the highest belief |
| Belief level | the plan with the highest belief, and its confidence level |

The confidence level discretizes confidence into three intervals: low below
0.5, medium from 0.5 to 0.85, and high above 0.85. With three plans, this
gives 9 belief states.

The belief update is an exact Bayesian filter that uses the leader model
above as its likelihood. Before each update, it applies the switching
transition:

b'(p) = (1 − ρ) b(p) + ρ (1 − b(p)) / (n − 1), for n plans.

After each step it also conditions on the outcome of the leader's interact:
the action can be sampled anywhere, but it can change the kitchen only at
the chosen target. The filter retains each plan that predicts the observed
item and grill state, including when the interact has no effect.

The belief is exact only under the assumed three-plan leader model, with the correct prior, β and ρ.

## Learner and decision rules

Tabular Q-learning is the only learning algorithm. The exact plan-aware Q-table
Q(s, a, p) comes instead from value iteration over the follower's MDP with the
plan known, with γ = 0.99 and no horizon, so it is optimal for the discounted
objective rather than for exactly H steps. Its state is the observation
without the leader's last action, which the leader's next action does not
depend on.

- **Learned plan-aware, plan-blind and belief-level followers** (secondary):
  each is a Q-table trained on its wrapper's observation.
- **Most-likely-plan rule**: act greedily on the plan-aware Q-table, using the
  most likely plan.
- **QMDP rule**: choose the action that maximizes Σ_p b(p) Q(s, a, p), using
  the plan-aware Q-table. QMDP never chooses to wait in order to learn more about
  the plan. The belief-level follower is the condition that can learn to
  wait.
- **Plan-blind rule**: the QMDP rule with the belief fixed at 1/3 per plan.
  The main results' plan-blind follower is this rule, not the learned one.

## Measurements

The study assumes the Bayesian belief and asks which environment factors make
it pay off (researcher's decision of 2026-12-03,
`notes/decisions/0002-environment-factors-framing.md`). The main followers all
act on the plan-aware value-iteration Q-table, so no training noise enters
(`notes/decisions/0006-qmdp-followers.md`):

- **Plan-aware**: greedy under the leader's true plan.
- **Bayesian**: the QMDP rule on the exact filter's belief.
- **Plan-blind**: the plan-blind rule (Learner and decision rules).

The sweep is β ∈ {1, 1.5, 2, 5} × ρ ∈ {0, 0.02, 0.05, 0.1}
(`notes/decisions/0007-sweep-grid.md`). Within each setting, the study reports
two measures (`notes/decisions/0008-measures.md`):

1. **Fraction recovered by inference** (primary):
   (Bayesian − plan-blind) / (plan-aware − plan-blind).
2. **Value of plan information**: plan-aware − plan-blind in burgers served
   per episode. The fraction is reported only where this gap is clearly above
   zero.

The learned followers and the most-likely-plan rule stay in the code and are
not main results.

## Visualization

An interactive page plays recorded episodes one at a time, and clips from it go
into the presentation. `experiments/simulator.py` runs one episode for every
combination of the three main followers (plan-aware, QMDP and plan-blind, see
Measurements), plan, β and ρ of the sweep, and five episode seeds, and writes
them to `figures/simulator_data.js`, which the page `figures/simulator.html`
loads; the two files must stay side by side. It also records the hidden-saboteur
episodes of `experiments/sabotage.py` (Future work) for QMDP and plan-blind at
β = 5, ρ = 0. No follower is trained, so the
export takes under a minute. The page cannot simulate new parameters, because each β
and ρ needs its own value-iteration Q-table.

The recording reads only public environment state, so `GridworldEnv.render()`
and the environment are unchanged. The page uses a dark palette (greys from
Google DeepMind's site) and Google Sans Flex. Each 1280×720 frame shows:

- **Kitchen**: walls, counters and the three stations as pixel-art icons with
  their names; the grill shows a raw patty with one white mark per cooking
  step left, then the cooked patty. Both chefs are
  pixel art: the leader is older, taller and moustached with a green hat; the
  follower is younger and shorter with a blue hat. Each chef carries its item,
  and a dashed outline in its colour marks its initial cell. A trail of each
  agent's last 5 cells, its last action (an arrow for a move, a ring for an
  interact that changed its item), a solid outline on the leader's target
  station (none while the leader sabotages, when its eyes turn red instead), a yellow outline with +1 on the serve station when a burger is
  served, and the burgers served so far in a pixel font on the bottom wall.
- **Counters**: the episode and the step. The frame does not show the
  follower, β or ρ, so a clip needs its caption on the slide.
- **Belief**: one bar per plan; the true plan's bar is in the leader's colour,
  and under ρ > 0 the highlight moves when the plan switches. The filter runs
  in every episode, so for the plan-aware and plan-blind followers, which do
  not act on it, the bars are dimmed and a line says the follower does not use
  the belief. While the leader sabotages, a red line says its plan is outside
  the follower's model.
- **Legend** for the chefs, initial cells, target outline, items, cooking
  marks, actions and the sabotaging leader.

The canvas is centred on the page. Below it are play and pause (Space), a
round **Record clip** button (R) and a step slider (← and →), then menus for the follower's
policy, the leader's plan at step 0 (the three plans, sabotage for the whole
episode, or a switch into sabotage at a random step; the sabotage entries fix
β and ρ and offer only QMDP and plan-blind), β, ρ, episode (1 to 5, one per episode
seed) and speed (2, 5 or 10 steps per second). Selecting an episode or changing
its parameters resets playback to step 0. Changing speed preserves the current
step. Record clip captures the frame from the current step until
it is pressed again or the episode ends, and downloads a 1920×1080 WebM, or an
MP4 in browsers without WebM recording; `ffmpeg -i clip.webm clip.mp4`
converts a WebM for Keynote.

## Future work

- A learned leader in place of the scripted one.
- Larger plan libraries, which need function approximation for the belief.
- Model mismatch: a belief filter that assumes the wrong β or ρ.
- The collision penalty and the consistency bonus (Reward) as experimental
  axes. The current value-iteration planner uses only burgers served in its
  Bellman backup.
- A held-out plan that is absent from the library and from training. One
  such plan is a side experiment (`notes/decisions/0010-sabotage-side-experiment.md`):
  a saboteur that walks to the cell right of the fridge's access cell, stands
  there and never interacts, which blocks the short route to the serve station;
  the leader sabotages for the whole episode or switches into it at a random
  step (`experiments/sabotage.py`, `Saboteur` in `src/intent_rl/leader.py`).
  The follower's belief and Q-values cover only the three plans, so it acts on
  its priors about them.
- Plan libraries that differ in how early their plans diverge.
- Learning curves for each follower.
- Learned (Q-learning) followers as a secondary question: can a learner reach
  the Bayesian follower's score, and does the consistency bonus help it train?
- The most-likely-plan rule as an alternative to QMDP.
- Belief accuracy over time and plan-conditioned behaviour as measures.

# Visuals: plan and decisions

This document records which figures the kitchen study plans to show, why each one is there, and who decided what. The study and its terms are defined in `environment.md`. Decisions are the researcher's; ideas the agent proposed that the researcher has not confirmed are marked as proposals.

The example figures in `figures/drafts/` come from `figures/drafts/make_drafts.py`, regenerated on 2026-12-03 with 150-step episodes (decision 0009, `notes/decisions/0009-episode-length-150.md`). They show each figure's intended form; a figure becomes final when a script in `experiments/` produces it.

## What the figures must do

The figures are chosen so that a reader can:

1. Understand the setup: the kitchen, the leader's three plans, and what β and ρ do to the leader.
2. Trust the main result: the fraction of the value of plan information that the QMDP follower recovers, across β and ρ.
3. See why the result comes out as it does.

## Planned figures

| # | Figure | Purpose | Status | Example |
|---|---|---|---|---|
| 1 | Kitchen and plans | setup | proposed as essential | `figures/drafts/1_kitchen_and_plans.png` |
| 2 | Leader paths at β = 1 and 5 | setup | proposed, optional | `figures/drafts/2_beta_paths.png` |
| 3 | Plan over time for each ρ | setup | proposed, optional | `figures/drafts/3_rho_strips.png` |
| 4 | One episode's belief over time | trust | see below: may be replaced by a simulator clip | `figures/drafts/4_belief_one_episode.png` |
| 5 | Raw scores of the three followers | trust | proposed as essential | `figures/drafts/5_raw_scores.png` |
| 6 | Fraction recovered and value of plan information against ρ | trust | exists | `figures/value_of_inference.png` |
| 7 | Belief recovery after a plan switch | why | proposed as essential | `figures/drafts/6_belief_recovery.png` |
| 8 | Score against value-iteration iterations | why (the planner) | chosen by the researcher; built | `figures/value_iteration.png` |
| 9 | Burgers served over an episode | why | proposed, optional | `figures/drafts/8_cumulative_burgers.png` |
| 10 | Value of knowing the plan, by kitchen cell | why | proposed, optional | `figures/drafts/9_information_map.png` |

### 1. Kitchen and plans

Three panels, one per plan, each showing the leader's route and the plan-aware follower's route over the first 30 steps (β = 30, so the leader is near-deterministic), with a one-line statement of the work the plan leaves to the follower. Every other figure assumes the reader knows what full cook, prep cook and server mean.

### 2 and 3. What β and ρ mean

Figure 2 draws three 30-step leader paths under full cook at β = 1 and at β = 5. Figure 3 colours the leader's plan at every step of four episodes for each ρ in the sweep; at ρ = 0.1 the plan changes many times per episode. Both make the parameters concrete; neither carries a result.

### 4. One episode's belief over time

The belief on each plan as stacked bands across one QMDP episode (β = 2, ρ = 0.05), with the true plan as a strip underneath. It shows the filter's lag after each switch.

The researcher asked why this is needed when the simulator page (`figures/simulator.html`) already plays an episode with the belief bars beside the kitchen. A clip from the page shows the same behaviour with the game. A static figure adds only the whole episode at once, so a reader can see every switch and the lag after it without playing. Proposal, not decided: add a belief strip over the episode to the simulator page under the bars, which would give both in one view.

### 5. Raw scores

Burgers per episode for plan-aware, QMDP and plan-blind, one panel per β with bars by ρ, from `results/value_of_inference_kitchen.csv`. The main measure is a ratio, (QMDP − plan-blind) / (plan-aware − plan-blind); this figure shows what the ratio is made of, for example that plan-blind's shortfall is large at β = 5 and small at β = 1.

### 7. Belief recovery after a plan switch

The belief on the leader's new plan, averaged over every switch followed by at least 20 steps without another switch, against leader actions since the switch, one curve per β (ρ = 0.05, QMDP episodes). It illustrates the one explanation the analysis supported (`notes/experiments/2026-12-03-explain-inference/README.md`): most of QMDP's loss comes while its belief on the true plan is below 0.5. In the example, the average belief on the new plan stays below 0.75 even 20 actions after a switch at every β, and rises most slowly at β = 1; why it does not approach 1 has not been examined.

### 8. Score against value-iteration iterations

Chosen by the researcher on 2026-12-03: one panel of burgers per episode against value-iteration iterations, with one curve per β ∈ {1, 1.5, 2, 5} at ρ = 0, beside a second panel with the Bellman residual (the largest change in Q per iteration) on a log scale. Two panels, never two y-axes on one plot.

The researcher asked whether the score curve would be linear. A check at β = 5, ρ = 0 (log of 2026-12-03) found a step instead: 0.95 burgers after 1 iteration, 5.30 after 10, 10.38 after 15, and flat from about 20 on, while the residual needs about 1000 iterations to fall below 1e-4. After k iterations the follower plans k steps ahead, and one burger takes about 10–15 steps, so the greedy policy is nearly optimal once the lookahead covers a burger cycle. The built figure (`experiments/value_iteration_curve.py`, 150-step episodes, 500 episodes per checkpoint) shows the same step for all four β: scores jump between 5 and 15 iterations and are within 0.06 burgers of their final values from 50 iterations on, while the residual needs about 1000 iterations to fall below 1e-4.

Proposals for this figure, not confirmed: plot raw burgers per episode rather than a fraction of the converged score, and plot the QMDP follower, which stayed within 0.08 burgers of plan-aware at every checkpoint in the check.

The researcher asked whether to make the same figure with β fixed and one curve per ρ. The agent recommended against it: the step's position is set by the length of a burger cycle, so a ρ version would mainly lower the plateau, which figure 6 already shows. Not decided.

### 9 and 10. Optional figures

Figure 9 plots cumulative burgers against step for the three followers at β = 2, ρ = 0.05: no burger is served before about step 13, and the curves separate slowly after that. Figure 10 shows, for each follower cell, the mean value of knowing the plan, E_b[max_a Q(s, a, p)] − max_a E_b[Q(s, a, p)], on the states and beliefs QMDP visits (β = 2, ρ = 0.05). In the example it is largest at the two floor cells beside the grill and along the top corridor. A first version evaluated one fixed state, the start, and was zero everywhere, because every plan's leader moves the same way for the first steps by design; the visited-state average replaced it.

## Decisions so far

- 2026-12-03, researcher: the value-iteration figure (8), with four β curves at ρ = 0.
- 2026-12-03, researcher: episodes last 150 steps (decision 0009); final figures use 150.
- 2026-12-03, researcher: on the simulator page, the belief bars are dimmed with a note for the plan-aware and plan-blind followers, which do not use the belief (commit `1a10f3d`).
- 2026-12-03, researcher: the essential-versus-optional breakdown above was well received; which figures are final is open.

## Open

- Which of the proposed figures are kept.
- Whether figure 4 is replaced by a simulator clip, or a belief strip is added to the page.
- The raw-score and follower choices for figure 8.

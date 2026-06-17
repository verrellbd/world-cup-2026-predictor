# World Cup 2026 Prediction — Project Plan

A training + results pipeline. **No dashboard** — the deliverable is trained
models and a set of final result tables (printed + saved as CSV).

It answers four questions:
1. Who advances from each group?
2. Who wins the tournament?
3. Golden Boot (top scorer)?
4. Golden Glove (best goalkeeper)? + an MVP **shortlist** (heuristic, not a real model).

---

## 0. What your two files actually are (read this first)

| File | Rows | Role | Key fact |
|------|------|------|----------|
| `future_match_probabilities_baseline.csv` | 72 | **Fixtures to predict** | These are the 72 group-stage matches. It **already contains** `p_home_win`, `p_draw`, `p_away_win` from Elo. No knockout rows exist. |
| `fifa_world_cup_2026_player_performance.csv` | 54,600 | **Training data** | Per-player, per-match history with real `goals`, `clean_sheet`, `match_result`. This is what you train on. |

**Consequence for the design:** you are *not* training a match-outcome model
from scratch — the group probabilities are given. Your real ML work is:
(a) fit a small function so you can price **knockout** matchups that aren't in
the file, and (b) train **player-level** models for the awards.

---

## 1. Project structure

```
worldcup2026/
├── data/
│   ├── future_match_probabilities_baseline.csv
│   └── fifa_world_cup_2026_player_performance.csv
├── src/
│   ├── prep.py            # load + clean both files, build features
│   ├── outcome_model.py   # elo_diff -> (P_home, P_draw, P_away) for knockouts
│   ├── goals_model.py     # player goals-per-90 (Golden Boot)
│   ├── gk_model.py        # clean-sheet probability (Golden Glove)
│   ├── simulate.py        # Monte Carlo tournament engine
│   └── results.py         # aggregate sims -> final tables
├── outputs/               # CSVs of final results land here
├── main.py                # runs the whole pipeline end to end
└── requirements.txt       # pandas, numpy, scikit-learn, statsmodels
```

Run order: `prep -> models -> simulate -> results`, all wired through `main.py`.

---

## 2. The models (and the algorithm for each)

Three small supervised models feed one simulation. None of them needs to be
big — they all output **probabilities/rates that get fed into a simulation**, so
*calibration* matters more than raw power.

### Model A — Match outcome (team level)
- **Group stage:** use the probabilities already in the baseline file. No training.
- **Knockout stage:** the matchups are emergent, so you need a *function* of
  `elo_diff`. Fit it on the 72 group rows you already have (input `elo_diff`,
  output the three probabilities).
- **Algorithm:** ordered logistic regression (`statsmodels`) — respects the
  away < draw < home ordering. If you must stay on the GeeksforGeeks list,
  `RandomForestClassifier` works **but** wrap it in `CalibratedClassifierCV`.
- Knockouts can't draw → redistribute the draw mass:
  `P(home advances) = p_home_win + 0.5 * p_draw`.

### Model B — Player goals (Golden Boot)
- **Target:** `goals` per match. **Trained on the player file.**
- **CRITICAL feature rule:** to predict a *future* match you may only use info
  known *before* it. Do **not** feed that match's own `shots`/`shots_on_target`/
  `expected_goals_xg` — those happen during the match. Instead, compute each
  player's **historical per-90 rates** (career `xG90`, `shots90`, finishing %,
  minutes) and predict from those. Using same-match in-game stats is leakage.
- **Algorithm:** Poisson regression (`statsmodels`) — goals are counts. If the
  variance exceeds the mean, switch to Negative Binomial. List-compatible
  alternative: `RandomForestRegressor` on the rate features.
- **Output:** an expected goals-per-90 for every player, used inside the sim.

### Model C — Goalkeeper clean sheet (Golden Glove)
- **Target:** `clean_sheet` (binary). **Train on goalkeepers only** (`position == 'Goalkeeper'`).
- **Features:** team defensive strength (Elo / aggregated defensive stats),
  opponent strength, keeper `save_percentage` history.
- **Algorithm:** logistic regression, or `RandomForestClassifier` + calibration.
- **Caveat:** the real award is a *vote*. You are predicting a **proxy**
  (most clean sheets / fewest conceded). Label it as such.

### "Model" D — MVP
- **Not a real model.** One labeled winner per past tournament is far too few to
  learn from. Use a transparent composite: `(goals + assists + rating) × team_success`
  where team_success = stage reached, from the simulation. Present a ranked
  shortlist labeled clearly as a heuristic.

---

## 3. Data prep rules (`prep.py`)

**Drop these leakage columns before training the goals model** — they either
contain the answer or are derived from it:
```
goals (target — keep as label only), total_goals_tournament,
total_assists_tournament, total_minutes_tournament, player_of_match_awards,
player_rating, tournament_rating, performance_score,
offensive_contribution, defensive_contribution, possession_impact,
pressure_resistance, creativity_score, consistency_score,
clutch_performance_score, match_result, goals_team, goals_opponent
```

**Team-name join.** The player file has 48 teams; the match file references
some teams not present in the player file (`Norway`, `Paraguay`, `New Zealand`,
`Jordan`, `Côte d'Ivoire`, `Haiti`, `Cape_Verde`, `Curaçao`) plus 6 playoff
placeholders. Build an explicit name-mapping dict and decide a fallback for
unmatched teams (see limitations).

**Placeholder qualifiers.** 6 slots (`UEFA_Playoff_A`, `Interconf_Playoff_1`, …)
have missing Elo. Either resolve them to real teams or impute a default Elo
(e.g. the lowest real Elo in the file) so the sim can run.

---

## 4. Simulation engine (`simulate.py`) — the heart of the project

This is an algorithm, not ML. One loop, run N ≈ 50,000 times.

**2026 format (important — it's not the old 32-team bracket):**
12 groups of 4 → each team plays 3 group matches → **top 2 of each group (24)
plus the 8 best third-placed teams = 32** advance to the Round of 32 → R16 →
QF → SF → Final.

```
for sim in range(N):
    # GROUP STAGE
    for each of the 72 group matches:
        outcome = sample([p_home_win, p_draw, p_away_win])   # from the file
        sampled_goals = sample_team_goals(...)               # needed for tiebreakers
        award points (3/1/0) and goal difference
    rank each group; take top 2 per group
    rank all 12 third-placed teams; take best 8
    seed the 32 into the Round-of-32 bracket

    # KNOCKOUT STAGE
    while more than one team remains:
        for each tie:
            p_adv = p_home_win + 0.5 * p_draw   # from Model A on elo_diff
            winner = sample(p_adv)
        advance winners
    record champion + the stage each team reached

    # AWARD TRACKING (inside the same loop)
    for every match a team plays this sim:
        for each player on that team:
            player_goals += sample_poisson(rate_from_Model_B)   # Golden Boot
        if goalkeeper kept clean sheet (Model C): gk_clean_sheets += 1

# AGGREGATE
P(win cup), P(advance from group), P(reach each stage)  = counts / N
Golden Boot / Golden Glove                              = most frequent leader
```

**Two things to get right:**
- **Goal difference for tiebreakers.** Group ranking depends on GD, and the
  match file has no goals. You must sample a scoreline per match (a simple
  Poisson team-goals model driven by `elo_diff`) so GD exists. Without it,
  break ties by Elo and accept some error.
- **Best-third seeding.** The real tournament uses a fixed assignment table for
  which third-placed teams go where. A defensible simplification: rank thirds by
  (points, GD, goals for) and seed by that order. Note the simplification.

---

## 5. Final outputs (`results.py`)

Save each as a CSV in `outputs/` and print to console:
1. **Group advancement** — table: team, P(advance), P(win group).
2. **Champion odds** — team, P(win cup), sorted.
3. **Stage reached** — team × stage probability matrix.
4. **Golden Boot** — top 15 players by P(top scorer) + expected goals.
5. **Golden Glove** — top goalkeepers by expected clean sheets.
6. **MVP shortlist** — ranked composite, labeled "heuristic."

Report the **Monte Carlo standard error** on champion odds so a "5%" isn't
secretly 5% ± 3% — increase N until tail estimates are stable.

---

## 6. Build order (milestones)

1. `prep.py` — load both files, drop leakage cols, build player rate features,
   resolve team names + placeholders. *Checkpoint: clean dataframes print correctly.*
2. `outcome_model.py` — fit `elo_diff -> probs`; verify it reproduces the group
   probabilities you already have. *Checkpoint: predicted ≈ baseline on the 72 rows.*
3. `simulate.py` (group stage only) — *Checkpoint: group advancement looks sane
   (strong teams advance most often).*
4. Add knockouts → champion odds. *Checkpoint: favorites have highest cup odds.*
5. `goals_model.py` + `gk_model.py` → wire into sim. *Checkpoint: Golden Boot
   leaders are strikers on deep-running teams.*
6. `results.py` + `main.py` — produce and save all tables.

---

## 7. Honest limitations to write in your report

- **The group probabilities are given, not learned** — your ML contribution is
  the knockout function + the player award models. Be upfront about this.
- **~8 qualified teams have no player rows**, so their players cannot appear in
  Golden Boot / MVP. State this; it biases awards toward teams with data.
- **No time dimension** in the player aggregates → you cannot model form or
  injuries; a benched/injured star will silently break a forecast.
- **No opponent adjustment** in raw player stats → players who fed on weak
  opposition may be overrated. Scaling the scoring rate by opponent Elo in the
  sim helps partially.
- **MVP is a heuristic, not a prediction.** Don't oversell it.
- **Best-third seeding and GD tiebreakers are simplified** vs. the real rules.
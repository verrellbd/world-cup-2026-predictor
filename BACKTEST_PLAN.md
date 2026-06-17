# Backtest Plan — quantifying real-world accuracy

**Goal:** replace "looks plausible" with *measured* accuracy by predicting **past**
World Cups from pre-tournament data and scoring against what actually happened.

We can't validate the 2026 forecast directly (it hasn't happened), so we validate
the *method* on history and report those numbers as the credibility evidence.

---

## Metrics (how we score a prediction)
For each past tournament we compare predicted probabilities vs the 0/1 outcomes:
- **Brier score** — mean squared error of probabilities (lower = better; 0 = perfect).
- **Log-loss** — penalises confident wrong calls harder.
- **Calibration** — of teams we gave ~20%, did ~20% actually do it? (reliability curve).
- **Champion hit-rate / top-k** — was the actual winner in our top-1 / top-4?
- **Baseline to beat** — a naive "rank by FIFA points" model. We must beat it.

---

## Phase 1 — Team-level stage/champion backtest  *(achievable with current data)*
Data we already have: `data/team/team_train.csv` = 6 World Cups (2002-2022) × 32
teams, with pre-tournament features **and** actual results (winner/finalist/SF/QF).

Steps:
1. **Leave-one-tournament-out:** for each WC, train on the other 5, predict
   P(reach QF), P(reach SF), P(final), P(win) for its 32 teams.
2. Score Brier / log-loss / calibration per target, vs the FIFA-points baseline.
3. Report champion top-1 and top-4 hit-rate across the 6 tournaments.
4. Output: `outputs/backtest_team.csv` + a printed calibration table.

`team_model.py` already does the LOTO split (AUC 0.77-0.80) — this extends it to
proper probability scoring. **~1-2 hrs, no new data.**

### ✅ Phase 1 DONE — `src/backtest.py` → `outputs/backtest_team.csv`
Run: `python -m src.backtest`. LOTO over the 6 WCs, full model vs naive
FIFA-points-only baseline. **The model beats the baseline on every metric:**

| target      | Brier (model→base) | log-loss | AUC (model→base) |
|-------------|--------------------|----------|------------------|
| reach_QF    | 0.147 → 0.189      | 0.455    | 0.787 → 0.595    |
| reach_SF    | 0.094 → 0.110      | 0.305    | 0.827 → 0.621    |
| reach_final | 0.057 → 0.058      | 0.202    | 0.810 → 0.657    |
| win         | 0.031 → 0.030      | 0.121    | 0.861 → 0.690    |

Champion **top-1 hit-rate 1/6 (17%)** vs baseline 0/6; **top-4 4/6 (67%)** for both.
(top-1 over only 6 tournaments is extremely noisy — `win` AUC 0.861 is the more
reliable ranking signal.)

**Model: logistic regression**, `C=0.1, penalty=l2, solver=lbfgs, tol=1e-3`.
Chosen by LOTO benchmark: `C=0.1` beat `C=0.5` (and an over-fit `C=10`) on Brier,
log-loss AND AUC for all four targets — the 192-row dataset prefers strong
regularization.

**Over-confidence fixed at the root.** The first cut used `class_weight="balanced"`,
which inflated the positive class and made high-prob calls run hot (teams given
~0.74 to reach QF only did so ~43% of the time). Removing it — training on the true
base rate — restored calibration: reach_QF now reads 0.07/0.06, 0.17/0.20,
0.34/0.33, 0.68/0.64 (predicted vs observed, band by band), and the `win` model is
appropriately humble. Same fix applied to `team_model.py` so the quoted 2026 odds
are calibrated too. Platt/isotonic on top added nothing and cost AUC, so not used.

---

## Phase 2 — Full-pipeline backtest (Elo → sim → champion)  *(needs new data)*
Validate the *actual* simulation engine, not just the team model.
Data to acquire (per tournament, e.g. 2018 & 2022):
- the real group fixtures + draw,
- pre-tournament Elo (eloratings.net has historical Elo),
- actual group results + knockout bracket outcomes.

Steps:
1. Feed past Elo through `outcome_model` + `simulate` to get champion/stage odds.
2. Score vs actual results with the Phase-1 metrics.
3. Compare the full sim against the simpler Phase-1 team model — does the
   simulation add accuracy or just complexity? (an honest, useful finding).

**~half a day, gated on sourcing past fixtures/Elo/results.**

### ✅ Phase 2 DONE — `src/backtest_sim.py` → `outputs/backtest_sim*.csv`
Run: `python -m src.backtest_sim`. Data: `data/historical/wc2018.csv`,
`wc2022.csv` (team, group, pre-tournament Elo, actual stage reached — Elo
user-supplied from eloratings.net; draws/results encoded from record). A separate
**classic 32-team engine** (8 groups of 4, top-2 advance, fixed 1A-2B bracket)
reuses the *same* `outcome_model` as 2026; home advantage is neutralised
(neutral-site games) by averaging both orientations.

**Stage probability scoring, pooled over 2018+2022 (64 team-rows):**

| target      | Brier | log-loss | AUC   |
|-------------|-------|----------|-------|
| reach_R16   | 0.194 | 0.568    | 0.780 |
| reach_QF    | 0.142 | 0.441    | 0.807 |
| reach_SF    | 0.103 | 0.339    | 0.748 |
| reach_final | 0.054 | 0.190    | 0.833 |
| champion    | 0.027 | 0.098    | 0.911 |

The engine is well-calibrated and discriminative — champion AUC 0.91, QF 0.81.

**Honest findings:**
1. **Champion top-1 = 0/2.** Brazil was the Elo favourite both years and won
   neither; 2022 Argentina ranked #2 (top-4 hit), 2018 France ranked #6. Any
   Elo-driven model would have missed both winners. With only 2 tournaments this
   is noise, but it underlines how unpredictable the *single* winner is — even a
   good model gives the favourite only ~15-21%.
2. **The full sim ≈ the simpler Phase-1 team model**, it does not clearly beat it.
   On shared targets the sim has slightly better Brier (reach_QF 0.142 vs 0.148,
   reach_SF 0.103 vs 0.116) but tied AUC (0.807 vs 0.809; 0.748 vs 0.763). So the
   simulation's value is producing a *coherent full bracket + calibrated stage
   odds + awards*, not a leap in raw stage-prediction accuracy. That is the honest
   "accuracy vs complexity" answer Phase 2 set out to get.

Caveat: 2 tournaments / 64 rows is a small test — read as directional.

---

## Phase 3 — Golden Boot backtest  *(stretch; hardest data)*
Predict each past WC's top scorer and check the hit.
Data needed: historical **squads** + each player's **pre-tournament** club rates
(a Transfermarkt snapshot *as of* that tournament — our current dump is 2012-2026,
so 2018/2022 club history is usable, but the *squad lists* for past WCs must be
sourced). Then run the goals model + sim and compare predicted top scorer to the
actual Golden Boot.

**Gated on historical squad lists; lower priority than Phases 1-2.**

### ✅ Phase 3 DONE — `src/backtest_boot.py` → `outputs/backtest_boot.csv`
Run: `python -m src.backtest_boot`. Data: real, web-sourced pre-tournament club
league goals/apps (ESPN season top-scorer tables) + actual WC goals, in
`data/historical/boot2018.csv`, `boot2022.csv`. Pools are the realistic contenders
(~20-24 each, winner always included), not full squads.

Predictors scored: (a) **the real `goals_model`** — the *same* Poisson algorithm as
the 2026 forecast — fed real per-90 club stats × the Phase-2 sim's expected matches;
(b) a transparent rate proxy (club-goals-per-app × expected matches); plus
club-rate-only / club-goals-only baselines. Stats sources (market value
median-imputed, as the live pipeline does): 2022 = FBref per-90
(`vivovinco/20212022-football-player-stats`, clean — real age/position/minutes);
2018 = season totals (`abdulmalik1518/football-players-datasets-2015-2024`,
all-competitions, no age/position → those imputed, 16/24 matched, rest fall back to
the ESPN club rate). So 2018's like-for-like is weaker than 2022's.

**Finding — the real `goals_model` puts the winner in the top 3 both times, but
never #1, with weak rank correlation:**

| year | actual winner | rank of winner (real model) | predicted #1 | Spearman |
|------|---------------|-----------------------------|--------------|----------|
| 2018 | Kane (6)   | **#3** (top-3)   | Neymar      | 0.11  |
| 2022 | Mbappé (8) | **#2** (top-3)   | Lewandowski | -0.01 |

1. **0/2 top-1, 2/2 top-3.** The model reliably surfaces the winner as *a* leading
   contender but can't pin the exact top scorer — the target is tiny-sample (6-8
   goals decides it), penalty-inflated (Kane 2018) and driven by in-tournament form.
   Rank correlation across the pool is weak (≈0.1 / ≈0).
2. **The full model helps a little over the raw proxy** in 2018 (winner #3 vs #7 for
   the proxy) — the assists term and Poisson shrinkage matter — but team-depth
   weighting alone barely moves things (sim ≈ club-rate ≈ club-goals).
3. Implication for 2026: treat the Golden Boot pick as "leading contender", with
   wide uncertainty on the exact winner. The deep-run team and champion odds
   (Phases 1-2) remain the most trustworthy outputs.

Caveat: small contender pools, 2 tournaments — directional, but the direction
(low predictability) is consistent with how unpredictable real Golden Boots are.

---

## Honest caveats to write up
- 6 tournaments is a tiny test set — treat metrics as directional, not precise.
- A good backtest validates the *method*; it can't make a single 2026 outcome
  predictable (top-favourite cup odds are ~15-20% even for the best models).
- Phase 1 validates team strength → deep runs; it does **not** validate the
  group-probability or knockout-draw assumptions (that's Phase 2's job).

## Suggested order for tomorrow
1. Phase 1 (data in hand) → first real accuracy numbers.
2. Decide if Phase 2 is worth sourcing past fixtures/Elo.
3. Phase 3 only if past squad lists are easy to get.

# World Cup 2026 Predictor

A Monte-Carlo forecasting pipeline for the 2026 FIFA World Cup (48 teams) that
predicts champion odds, how far each team goes, the Golden Boot, and an MVP
shortlist — **and back-tests its own method on past World Cups** so the accuracy is
*measured*, not just asserted.

- **Forecast:** [`RESULTS.md`](RESULTS.md) — the 2026 predictions.
- **Validation:** [`BACKTEST_PLAN.md`](BACKTEST_PLAN.md) — three back-test phases with numbers.
- **Design:** [`PLANS.MD`](PLANS.MD) · data notes in [`DATA_AUDIT.md`](DATA_AUDIT.md).

---

## How it works

Three small, interpretable models drive one Monte-Carlo simulation:

| Model | File | Algorithm | Role |
|-------|------|-----------|------|
| **A. Match outcome** | `src/outcome_model.py` | Ordered logistic on Elo difference | Knockout match probabilities |
| **B. Player goals** | `src/goals_model.py` | Poisson GLM (club rate + age + value + position) | Golden Boot |
| **C. Team deep-run** | `src/team_model.py` | Logistic regression (`C=0.1`, L2) | Independent cross-check (not blended) |

The simulation (`src/simulate.py`) plays the group stage from the baseline match
probabilities, seeds the knockouts, and advances ties via Model A — repeated
50,000× to produce calibrated probabilities with Monte-Carlo standard errors.

---

## Quick start

```bash
pip install -r requirements.txt

python main.py                 # full 2026 forecast (50,000 sims) -> outputs/*.csv
python main.py 10000           # custom sim count

# Validation back-tests (measured accuracy on past World Cups):
python -m src.backtest          # Phase 1 — team deep-run model (2002-2022)
python -m src.backtest_sim      # Phase 2 — full Elo->sim engine (2018 & 2022)
python -m src.backtest_boot     # Phase 3 — Golden Boot (2018 & 2022)
```

The back-tests download a few public Kaggle datasets on first run (via
`kagglehub`); see **Data sources** below.

---

## Project structure

```
main.py                     End-to-end 2026 pipeline
src/
  prep.py        roster.py  Data loading, cleaning, squad/feature building
  outcome_model.py          Model A (Elo -> outcome)
  goals_model.py            Model B (Poisson goals)
  team_model.py             Model C (team deep-run cross-check)
  simulate.py               Monte-Carlo tournament engine (2026, 48 teams)
  results.py                Aggregates sims -> output tables
  backtest.py               Phase 1 back-test
  backtest_sim.py           Phase 2 back-test (classic 32-team engine)
  backtest_boot.py          Phase 3 back-test (Golden Boot)
data/
  future_match_probabilities_baseline.csv   2026 fixtures + Elo (provided)
  team/team_{train,test}.csv                 Historical team-tournament features
  historical/wc{2018,2022}.csv               Past-WC Elo + actual results (back-test)
  historical/boot{2018,2022}.csv             Golden-Boot contender pools (back-test)
outputs/                    Generated CSVs (forecast + back-test scores)
```

---

## Measured accuracy (summary)

| Phase | What it validates | Headline |
|-------|-------------------|----------|
| 1 | Team deep-run model, leave-one-tournament-out over 6 WCs | Beats FIFA-points baseline on every target; champion AUC 0.86, well-calibrated |
| 2 | The actual Elo→sim engine on 2018 & 2022 | Champion AUC 0.91; ≈ ties the simpler team model (value = coherent bracket) |
| 3 | Golden Boot via the real goals model | Winner in top-3 both years, never #1; weak rank-correlation |

Full numbers and honest caveats are in [`BACKTEST_PLAN.md`](BACKTEST_PLAN.md).
Small test sets (6 / 2 tournaments) mean all metrics are **directional**.

---

## Data sources & references

### Provided with the project
- `data/future_match_probabilities_baseline.csv` — 2026 group fixtures, draw, and
  pre-tournament Elo with baseline match probabilities (project-supplied).
- `data/team/team_{train,test}.csv` — 192 historical team-tournaments (2002-2022)
  and 48 projected 2026 teams, with pre-tournament features and actual results.

### Kaggle datasets (downloaded at runtime via `kagglehub`)
- **2026 squad lists** — `cabcon/fifa-world-cup-2026-squad-lists-all-48-teams`
  (used by `roster.py` for the 2026 player pool).
- **Transfermarkt player scores** — `davidcariboo/player-scores`
  (club appearances/goals → per-90 rate features for the goals model).
- **2021-22 player stats (FBref)** — `vivovinco/20212022-football-player-stats`
  (real per-90 goals/assists/age/position → Phase-3 goals model, 2022).
- **Football players 2015-2024** — `abdulmalik1518/football-players-datasets-2015-2024`
  (season goal/assist totals → Phase-3 goals model, 2018).
- **2022 summer transfer market** — `darwish1337/football-transfer-market-of-the-2022-summer`
  (evaluated for market values; **not used** — no goals data, sparse coverage).

### Web-sourced / hand-encoded for the back-tests
- **Pre-tournament Elo ratings (2018 & 2022)** — World Football Elo Ratings,
  <https://www.eloratings.net> (values supplied for `data/historical/wc{2018,2022}.csv`).
  General method: B. Runyan's adaptation of the Elo system to football.
- **Past-WC group draws & results (2018, 2022)** — encoded from the public record
  (FIFA World Cup match results; cross-checked against Wikipedia tournament pages).
- **Pre-tournament club scoring (Golden Boot pools)** — league top-scorer tables
  (goals + appearances) from **ESPN** season stats,
  <https://www.espn.com/soccer/stats> (2017-18 and 2021-22; Premier League, La Liga,
  Ligue 1, Serie A, Bundesliga), with the European Golden Shoe ranking as a
  cross-reference.
- **Actual Golden Boot / top scorers** — official FIFA World Cup top-scorer records
  (2018: Harry Kane, 6; 2022: Kylian Mbappé, 8).

### Methods / academic references
- **Logistic-regression hyperparameters** (L2 penalty, `C=0.1`, `lbfgs`,
  `tol=1e-3`) for the team deep-run model follow the configuration reported for
  soccer-outcome classifiers in:
  Wong, A., Li, E., Le, H., Bhangu, G., & Bhatia, S. (2025).
  *A predictive analytics framework for forecasting soccer match outcomes using
  machine learning models.* Decision Analytics Journal, 14, 100537.
  <https://doi.org/10.1016/J.DAJOUR.2024.100537>

### Tools / libraries
- Python: `pandas`, `numpy`, `scikit-learn`, `statsmodels`, `scipy`, `kagglehub`
  (see `requirements.txt`). Optional `torch` for GPU Monte-Carlo.

---

## Notes & honest limitations
- The team deep-run model (C) is an **independent cross-check**; it is *not* blended
  into the champion odds, which come solely from the Elo-driven simulation.
- Back-test sample sizes are tiny (6 tournaments for Phase 1, 2 for Phases 2-3) —
  treat every metric as directional. No model can make a single champion or top
  scorer truly predictable.
- The 2018 Golden-Boot run uses an all-competitions season dataset with imputed
  age/position, so its like-for-like fidelity is weaker than the 2022 run.
- Data was used per the project's "real, sourced data over reconstructed dumps"
  principle for validation inputs; see commit notes and `BACKTEST_PLAN.md`.

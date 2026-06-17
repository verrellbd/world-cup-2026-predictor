# Build Checklist — World Cup 2026 Predictor

Derived from `PLANS.MD`. Work top-to-bottom; each step has a checkpoint to hit
before moving on.

## Environment
- [x] GPU checked: 4× H100 NVL present; **GPU 2 is free** (others ~100% util).
      Pin with `CUDA_VISIBLE_DEVICES=2` if/when GPU is used.
- [ ] `pip install -r requirements.txt` (pandas, numpy, scikit-learn, statsmodels)
- Note: core ML is tiny → CPU is fine. GPU only worth it for the simulation loop.

## Step 0 — Scaffold
- [x] Create `data/`, `src/`, `outputs/`
- [x] Move both CSVs into `data/`
- [x] Create stub module files + `main.py` + `requirements.txt`

## Step 1 — `src/prep.py`
- [ ] Load both CSVs
- [ ] Drop leakage columns (see PLANS §3) before any goals training
- [ ] Build per-player historical per-90 rate features: `xG90`, `shots90`,
      finishing %, minutes, etc. (NO same-match in-game stats)
- [ ] Team-name mapping dict (player file ↔ match file)
- [ ] Impute Elo for the 6 playoff placeholders (e.g. lowest real Elo)
- [ ] **Checkpoint:** clean dataframes print correctly

## Step 2 — `src/outcome_model.py`
- [ ] Fit `elo_diff -> (P_home, P_draw, P_away)` (ordered logistic) on the 72 rows
- [ ] Knockout helper: `P(advance) = p_home_win + 0.5 * p_draw`
- [ ] **Checkpoint:** predicted ≈ baseline probs on the 72 group rows

## Step 3 — `src/simulate.py` (group stage only)
- [ ] Sample outcomes from baseline probs; sample scorelines for GD tiebreakers
- [ ] Rank groups, take top 2 + best 8 thirds
- [ ] **Checkpoint:** strong teams advance most often

## Step 4 — Knockouts → champion odds
- [ ] Seed 32 into R32; loop R32→R16→QF→SF→Final via outcome model
- [ ] **Checkpoint:** favorites have highest cup odds

## Step 5 — Player award models → wire into sim
- [ ] `src/goals_model.py` — Poisson goals-per-90 (Golden Boot)
- [ ] `src/gk_model.py` — clean-sheet probability (Golden Glove)
- [ ] Track player goals + GK clean sheets inside the sim loop
- [ ] **Checkpoint:** Golden Boot leaders are strikers on deep-running teams

## Step 6 — `src/results.py` + `main.py`
- [ ] Aggregate sims → 6 output tables (PLANS §5), with MC standard error
- [ ] Save each as CSV in `outputs/` + print
- [ ] MVP heuristic shortlist (labeled as heuristic)
- [ ] **Checkpoint:** full pipeline runs end-to-end via `python main.py`

## Step 7 — Optional GPU
- [ ] Port the Monte Carlo kernel to GPU 2 (PyTorch/CuPy) once correct on CPU

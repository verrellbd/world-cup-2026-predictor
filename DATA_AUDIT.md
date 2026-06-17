# Data Audit

## UPDATE — player data swapped to real 2026 squads
The original synthetic player file (`fifa_world_cup_2026_player_performance.csv`)
was retired. Player features now come from two real sources joined in `roster.py`:
- **cabcon squad lists** — the actual 48×26 2026 squads (authoritative roster).
- **Transfermarkt `appearances.csv`** (davidcariboo/player-scores, 1.88M rows,
  fully read) — real per-match club goals/assists/minutes -> per-90 rates.

Join is by normalized **surname/name tokens + date of birth**: **942/1248 (75%)
matched**. The 306 unmatched are genuinely absent from Transfermarkt's appearance
data (Gulf/African/Asian domestic leagues it doesn't cover) — confirmed by
spot-checks, not a spelling bug. Handling:
- **Matched** -> real club per-90 rates.
- **Unmatched fallback** -> scoring rate from the squad list's own
  international `goals / caps`; assists from a position prior. Documented
  inconsistency: matched use club rates, unmatched use international rates.
- **Empirical-Bayes shrinkage** (weight K≈8 matches) pulls tiny-sample rates
  (e.g. 1 goal in 30 mins) back to a position prior, preventing blow-ups.
- The 6 cabcon teams with no baseline name (Bosnia, Czechia, Sweden, Türkiye,
  Congo DR, Iraq) are mapped onto the 6 playoff slots — **all 48 teams now have
  real rosters**, curing the old "8 teams without players" gap. The slot↔team
  assignment is assumed (real draw not modelled).
- Goldenglove/Model C dropped (no clean-sheet data in the new sources).

The findings below refer to the original baseline file (still in use) and are
retained for the report.

---

# Data Audit — findings before cleaning

Ran a quality pass on both files. Summary of what's clean and what needs handling.

## `future_match_probabilities_baseline.csv` (72 × 13)
- No duplicate rows.
- Probabilities `p_home_win + p_draw + p_away_win == 1` exactly on all rows; none outside [0,1]. ✅
- `elo_diff == home_elo - away_elo` wherever both present. ✅
- **`date` column is 100% null** → drop it (useless).
- **Missing Elo on 7 teams** → `away_elo`/`elo_diff` null on 21 rows:
  - 6 playoff placeholders: `UEFA_Playoff_A/B/C/D`, `Interconf_Playoff_1/2`
  - **`Panama`** — a real WC team *with* player data, but it only ever appears as an
    away team and that row has a null Elo. Easy to miss.
  - **Fix:** impute a default Elo (lowest real Elo in the file) for all 7, then
    recompute `elo_diff`. Group-stage sim uses the file's baseline probs directly,
    so imputation only feeds knockout pricing + goal-difference sampling.

## `fifa_world_cup_2026_player_performance.csv` (54,600 × 75)
- No missing values, no duplicate rows. ✅
- Synthetic full-tournament data: 1,050 matches, 1,248 players, 48 teams,
  dates 2026-06-11 → 2026-07-31, stages Group Stage → Final. Each player has
  ~44 appearances → enough to estimate stable per-player rates.
- Range checks pass: minutes ∈ [0,90], `shots_on_target ≤ shots`,
  `successful_passes ≤ total_passes`, `pass_accuracy ≤ 1`, `save_percentage ≤ 1`,
  age ∈ [15,45], no negative goals, no non-GK with saves. ✅
- **`goals > shots` on 907 rows** (851 have `shots == 0`): synthetic artifact.
  - **Fix:** compute finishing% on aggregated career totals and **clip to [0,1]**;
    don't trust per-match finishing. (These in-match shot columns are dropped as
    leakage for the goals model anyway — see PLANS §3.)
- **`clean_sheet` semantics:** never 1 when the opponent scored (0 violations), but
  it's **minutes-gated** — 13,409 rows have `clean_sheet=0` despite opponent scoring 0
  (player didn't play enough). Full-90 players: 2.3% rate vs 0.8% for partial.
  Confirms the GK model trains on `position=='Goalkeeper'` and that minutes matter.

## Third dataset — `data/team/` (validation cross-check only)
Team-level set: `team_train.csv` (192 rows = 6 World Cups 2002-2022 × 32 teams,
with real outcome labels) and `team_test.csv` (48 projected 2026 teams).
- Stage labels are **cumulative** (winner ⇒ finalist ⇒ semi ⇒ QF). 6 winners only
  → 'winner' not modelled; we model reach-QF (48 pos) and reach-SF (24 pos).
- `squad_total_market_value_eur` null for the 2002 tournament (32 rows) → median-imputed.
- Covers 39 of our 48 WC teams (missing the 6 playoff slots + Cape Verde, Curaçao,
  Côte d'Ivoire). Used by `src/team_model.py` as an **independent** logistic model
  (LOTO AUC ≈ 0.77/0.80) that cross-checks the simulation's stage odds — NOT merged
  into the Elo-calibrated sim. It over-rates the 3 hosts (is_host), which the
  cross-check surfaces rather than hides.

## Team coverage (for awards)
- 48 WC teams in the baseline. **8 real teams have no player rows**
  (`Cape_Verde`, `Curaçao`, `Côte d'Ivoire`, `Haiti`, `Jordan`, `New Zealand`,
  `Norway`, `Paraguay`) plus the 6 playoff placeholders → their players can't
  appear in Golden Boot / MVP. Overlapping team names match exactly across files
  (no remapping needed), so the name map is identity for matched teams.

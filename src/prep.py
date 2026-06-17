"""Load + clean data and expose features for the models.

Two data sources now:
  - Baseline fixtures (future_match_probabilities_baseline.csv): the 72 group
    matches + Elo. Cleaned here (drop dead `date`, impute Elo, recompute diff).
  - Real 2026 squads (cabcon) joined to Transfermarkt appearances for per-90 rate
    features. See roster.py / DATA_AUDIT.md. The old synthetic player file is
    retired.

build_player_rates()        -> one row per squad player with rate features.
load_training_appearances() -> per-match club appearances (matched players) used
                               to fit the Poisson goals model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .roster import TM_DIR, build_full_roster

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BASELINE_CSV = DATA / "future_match_probabilities_baseline.csv"


# --------------------------------------------------------------------------- #
# Baseline fixtures (unchanged)
# --------------------------------------------------------------------------- #
def build_team_elo(baseline: pd.DataFrame) -> dict[str, float]:
    elo: dict[str, float] = {}
    for _, r in baseline.iterrows():
        if pd.notna(r["home_elo"]):
            elo[r["home_team"]] = float(r["home_elo"])
        if pd.notna(r["away_elo"]):
            elo[r["away_team"]] = float(r["away_elo"])
    return elo


def load_baseline() -> tuple[pd.DataFrame, dict[str, float]]:
    b = pd.read_csv(BASELINE_CSV).drop(columns=["date"])
    elo = build_team_elo(b)
    default_elo = min(elo.values())
    teams = sorted(set(b["home_team"]) | set(b["away_team"]))
    imputed = [t for t in teams if t not in elo]
    for t in imputed:
        elo[t] = default_elo
    b["home_elo"] = b["home_team"].map(elo)
    b["away_elo"] = b["away_team"].map(elo)
    b["elo_diff"] = b["home_elo"] - b["away_elo"]
    b.attrs["imputed_elo_teams"] = imputed
    b.attrs["default_elo"] = default_elo
    return b, elo


# --------------------------------------------------------------------------- #
# Player rates (real 2026 squads)
# --------------------------------------------------------------------------- #
def build_player_rates() -> pd.DataFrame:
    """One row per squad player with leakage-free rate features."""
    r = build_full_roster()
    # log market value (median-impute missing), used as a quality feature
    mv = r["market_value"].astype(float)
    r["log_market_value"] = np.log1p(mv.fillna(mv.median()))
    r["is_forward"] = (r["pos"] == "FW").astype(int)
    # log-rates: feeding the rate into a Poisson exp() linearly over-amplifies
    # high scorers, so use logs -> the model stays ~proportional to the rate.
    r["log_goals_rate"] = np.log(r["goals_per90"] + 0.01)
    r["log_assists_rate"] = np.log(r["assists_per90"] + 0.01)
    return r


def load_training_appearances() -> pd.DataFrame:
    """Per-match club appearances for matched players + their rate features.

    This is the training data for the Poisson goals model: each row is one club
    match (goals scored, minutes played), tagged with the player's career rate
    features so the model maps rates -> expected goals.
    """
    rates = build_player_rates()
    matched = rates[rates["matched"]].copy()
    ids = set(matched["tm_player_id"].astype(int))

    ap = pd.read_csv(TM_DIR / "appearances.csv",
                     usecols=["player_id", "goals", "minutes_played"])
    ap = ap[ap["player_id"].isin(ids) & (ap["minutes_played"] > 0)]
    feats = matched.set_index("tm_player_id")[
        ["log_goals_rate", "log_assists_rate", "age", "log_market_value",
         "is_forward"]]
    ap = ap.merge(feats, left_on="player_id", right_index=True, how="inner")
    return ap


def main() -> None:
    baseline, _ = load_baseline()
    rates = build_player_rates()
    print("BASELINE:", baseline.shape, "| no nulls:",
          not baseline.isna().any().any())
    print("PLAYER RATES:", rates.shape,
          "| teams:", rates["team_base"].nunique(),
          "| matched:", int(rates["matched"].sum()),
          "| fallback:", int((~rates["matched"]).sum()))
    print("  any rate null:", rates[["goals_per90", "assists_per90"]]
          .isna().any().any())
    cols = ["player_name", "team_base", "pos", "minutes_total", "goals_per90"]
    print("\nTop goals_per90 (matched, >=3000 mins):")
    print(rates[rates.matched & (rates.minutes_total >= 3000)]
          .sort_values("goals_per90", ascending=False)[cols].head(8)
          .to_string(index=False))


if __name__ == "__main__":
    main()

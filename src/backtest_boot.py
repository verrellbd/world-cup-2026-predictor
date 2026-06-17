"""Phase 3 backtest — Golden Boot. Does pre-tournament club form + team depth
predict each past World Cup's top scorer?

Method (transparent, rate-driven — the dominant signal of the project's Poisson
goals model):
    predicted WC goals = (club goals / club apps) * expected WC matches * share
where `expected WC matches` comes from the Phase-2 simulation's stage
probabilities for that player's national team (3 group games + expected knockout
games), so a striker on a deep-running team is rewarded over an equal scorer on a
weak one. We compare the predicted ranking to the ACTUAL Golden Boot.

Data: real, web-sourced pre-tournament club league goals/appearances (ESPN season
top-scorer tables) + actual WC goals, in data/historical/boot{2018,2022}.csv.
NB: candidate pools are the realistic contenders, not full squads — the actual
winner is always included, so top-k hit-rate is meaningful.

Baseline to beat: rank by club goals alone (ignore team depth). Does the sim add
value?  Run: `python -m src.backtest_boot` -> outputs/backtest_boot.csv
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.backtest_sim import run_backtest_sim

DATA = Path(__file__).resolve().parents[1] / "data" / "historical"
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
SHARE = 0.9  # starter minutes share for the rate proxy; constant -> no rank effect

# Real per-90 player stats (Kaggle) -> lets us run the ACTUAL goals model on the
# contender pool, like-for-like with the 2026 forecast. Two source schemas:
#   "fbref"   : 2021-22 FBref per-90 stats — clean (goals/assists per 90, age, pos).
#   "seasonal": 2015-24 season totals — goals/assists/matches only (no age/pos);
#               all-competitions, partial coverage -> weaker, heavily imputed.
STATS_DATASETS = {
    2022: ("vivovinco/20212022-football-player-stats", "fbref", None),
    2018: ("abdulmalik1518/football-players-datasets-2015-2024", "seasonal",
           "2017/2018"),
}


def _norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s))
                   if not unicodedata.combining(c)).lower().strip()


@lru_cache(maxsize=4)
def _load_stats(year: int):
    """(normalized DataFrame, schema) for the prior club season, or (None, None).

    Normalized columns: _n, g90, a90, age, is_fw, share  (NaN where unavailable).
    """
    spec = STATS_DATASETS.get(year)
    if spec is None:
        return None, None
    slug, schema, season = spec
    import kagglehub
    path = Path(kagglehub.dataset_download(slug))
    csv = next(path.glob("*.csv"))
    if schema == "fbref":
        d = pd.read_csv(csv, sep=";", encoding="latin-1")
        out = pd.DataFrame({
            "_n": d["Player"].map(_norm),
            "g90": d["Goals"].astype(float), "a90": d["Assists"].astype(float),
            "age": d["Age"].astype(float),
            "is_fw": d["Pos"].astype(str).str.startswith("FW").astype(float),
            "share": np.clip((d["Min"] / d["MP"].clip(lower=1)) / 90.0, 0, 1),
        })
    else:  # seasonal totals: derive per-match rates; no age/pos/minutes
        d = pd.read_csv(csv)
        d = d[d["Seasons"].astype(str).str.contains(season, na=False)].copy()
        m = d["Matches"].clip(lower=1)
        out = pd.DataFrame({
            "_n": d["Players"].map(_norm),
            "g90": d["Goals"] / m, "a90": d["Assists"] / m,
            "age": np.nan, "is_fw": np.nan, "share": np.nan,
        })
    return out.reset_index(drop=True), schema


def _goals_model_rate(pool: pd.DataFrame, year: int) -> pd.Series | None:
    """Per-match expected goals from the REAL Poisson goals_model, using real
    club stats. Returns None if no stats dataset for the year.

    Features match goals_model.FEATURES exactly; market value is median-imputed
    (the live pipeline's own fallback). For the seasonal schema, age/position are
    unavailable so they are imputed (attacker pool -> is_forward=1, age=28),
    leaving the differentiating signal to the real goals/assists rates; unmatched
    players fall back to their sourced club goals-per-app.
    """
    stats, schema = _load_stats(year)
    if stats is None:
        return None
    from src.goals_model import fit_goals_model

    model, rates2026 = fit_goals_model()
    log_mv_impute = float(np.log1p(rates2026["market_value"].median()))

    feats = []
    for _, p in pool.iterrows():
        n = _norm(p["player"])
        h = stats[stats["_n"] == n]
        if h.empty:                       # surname fallback
            h = stats[stats["_n"].str.contains(n.split()[-1], regex=False)]
        if h.empty:                       # no real stats -> use sourced club rate
            g90, a90, age, isfw, share = p["club_goals"] / p["club_apps"], 0.1, \
                28.0, 1.0, SHARE
        else:
            r = h.iloc[0]
            g90, a90 = float(r["g90"]), float(r["a90"])
            age = 28.0 if pd.isna(r["age"]) else float(r["age"])
            isfw = 1.0 if pd.isna(r["is_fw"]) else float(r["is_fw"])
            share = SHARE if pd.isna(r["share"]) else float(r["share"])
        feats.append({
            "log_goals_rate": np.log(g90 + 0.01),
            "log_assists_rate": np.log(a90 + 0.01),
            "age": age, "log_market_value": log_mv_impute,
            "is_forward": isfw, "_share": share})
    fdf = pd.DataFrame(feats)
    exp_per90 = model.expected_goals_per90(fdf)
    return pd.Series(exp_per90 * fdf["_share"].to_numpy(), index=pool.index)


def _expected_matches(sim_per_team: pd.DataFrame) -> pd.DataFrame:
    """3 group games + expected knockout games from sim stage probabilities."""
    s = sim_per_team.copy()
    s["exp_matches"] = (3.0 + s["reach_R16_pred"] + s["reach_QF_pred"]
                        + s["reach_SF_pred"] + s["reach_final_pred"])
    return s[["year", "team", "exp_matches"]]


def run_backtest_boot(n_sims: int = 20000, save: bool = True) -> dict:
    sim = run_backtest_sim(n_sims=n_sims, save=False)
    exp = _expected_matches(sim["per_team"])

    rows = []
    for f in sorted(DATA.glob("boot*.csv")):
        year = int("".join(c for c in f.stem if c.isdigit()))
        df = pd.read_csv(f)
        df["year"] = year
        df = df.merge(exp, on=["year", "team"], how="left")
        if df["exp_matches"].isna().any():
            miss = df.loc[df["exp_matches"].isna(), "team"].unique()
            raise ValueError(f"{year}: teams not in sim: {miss}")
        df["club_rate"] = df["club_goals"] / df["club_apps"]
        df["pred_goals"] = df["club_rate"] * df["exp_matches"] * SHARE
        # Real goals_model (same algorithm as the 2026 forecast), where stats exist
        model_rate = _goals_model_rate(df, year)
        df["model_rate"] = model_rate if model_rate is not None else np.nan
        df["pred_goals_model"] = (df["model_rate"] * df["exp_matches"]
                                  if model_rate is not None else np.nan)
        rows.append(df)
    allp = pd.concat(rows, ignore_index=True)

    # ---- per-tournament scoring: model (rate x depth) vs club-rate-only ----
    summary = []
    for year, g in allp.groupby("year"):
        g = g.copy()
        actual_winner = g.loc[g["wc_goals"].idxmax(), "player"]
        predictors = [("goals_model_x_depth", "pred_goals_model"),
                      ("sim_proxy_rate_x_depth", "pred_goals"),
                      ("club_rate_only", "club_rate"),
                      ("club_goals_only", "club_goals")]
        for label, col in predictors:
            if g[col].isna().all():       # e.g. goals_model has no stats for 2018
                continue
            gr = g.sort_values(col, ascending=False).reset_index(drop=True)
            wr = int(gr.index[gr["player"] == actual_winner][0])
            rho = spearmanr(g[col], g["wc_goals"]).correlation
            summary.append({
                "year": year, "predictor": label,
                "actual_winner": actual_winner,
                "pred_top1": gr.loc[0, "player"],
                "winner_rank": wr + 1,
                "top1_hit": int(wr == 0),
                "top3_hit": int(wr < 3),
                "spearman_vs_actual": rho,
            })
    summary = pd.DataFrame(summary)

    if save:
        OUTPUTS.mkdir(exist_ok=True)
        allp.to_csv(OUTPUTS / "backtest_boot_players.csv", index=False)
        summary.to_csv(OUTPUTS / "backtest_boot.csv", index=False)

    return {"players": allp, "summary": summary}


def main() -> None:
    out = run_backtest_boot(save=True)
    fmt = lambda v: f"{v:.3f}"
    print("Phase 3 backtest — Golden Boot (pre-tournament club form x sim depth)\n")
    for year, g in out["players"].groupby("year"):
        has_model = not g["pred_goals_model"].isna().all()
        rank_col = "pred_goals_model" if has_model else "pred_goals"
        gg = g.sort_values(rank_col, ascending=False).reset_index(drop=True)
        tag = "real goals_model x depth" if has_model else "rate proxy x depth"
        print(f"=== {year} — predicted top 6 by {tag} (actual Golden Boot: "
              f"{g.loc[g.wc_goals.idxmax(),'player']} {int(g.wc_goals.max())}) ===")
        show = gg[["player", "team", "club_goals", "club_apps",
                   "exp_matches", rank_col, "wc_goals"]].head(6)
        print(show.to_string(index=False, float_format=fmt))
        print()
    print("Scoring — sim model vs baselines (winner_rank: 1 = perfect):")
    print(out["summary"].to_string(index=False, float_format=fmt))
    print(f"\nSaved -> {OUTPUTS / 'backtest_boot.csv'}")


if __name__ == "__main__":
    main()

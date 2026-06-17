"""Phase 2 backtest — validate the actual Elo -> simulation engine on past WCs.

Phase 1 (`src/backtest.py`) validated the team-strength model. This goes further:
it feeds *pre-tournament* Elo for a past World Cup through the SAME `outcome_model`
used for 2026, simulates the classic 32-team tournament, and scores the resulting
stage/champion probabilities against what actually happened.

Format note: 2018 & 2022 are 32 teams / 8 groups of 4 / top-2 advance, with a FIXED
knockout bracket (1A-2B, 1C-2D, ...), unlike the 48-team 2026 format in
`simulate.py`. Matches are neutral-site, so we *neutralise* the outcome model's
built-in home advantage by averaging both orientations.

Data: one CSV per tournament in `data/historical/` with columns
`team, group, elo, result` (result in group/R16/QF/SF/final/champion).

Run: `python -m src.backtest_sim`  ->  outputs/backtest_sim.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.outcome_model import fit_outcome_model

DATA = Path(__file__).resolve().parents[1] / "data" / "historical"
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"

# Cumulative stage ladder. A team with result R reached every stage up to R.
LADDER = ["group", "R16", "QF", "SF", "final", "champion"]
RANK = {s: i for i, s in enumerate(LADDER)}
# Targets we score = "reached at least this stage" (drop trivial reach_group).
TARGETS = ["reach_R16", "reach_QF", "reach_SF", "reach_final", "champion"]

# Fixed 32-team bracket: R16 matches as (group winner, group runner-up), ordered
# so adjacent winners pair into the correct QFs/SFs (standard FIFA layout).
R16_SPEC = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"),
            ("F", "E"), ("H", "G"), ("B", "A"), ("D", "C")]
GROUP_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
EPS = 1e-6


def _sym_match(elo_i, elo_j, model):
    """Neutral-site (P_i_win, P_draw, P_j_win): average both home orientations."""
    ph1, pd1, pa1 = model.predict(elo_i - elo_j)   # i at home
    ph2, pd2, pa2 = model.predict(elo_j - elo_i)   # j at home
    return 0.5 * (ph1 + pa2), 0.5 * (pd1 + pd2), 0.5 * (pa1 + ph2)


def _sym_advance(elo_a, elo_b, model):
    """Neutral knockout: P(a advances), home advantage averaged out."""
    return 0.5 * (model.p_advance(elo_a - elo_b)
                  + (1.0 - model.p_advance(elo_b - elo_a)))


def simulate_tournament(df: pd.DataFrame, model, n_sims: int, rng) -> pd.DataFrame:
    """Return per-team probabilities of reaching each cumulative stage."""
    teams = df["team"].tolist()
    nT = len(teams)
    tidx = {t: i for i, t in enumerate(teams)}
    elo = df.set_index("team")["elo"].to_dict()
    groups = {g: sub["team"].tolist() for g, sub in df.groupby("group")}

    reached = {s: np.zeros(nT) for s in ("R16", "QF", "SF", "final", "champion")}

    # group winner / runner global indices per sim
    g_winner = {g: None for g in groups}
    g_runner = {g: None for g in groups}

    for g, members in groups.items():
        gi = np.array([tidx[t] for t in members])
        e = np.array([elo[t] for t in members], float)
        pts = np.zeros((n_sims, 4)); gd = np.zeros((n_sims, 4)); gf = np.zeros((n_sims, 4))
        for a, b in GROUP_PAIRS:
            pa, pdr, _ = _sym_match(e[a], e[b], model)
            cum = np.array([pa, pa + pdr])
            u = rng.random(n_sims)
            out = (u[:, None] > cum[None, :]).sum(1)        # 0 a,1 draw,2 b
            ediff = e[a] - e[b]
            lam_a = np.clip(1.3 + 0.0025 * ediff, 0.2, 4.0)
            lam_b = np.clip(1.3 - 0.0025 * ediff, 0.2, 4.0)
            ga = rng.poisson(lam_a, n_sims); gb = rng.poisson(lam_b, n_sims)
            wa, wb, dr = out == 0, out == 2, out == 1
            ga = np.where(wa & (ga <= gb), gb + 1, ga)
            gb = np.where(wb & (gb <= ga), ga + 1, gb)
            gb = np.where(dr, ga, gb)
            pts[:, a] += np.where(wa, 3, np.where(dr, 1, 0))
            pts[:, b] += np.where(wb, 3, np.where(dr, 1, 0))
            gd[:, a] += ga - gb; gd[:, b] += gb - ga
            gf[:, a] += ga; gf[:, b] += gb
        key = pts * 1e9 + gd * 1e6 + gf * 1e3 + e[None, :]   # tiebreak by elo
        order = np.argsort(-key, axis=1)                     # (n,4) local ranks
        win_local = order[:, 0]; run_local = order[:, 1]
        g_winner[g] = gi[win_local]; g_runner[g] = gi[run_local]
        # all 4 minus nobody: top-2 advance to R16
        np.add.at(reached["R16"], gi[win_local], 1)
        np.add.at(reached["R16"], gi[run_local], 1)

    # ---- knockouts: build R16 field in bracket order, then pair adjacently ----
    field = []
    for wg, rg in R16_SPEC:
        field.append(g_winner[wg]); field.append(g_runner[rg])
    current = np.stack(field, axis=1)                        # (n, 16) global idx
    elo_arr = np.array([elo[t] for t in teams], float)
    for stage in ("QF", "SF", "final", "champion"):
        a = current[:, 0::2]; b = current[:, 1::2]
        pa = _sym_advance(elo_arr[a], elo_arr[b], model)
        a_adv = rng.random(a.shape) < pa
        winners = np.where(a_adv, a, b)
        for col in range(winners.shape[1]):
            np.add.at(reached[stage], winners[:, col], 1)
        current = winners

    out = pd.DataFrame({"team": teams})
    out["reach_R16"] = reached["R16"] / n_sims
    out["reach_QF"] = reached["QF"] / n_sims
    out["reach_SF"] = reached["SF"] / n_sims
    out["reach_final"] = reached["final"] / n_sims
    out["champion"] = reached["champion"] / n_sims
    return out


def _actual_indicators(df: pd.DataFrame) -> pd.DataFrame:
    r = df["result"].map(RANK)
    ind = pd.DataFrame({"team": df["team"]})
    ind["reach_R16"] = (r >= RANK["R16"]).astype(int)
    ind["reach_QF"] = (r >= RANK["QF"]).astype(int)
    ind["reach_SF"] = (r >= RANK["SF"]).astype(int)
    ind["reach_final"] = (r >= RANK["final"]).astype(int)
    ind["champion"] = (r >= RANK["champion"]).astype(int)
    return ind


def _phase1_oof(years: list[int]) -> pd.DataFrame:
    """Phase-1 team model's leave-one-tournament-out preds for the given years.

    Lets us answer: does the full simulation beat the simpler team model?
    """
    from src.backtest import _oof_probs
    from src.team_model import NUMERIC, _features
    tt = Path(__file__).resolve().parents[1] / "data" / "team" / "team_train.csv"
    train = pd.read_csv(tt)
    grp = train["version"].to_numpy()
    X = StandardScaler().fit_transform(
        _features(train, medians=train[NUMERIC].median()).to_numpy(float))
    res = train[["version", "team"]].copy()
    for tgt, col in (("reach_QF", "quarter_finalist"), ("reach_SF", "semi_finalist")):
        res[f"p1_{tgt}"] = _oof_probs(X, train[col].to_numpy(int), grp)
    return res[res["version"].isin(years)].copy()


def run_backtest_sim(n_sims: int = 20000, seed: int = 42,
                     save: bool = True) -> dict:
    model = fit_outcome_model()
    rng = np.random.default_rng(seed)
    files = sorted(DATA.glob("wc*.csv"))
    if not files:
        raise FileNotFoundError(f"No tournament CSVs in {DATA}")

    per_team, years = [], []
    for f in files:
        year = int("".join(ch for ch in f.stem if ch.isdigit()))
        years.append(year)
        df = pd.read_csv(f)
        pred = simulate_tournament(df, model, n_sims, rng)
        act = _actual_indicators(df)
        merged = pred.merge(act, on="team", suffixes=("_pred", "_act"))
        merged.insert(0, "year", year)
        per_team.append(merged)
    allteams = pd.concat(per_team, ignore_index=True)

    # ---- probability scoring, pooled across tournaments ----
    rows = []
    for t in TARGETS:
        y = allteams[f"{t}_act"].to_numpy(int)
        p = np.clip(allteams[f"{t}_pred"].to_numpy(float), EPS, 1 - EPS)
        rows.append({"target": t, "n_pos": int(y.sum()),
                     "brier": brier_score_loss(y, p),
                     "log_loss": log_loss(y, p, labels=[0, 1]),
                     "auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan})
    metrics = pd.DataFrame(rows)

    # ---- champion top-1 / top-4 per tournament ----
    champ_rows = []
    for year, g in allteams.groupby("year"):
        gg = g.sort_values("champion_pred", ascending=False).reset_index(drop=True)
        wr = gg.index[gg["champion_act"] == 1]
        r = int(wr[0]) if len(wr) else 99
        champ_rows.append({"year": year, "actual_champion":
                           g.loc[g["champion_act"] == 1, "team"].iloc[0],
                           "champ_rank": r + 1, "top1": int(r == 0), "top4": int(r < 4)})
    champion = pd.DataFrame(champ_rows)

    # ---- sim vs Phase-1 team model on shared reach_QF / reach_SF ----
    p1 = _phase1_oof(years)
    cmp = allteams.merge(p1, left_on=["year", "team"],
                         right_on=["version", "team"], how="inner")
    vs_rows = []
    for t in ("reach_QF", "reach_SF"):
        y = cmp[f"{t}_act"].to_numpy(int)
        for label, col in (("sim", f"{t}_pred"), ("team_model", f"p1_{t}")):
            p = np.clip(cmp[col].to_numpy(float), EPS, 1 - EPS)
            vs_rows.append({"target": t, "model": label,
                            "brier": brier_score_loss(y, p),
                            "auc": roc_auc_score(y, p)})
    versus = pd.DataFrame(vs_rows)

    if save:
        OUTPUTS.mkdir(exist_ok=True)
        metrics.to_csv(OUTPUTS / "backtest_sim.csv", index=False)
        champion.to_csv(OUTPUTS / "backtest_sim_champion.csv", index=False)
        versus.to_csv(OUTPUTS / "backtest_sim_vs_team.csv", index=False)
        allteams.to_csv(OUTPUTS / "backtest_sim_per_team.csv", index=False)

    return {"metrics": metrics, "champion": champion, "versus": versus,
            "per_team": allteams, "years": years}


def main() -> None:
    out = run_backtest_sim(save=True)
    fmt = lambda v: f"{v:.3f}"
    print(f"Phase 2 backtest — Elo->sim engine on {out['years']} "
          f"({len(out['per_team'])} team-rows)\n")
    print("Stage probability scoring (pooled):")
    print(out["metrics"].to_string(index=False, float_format=fmt, na_rep="—"))
    print("\nChampion prediction per tournament:")
    print(out["champion"].to_string(index=False))
    print("\nDoes the sim beat the simpler Phase-1 team model? (shared rows)")
    print(out["versus"].to_string(index=False, float_format=fmt))
    print(f"\nSaved -> {OUTPUTS / 'backtest_sim.csv'}")


if __name__ == "__main__":
    main()

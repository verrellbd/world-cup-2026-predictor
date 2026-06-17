"""Phase 1 backtest — measured accuracy of the team-level deep-run model.

We can't validate the 2026 forecast directly, so we validate the *method* on the
6 historical World Cups (2002-2022, 192 team-tournaments) in `data/team/`.

For every tournament we leave it out, train on the other 5, and predict
P(reach QF / SF / final / win) for its 32 teams. We then score those
out-of-fold probabilities against the 0/1 outcomes with:
  - Brier score   (mean squared error of probabilities; lower better)
  - Log-loss      (punishes confident wrong calls; lower better)
  - AUC           (ranking quality)
  - Calibration   (of teams we gave ~p, did ~p actually do it?)
  - Champion top-1 / top-4 hit-rate across the 6 tournaments
Every metric is reported for the full model AND a naive "FIFA points only"
baseline that we must beat.  Output: outputs/backtest_team.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from src.team_model import NUMERIC, _features

DATA = Path(__file__).resolve().parents[1] / "data" / "team"
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"

# 4 nested stage targets, easiest -> hardest (positives per 192 rows in comment).
TARGETS = {
    "reach_QF": "quarter_finalist",  # 48 positives
    "reach_SF": "semi_finalist",     # 24
    "reach_final": "finalist",       # 12
    "win": "winner",                 # 6
}
EPS = 1e-6


def _oof_probs(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Leave-one-tournament-out out-of-fold predicted probabilities."""
    oof = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        # NOTE: no class_weight — training on the true base rate keeps the
        # probabilities calibrated. `balanced` re-weighting inflated the
        # positive class and made the model badly over-confident (Brier ~0.19
        # vs 0.16, top-band reach_QF predicted 0.74 vs 0.43 observed).
        # Hyperparameters (L2, C=0.1, lbfgs, tol=1e-3) per Wong et al. (2025),
        # Decision Analytics Journal 14:100537; confirmed best by LOTO here.
        m = LogisticRegression(C=0.1, penalty="l2", solver="lbfgs",
                               tol=1e-3, max_iter=1000)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def _calibration(y: np.ndarray, p: np.ndarray, bins=(0, .1, .25, .5, 1.01)):
    """Reliability table: predicted vs observed frequency per probability band."""
    rows = []
    idx = np.digitize(p, bins[1:-1])
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({
            "band": f"{bins[b]:.2f}-{bins[b + 1] if b < len(bins) - 2 else 1.0:.2f}",
            "n": int(m.sum()),
            "mean_pred": float(p[m].mean()),
            "obs_freq": float(y[m].mean()),
        })
    return pd.DataFrame(rows)


def _champion_hitrate(df: pd.DataFrame, prob_col: str) -> tuple[float, float]:
    """Across tournaments: was the actual winner ranked top-1 / top-4 by prob?"""
    top1 = top4 = 0
    groups = df["version"].unique()
    for v in groups:
        g = df[df["version"] == v].sort_values(prob_col, ascending=False)
        ranks = g.reset_index(drop=True)
        win_rank = ranks.index[ranks["winner"] == 1]
        if len(win_rank) == 0:        # winner missing (shouldn't happen)
            continue
        r = int(win_rank[0])
        top1 += r == 0
        top4 += r < 4
    return top1 / len(groups), top4 / len(groups)


def run_backtest(save: bool = True) -> dict[str, pd.DataFrame]:
    train = pd.read_csv(DATA / "team_train.csv")
    groups = train["version"].to_numpy()
    medians = train[NUMERIC].median()

    # Full model design matrix (all features + continent dummies), scaled.
    Xfull = StandardScaler().fit_transform(
        _features(train, medians=medians).to_numpy(float))
    # Baseline: FIFA points only (the naive model we must beat).
    Xbase = StandardScaler().fit_transform(
        train[["fifa_points_pre_tournament"]].fillna(medians).to_numpy(float))

    metric_rows, calib_tables = [], {}
    oof_store = {}
    for name, col in TARGETS.items():
        y = train[col].to_numpy(int)
        for label, X in (("model", Xfull), ("baseline_fifa", Xbase)):
            p = np.clip(_oof_probs(X, y, groups), EPS, 1 - EPS)
            oof_store[(name, label)] = p
            metric_rows.append({
                "target": name,
                "model": label,
                "n_pos": int(y.sum()),
                "brier": brier_score_loss(y, p),
                "log_loss": log_loss(y, p, labels=[0, 1]),
                "auc": roc_auc_score(y, p),
            })
        calib_tables[name] = _calibration(y, oof_store[(name, "model")])

    metrics = pd.DataFrame(metric_rows)

    # Champion top-1/top-4 from the `win` target's out-of-fold probs.
    champ_rows = []
    for label in ("model", "baseline_fifa"):
        d = train[["version", "winner"]].copy()
        d["p"] = oof_store[("win", label)]
        t1, t4 = _champion_hitrate(d, "p")
        champ_rows.append({"model": label, "top1_rate": t1, "top4_rate": t4,
                           "n_tournaments": train["version"].nunique()})
    champ = pd.DataFrame(champ_rows)

    if save:
        OUTPUTS.mkdir(exist_ok=True)
        metrics.to_csv(OUTPUTS / "backtest_team.csv", index=False)
        champ.to_csv(OUTPUTS / "backtest_champion.csv", index=False)

    return {"metrics": metrics, "champion": champ, "calibration": calib_tables}


def main() -> None:
    out = run_backtest(save=True)
    fmt = lambda v: f"{v:.3f}"
    print("Phase 1 backtest — leave-one-tournament-out (6 World Cups, 192 rows)\n")
    print("Probability scoring (model vs naive FIFA-points baseline):")
    print(out["metrics"].to_string(index=False, float_format=fmt))

    print("\nCalibration (full model) — reach_QF & win:")
    for name in ("reach_QF", "win"):
        print(f"  [{name}]")
        print(out["calibration"][name].to_string(index=False, float_format=fmt))

    print("\nChampion hit-rate across the 6 tournaments:")
    print(out["champion"].to_string(index=False, float_format=fmt))
    print(f"\nSaved -> {OUTPUTS / 'backtest_team.csv'}")


if __name__ == "__main__":
    main()

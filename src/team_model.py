"""Independent team-level 'deep-run' model — a validation cross-check.

Trained on a SEPARATE dataset (data/team/): 192 historical team-tournaments
(2002-2022) with real outcomes, plus 48 projected 2026 teams. We fit logistic
models for cumulative reach probabilities (reach QF, reach SF) from pre-tournament
team features, then score the 2026 teams.

This is *not* merged into the Elo-calibrated simulation — it is a parallel model
trained on real historical results, used to sanity-check the simulation's stage
odds. 'winner' is intentionally not modelled (only 6 positives in 192 rows).

Caveats: small data (192 rows); 9 of our 48 WC teams are absent from the 2026
file (incl. Cape Verde, Curaçao, Côte d'Ivoire) so they can't be scored.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "team"

NUMERIC = [
    "is_host", "goals_scored_last_4y", "goals_received_last_4y",
    "wins_last_4y", "losses_last_4y", "draws_last_4y", "world_cup_titles_before",
    "squad_total_market_value_eur", "fifa_rank_pre_tournament",
    "fifa_points_pre_tournament", "squad_avg_age",
    "world_cup_participations_before", "groups_passed_before", "round16_before",
    "quarterfinals_before", "semifinals_before", "finals_before",
]
TARGETS = {"reach_QF": "quarter_finalist", "reach_SF": "semi_finalist"}


def _features(df: pd.DataFrame, columns: list[str] | None = None,
              medians: pd.Series | None = None):
    X = df[NUMERIC].copy()
    if medians is not None:
        X = X.fillna(medians)        # impute (2002 lacks market value)
    cont = pd.get_dummies(df["continent"], prefix="cont")
    X = pd.concat([X, cont], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


@dataclass
class TeamModel:
    models: dict[str, LogisticRegression]
    scaler: StandardScaler
    columns: list[str]
    cv_auc: dict[str, float]
    medians: pd.Series

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.scaler.transform(_features(df, self.columns, self.medians))
        out = pd.DataFrame({"team": df["team"].values})
        for name, m in self.models.items():
            out[f"hist_{name}"] = m.predict_proba(X)[:, 1]
        return out


def fit_team_model() -> TeamModel:
    train = pd.read_csv(DATA / "team_train.csv")
    medians = train[NUMERIC].median()
    Xtr = _features(train, medians=medians)
    columns = list(Xtr.columns)
    scaler = StandardScaler().fit(Xtr)
    Xs = scaler.transform(Xtr)
    groups = train["version"].values

    models, cv_auc = {}, {}
    logo = LeaveOneGroupOut()
    for name, col in TARGETS.items():
        y = train[col].to_numpy(int)
        # honest leave-one-tournament-out AUC
        oof = np.zeros(len(y))
        for tr_i, te_i in logo.split(Xs, y, groups):
            # No class_weight: training on the true base rate keeps the reach
            # probabilities calibrated (see src/backtest.py). `balanced`
            # re-weighting made the model over-confident without raising AUC.
            # Hyperparameters (L2, C=0.1, lbfgs, tol=1e-3) follow Wong et al.
            # (2025), Decision Analytics Journal 14:100537; LOTO-validated here.
            m = LogisticRegression(C=0.1, penalty="l2", solver="lbfgs",
                                   tol=1e-3, max_iter=1000)
            m.fit(Xs[tr_i], y[tr_i])
            oof[te_i] = m.predict_proba(Xs[te_i])[:, 1]
        cv_auc[name] = roc_auc_score(y, oof)
        # final model on all data
        models[name] = LogisticRegression(
            C=0.1, penalty="l2", solver="lbfgs", tol=1e-3, max_iter=1000).fit(Xs, y)
    return TeamModel(models=models, scaler=scaler, columns=columns,
                     cv_auc=cv_auc, medians=medians)


def score_2026(model: TeamModel | None = None) -> pd.DataFrame:
    if model is None:
        model = fit_team_model()
    test = pd.read_csv(DATA / "team_test.csv")
    return model.predict(test)


def compare_with_sim(sim_stage: pd.DataFrame,
                     model: TeamModel | None = None) -> pd.DataFrame:
    """Join the historical model's 2026 odds against the simulation's stage odds.

    `sim_stage` is results.stage_matrix(res) (has reach_QF, reach_SF, team).
    """
    hist = score_2026(model)
    cols = ["team", "reach_QF", "reach_SF"]
    cmp = sim_stage[cols].merge(hist, on="team", how="left")
    cmp = cmp.rename(columns={"reach_QF": "sim_reach_QF",
                              "reach_SF": "sim_reach_SF"})
    cmp["diff_QF"] = cmp["sim_reach_QF"] - cmp["hist_reach_QF"]
    return cmp.sort_values("sim_reach_QF", ascending=False).reset_index(drop=True)


def main() -> None:
    model = fit_team_model()
    print("Team deep-run model — leave-one-tournament-out AUC:")
    for name, auc in model.cv_auc.items():
        print(f"  {name}: {auc:.3f}")
    pred = score_2026(model)
    print("\nTop 2026 teams by historical-model P(reach QF):")
    print(pred.sort_values("hist_reach_QF", ascending=False).head(12)
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

"""Model B: player goals-per-90 (Golden Boot). PLANS.MD §2.

Poisson GLM for match goals, trained on real Transfermarkt club appearances:
    goals ~ Poisson( minutes/90 * exp(beta . features) )
minutes enter as an exposure offset, so exp(beta.x) is expected goals per 90.

Features are leakage-free, knowable before a match: the player's career club
per-90 rates plus age / market value / position. There is no xG in the new data
(retired the synthetic file), so the model is rate-driven; it shrinks noisy rates
and adds small age / value / position adjustments.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .prep import build_player_rates, load_training_appearances

FEATURES = ["log_goals_rate", "log_assists_rate", "age", "log_market_value",
            "is_forward"]


@dataclass
class GoalsModel:
    result: sm.genmod.generalized_linear_model.GLMResultsWrapper
    features: list[str]
    dispersion: float

    def expected_goals_per90(self, rates: pd.DataFrame) -> np.ndarray:
        X = sm.add_constant(rates[self.features], has_constant="add")
        return self.result.predict(X, offset=np.zeros(len(rates)))


def fit_goals_model() -> tuple[GoalsModel, pd.DataFrame]:
    ap = load_training_appearances()
    X = sm.add_constant(ap[FEATURES], has_constant="add")
    y = ap["goals"].to_numpy(float)
    offset = np.log(ap["minutes_played"].to_numpy(float) / 90.0)
    res = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
    dispersion = res.pearson_chi2 / res.df_resid
    return GoalsModel(res, FEATURES, dispersion), build_player_rates()


def main() -> None:
    model, rates = fit_goals_model()
    print("Poisson goals model fitted on %d club appearances." %
          int(model.result.nobs))
    print("  Pearson chi2/df (dispersion): %.3f" % model.dispersion)
    for name, coef in model.result.params.items():
        print(f"    {name:18s} {coef:+.4f}")

    rates = rates.copy()
    rates["exp_goals_per90"] = model.expected_goals_per90(rates)
    cols = ["player_name", "team_base", "pos", "matched", "minutes_total",
            "goals_per90", "exp_goals_per90"]
    print("\nCHECKPOINT top expected goals-per-90:")
    print(rates.sort_values("exp_goals_per90", ascending=False)[cols].head(12)
          .to_string(index=False))
    print("\n  position mix in top 30:",
          rates.nlargest(30, "exp_goals_per90")["pos"].value_counts().to_dict())


if __name__ == "__main__":
    main()

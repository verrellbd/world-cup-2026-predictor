"""Model A: elo_diff -> (P_home, P_draw, P_away) for knockout pricing. PLANS.MD §2.

The group stage uses the baseline file's probabilities directly (no model). The
knockout matchups are emergent, so we need a *function* of `elo_diff`. We fit a
proportional-odds **ordered logit** (respecting away < draw < home) on the 72
group rows.

Subtlety: the baseline gives probabilities, not discrete outcomes. So instead of
sampling fake labels we fit the ordered-logit parameters by directly minimizing
cross-entropy against the three given probabilities. This is deterministic and
reproduces the baseline probabilities as closely as the model family allows.

Cumulative model with z = beta * elo_diff and cutpoints a1 < a2:
    P(away)         = sigmoid(a1 - z)
    P(away or draw) = sigmoid(a2 - z)
    P(draw)         = sigmoid(a2 - z) - sigmoid(a1 - z)
    P(home)         = 1 - sigmoid(a2 - z)
A larger elo_diff (stronger home side) shifts mass toward home, as it should.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # numerically stable sigmoid

from .prep import load_baseline


@dataclass
class OutcomeModel:
    a1: float
    a2: float
    beta: float

    def predict(self, elo_diff: float | np.ndarray):
        """Return (p_home, p_draw, p_away) for scalar or array elo_diff."""
        z = self.beta * np.asarray(elo_diff, dtype=float)
        c1 = expit(self.a1 - z)        # P(y <= away)
        c2 = expit(self.a2 - z)        # P(y <= draw)
        p_away = c1
        p_draw = c2 - c1
        p_home = 1.0 - c2
        return p_home, p_draw, p_away

    def p_advance(self, elo_diff: float | np.ndarray):
        """Knockouts can't draw: split the draw mass evenly. PLANS §2."""
        p_home, p_draw, _ = self.predict(elo_diff)
        return p_home + 0.5 * p_draw


def _unpack(theta: np.ndarray) -> tuple[float, float, float]:
    # a2 = a1 + softplus(raw) guarantees a1 < a2.
    a1, raw_gap, beta = theta
    gap = np.log1p(np.exp(raw_gap))
    return a1, a1 + gap, beta


def fit_outcome_model(baseline=None, exclude_imputed: bool = True) -> OutcomeModel:
    """Fit the ordered logit on the group rows by cross-entropy.

    By default the 21 imputed placeholder rows (elo_diff=0, flat 0.36/0.28/0.36
    defaults) are excluded — they carry no real Elo signal and would flatten the
    fit. The function is learned from the genuine Elo-vs-probability rows.
    """
    if baseline is None:
        baseline, _ = load_baseline()
    if exclude_imputed:
        imp = set(baseline.attrs.get("imputed_elo_teams", []))
        baseline = baseline[~baseline["home_team"].isin(imp)
                            & ~baseline["away_team"].isin(imp)]
    x = baseline["elo_diff"].to_numpy(float)
    P = baseline[["p_away_win", "p_draw", "p_home_win"]].to_numpy(float)  # ordered

    def nll(theta: np.ndarray) -> float:
        a1, a2, beta = _unpack(theta)
        z = beta * x
        c1 = expit(a1 - z)
        c2 = expit(a2 - z)
        probs = np.column_stack([c1, c2 - c1, 1.0 - c2])
        probs = np.clip(probs, 1e-12, 1.0)
        return -np.sum(P * np.log(probs))

    res = minimize(nll, x0=np.array([-0.8, 0.0, 0.003]), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
    a1, a2, beta = _unpack(res.x)
    return OutcomeModel(a1=a1, a2=a2, beta=beta)


def main() -> None:
    baseline, _ = load_baseline()
    model = fit_outcome_model(baseline)
    print("Fitted ordered logit: a1=%.4f a2=%.4f beta=%.6f" %
          (model.a1, model.a2, model.beta))

    imp = set(baseline.attrs.get("imputed_elo_teams", []))
    real = baseline[~baseline["home_team"].isin(imp)
                    & ~baseline["away_team"].isin(imp)]
    p_home, p_draw, p_away = model.predict(real["elo_diff"].to_numpy(float))
    pred = np.column_stack([p_home, p_draw, p_away])
    true = real[["p_home_win", "p_draw", "p_away_win"]].to_numpy(float)
    mae = np.abs(pred - true).mean()
    maxerr = np.abs(pred - true).max()
    print("CHECKPOINT predicted vs baseline on %d real rows:" % len(real))
    print("  mean abs error: %.4f | max abs error: %.4f" % (mae, maxerr))

    for d in [-300, -150, 0, 150, 300]:
        ph, pd_, pa = model.predict(d)
        print("  elo_diff=%+4d -> home %.3f draw %.3f away %.3f | P(adv)=%.3f"
              % (d, ph, pd_, pa, model.p_advance(d)))


if __name__ == "__main__":
    main()

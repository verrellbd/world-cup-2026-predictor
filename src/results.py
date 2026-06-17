"""Aggregate simulation output into the six final tables. PLANS.MD §5.

Each table is returned as a DataFrame, printed, and saved as a CSV in outputs/.
Champion odds carry a Monte Carlo standard error (sqrt(p(1-p)/N)) so a small
probability isn't mistaken for precision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .prep import build_player_rates
from .simulate import STAGES, SimResults

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"

# Matches played given the furthest stage a team reached (32-team KO => 5 rounds).
MATCHES_BY_STAGE = {"Group": 3, "R32": 4, "R16": 5, "QF": 6,
                    "SF": 7, "Final": 8, "Champion": 8}


def _team_group(res: SimResults) -> dict[str, str]:
    teams = res.setup.teams
    out = {}
    for g, idx in res.setup.groups.items():
        for i in idx:
            out[teams[i]] = g
    return out


def group_advancement(res: SimResults) -> pd.DataFrame:
    teams = res.setup.teams
    df = pd.DataFrame({
        "team": teams,
        "group": [_team_group(res)[t] for t in teams],
        "P_advance": res.advanced / res.n,
        "P_win_group": res.group_winner / res.n,
    })
    return df.sort_values(["group", "P_advance"], ascending=[True, False]) \
             .reset_index(drop=True)


def champion_odds(res: SimResults) -> pd.DataFrame:
    p = res.champion / res.n
    se = np.sqrt(p * (1 - p) / res.n)
    df = pd.DataFrame({"team": res.setup.teams, "P_champion": p,
                       "mc_std_error": se})
    return df[df.P_champion > 0].sort_values("P_champion", ascending=False) \
             .reset_index(drop=True)


def stage_matrix(res: SimResults) -> pd.DataFrame:
    df = pd.DataFrame(res.stage_reached / res.n, columns=STAGES)
    df.insert(0, "team", res.setup.teams)
    # P(reach stage) cumulative is clearer than "furthest" for deep stages:
    reach = res.stage_reached.copy()
    for j in range(len(STAGES) - 2, -1, -1):
        reach[:, j] += reach[:, j + 1]
    cum = pd.DataFrame(reach / res.n, columns=[f"reach_{s}" for s in STAGES])
    cum.insert(0, "team", res.setup.teams)
    return cum.sort_values("reach_Champion", ascending=False).reset_index(drop=True)


def golden_boot(res: SimResults, top: int = 15) -> pd.DataFrame:
    df = pd.DataFrame({
        "player": res.setup.players["player_name"],
        "team": res.setup.players["team"],
        "P_top_scorer": res.boot_leader / res.n,
        "exp_goals": res.boot_goals_sum / res.n,
    })
    return df.sort_values("P_top_scorer", ascending=False).head(top) \
             .reset_index(drop=True)


def _expected_matches(res: SimResults) -> np.ndarray:
    w = np.array([MATCHES_BY_STAGE[s] for s in STAGES])
    return (res.stage_reached @ w) / res.n


def mvp_shortlist(res: SimResults, top: int = 15) -> pd.DataFrame:
    """HEURISTIC, not a model: (exp_goals + exp_assists + value) x team_success.

    One MVP per past tournament is far too few to learn from, so this is a
    transparent composite. `value` is market value (a quality proxy, since the
    new data has no player rating) scaled to be comparable to goals/assists.
    team_success = expected matches played (deeper runs score higher).
    Labelled clearly as a heuristic in the output.
    """
    teams = res.setup.teams
    e_matches = dict(zip(teams, _expected_matches(res)))

    rates = build_player_rates()
    rates = rates[rates["team_base"].isin(set(teams))].copy()
    min_share = np.clip(
        (rates["minutes_total"] / rates["appearances"].replace(0, np.nan))
        / 90, 0, 1).fillna(0.7)
    rates["exp_assists"] = rates["assists_per90"] * min_share \
        * rates["team_base"].map(e_matches)
    # market value scaled to ~0-3 so it's comparable to goals/assists magnitude
    mv = rates["log_market_value"]
    rates["value_score"] = (mv - mv.min()) / (mv.max() - mv.min()) * 3.0

    boot = pd.DataFrame({"player_id": res.setup.players["player_id"],
                         "exp_goals": res.boot_goals_sum / res.n})
    m = rates.merge(boot, on="player_id", how="left")

    success = m["team_base"].map(e_matches)
    success_norm = success / success.max()
    m["mvp_score"] = (m["exp_goals"].fillna(0) + m["exp_assists"].fillna(0)
                      + m["value_score"]) * success_norm
    out = m.sort_values("mvp_score", ascending=False).head(top)
    return out.rename(columns={"team_base": "team"})[
        ["player_name", "team", "exp_goals", "exp_assists", "value_score",
         "mvp_score"]].reset_index(drop=True)


def build_all(res: SimResults, save: bool = True) -> dict[str, pd.DataFrame]:
    tables = {
        "group_advancement": group_advancement(res),
        "champion_odds": champion_odds(res),
        "stage_reached": stage_matrix(res),
        "golden_boot": golden_boot(res),
        "mvp_shortlist": mvp_shortlist(res),
    }
    if save:
        OUTPUTS.mkdir(exist_ok=True)
        for name, df in tables.items():
            df.to_csv(OUTPUTS / f"{name}.csv", index=False)
    return tables


def print_all(tables: dict[str, pd.DataFrame]) -> None:
    fmt = lambda v: f"{v:.3f}"
    print("\n" + "=" * 60 + "\nCHAMPION ODDS (top 12, with MC std error)\n" + "=" * 60)
    print(tables["champion_odds"].head(12).to_string(index=False, float_format=fmt))
    print("\n" + "=" * 60 + "\nGROUP ADVANCEMENT (sample: groups A-B)\n" + "=" * 60)
    ga = tables["group_advancement"]
    print(ga[ga.group.isin(["A", "B"])].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 60 + "\nSTAGE REACHED (top 10)\n" + "=" * 60)
    print(tables["stage_reached"].head(10).to_string(index=False, float_format=fmt))
    print("\n" + "=" * 60 + "\nGOLDEN BOOT (top 15)\n" + "=" * 60)
    print(tables["golden_boot"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 60 + "\nMVP SHORTLIST (HEURISTIC, not a model)\n" + "=" * 60)
    print(tables["mvp_shortlist"].to_string(index=False, float_format=fmt))

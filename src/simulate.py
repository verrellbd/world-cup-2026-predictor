"""Monte Carlo tournament engine. PLANS.MD §4 — the heart of the project.

2026 format: 12 groups of 4 -> top 2 per group (24) + 8 best third-placed = 32
-> R32 -> R16 -> QF -> SF -> Final.

Per simulation:
  GROUP STAGE   sample each of the 72 matches' outcome from the baseline probs;
                sample a scoreline (Poisson in elo_diff) for goal-difference
                tiebreakers; rank groups by (points, GD, GF, Elo).
  KNOCKOUTS     seed the 32 qualifiers by Elo into a standard bracket; each tie
                advances via Model A's p_advance(elo_diff).
  AWARDS        a team that reaches stage r plays a known number of matches. Since
                a sum of per-match Poissons is Poisson, each player's tournament
                goals ~ Poisson(rate_per_match * matches) — one draw per player per
                sim (Golden Boot).

Simplifications (documented in PLANS §7): Elo-seeded bracket instead of the real
group-position mapping; GD tiebreak via a sampled Poisson scoreline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .goals_model import fit_goals_model
from .outcome_model import fit_outcome_model
from .prep import build_player_rates, load_baseline

# Knockout round labels, in order. 32 qualifiers -> 5 rounds.
KO_ROUNDS = ["R32", "R16", "QF", "SF", "Final"]
STAGES = ["Group", *KO_ROUNDS, "Champion"]


# --------------------------------------------------------------------------- #
# Static tournament setup (built once, reused across all sims)
# --------------------------------------------------------------------------- #
@dataclass
class Setup:
    teams: list[str]                 # 48 WC teams, fixed index order
    team_idx: dict[str, int]
    elo: np.ndarray                  # (48,)
    # group match arrays (72,)
    g_home: np.ndarray
    g_away: np.ndarray
    g_cumprob: np.ndarray            # (72,3) cumulative [home, home+draw, 1]
    g_lam_home: np.ndarray
    g_lam_away: np.ndarray
    groups: dict[str, np.ndarray]    # group -> array of 4 team indices
    # awards (Golden Boot)
    player_team_idx: np.ndarray      # (M,)
    player_rate: np.ndarray          # (M,) expected goals per match
    players: pd.DataFrame            # (M,) meta: player_id, player_name, team
    seed_bracket: np.ndarray         # standard seeding permutation for 32

    @property
    def n_teams(self) -> int:
        return len(self.teams)


def _seeding_order(n: int) -> np.ndarray:
    """Standard single-elim seeding so #1 and #2 can only meet in the final."""
    order = [0]
    while len(order) < n:
        m = len(order) * 2
        nxt = []
        for s in order:
            nxt.append(s)
            nxt.append(m - 1 - s)
        order = nxt
    return np.array(order)


def build_setup() -> Setup:
    baseline, elo_map = load_baseline()
    goals_model, rates = fit_goals_model()

    teams = sorted(set(baseline["home_team"]) | set(baseline["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    elo = np.array([elo_map[t] for t in teams], float)

    # group match arrays
    g_home = baseline["home_team"].map(team_idx).to_numpy()
    g_away = baseline["away_team"].map(team_idx).to_numpy()
    p = baseline[["p_home_win", "p_draw", "p_away_win"]].to_numpy(float)
    g_cumprob = np.cumsum(p, axis=1)
    ediff = baseline["elo_diff"].to_numpy(float)
    g_lam_home = np.clip(1.3 + 0.0025 * ediff, 0.2, 4.0)
    g_lam_away = np.clip(1.3 - 0.0025 * ediff, 0.2, 4.0)

    groups = {g: sub_idx for g, sub_idx in (
        (g, pd.unique(pd.concat([grp["home_team"], grp["away_team"]]))
            ) for g, grp in baseline.groupby("group"))}
    groups = {g: np.array([team_idx[t] for t in ts]) for g, ts in groups.items()}

    # ---- awards: attacker goal rates (all 48 teams have rosters now) ----
    rates = rates[rates["team_base"].isin(set(teams))].copy()
    min_share = np.clip(
        (rates["minutes_total"] / rates["appearances"].replace(0, np.nan))
        / 90.0, 0, 1).fillna(0.7)
    rates["rate_per_match"] = goals_model.expected_goals_per90(rates) * min_share
    players = rates[["player_id", "player_name", "team_base"]].rename(
        columns={"team_base": "team"}).reset_index(drop=True)
    player_team_idx = players["team"].map(team_idx).to_numpy()
    player_rate = rates["rate_per_match"].to_numpy()

    return Setup(
        teams=teams, team_idx=team_idx, elo=elo,
        g_home=g_home, g_away=g_away, g_cumprob=g_cumprob,
        g_lam_home=g_lam_home, g_lam_away=g_lam_away, groups=groups,
        player_team_idx=player_team_idx, player_rate=player_rate, players=players,
        seed_bracket=_seeding_order(32),
    )


# --------------------------------------------------------------------------- #
# Results container
# --------------------------------------------------------------------------- #
@dataclass
class SimResults:
    n: int
    setup: Setup
    champion: np.ndarray             # (48,) counts
    advanced: np.ndarray             # (48,) reached knockouts
    group_winner: np.ndarray         # (48,) finished 1st in group
    stage_reached: np.ndarray        # (48, len(STAGES)) counts (furthest)
    boot_leader: np.ndarray          # (M,) times top scorer
    boot_goals_sum: np.ndarray       # (M,) total goals across sims


# --------------------------------------------------------------------------- #
# One simulation's knockout, plus the full Monte Carlo loop
# --------------------------------------------------------------------------- #
def simulate(n_sims: int = 10000, seed: int | None = 42,
             setup: Setup | None = None) -> SimResults:
    if setup is None:
        setup = build_setup()
    rng = np.random.default_rng(seed)
    S = setup
    nT = S.n_teams
    p_adv_model = fit_outcome_model()

    champion = np.zeros(nT)
    advanced = np.zeros(nT)
    group_winner = np.zeros(nT)
    stage_reached = np.zeros((nT, len(STAGES)))
    boot_leader = np.zeros(len(S.players))
    boot_goals_sum = np.zeros(len(S.players))
    stage_col = {s: i for i, s in enumerate(STAGES)}

    nM = len(S.g_home)
    group_keys = list(S.groups.items())

    for _ in range(n_sims):
        # ---------------- GROUP STAGE ----------------
        u = rng.random(nM)
        out = (u[:, None] > S.g_cumprob).sum(axis=1)  # 0 home,1 draw,2 away
        hg = rng.poisson(S.g_lam_home)
        ag = rng.poisson(S.g_lam_away)
        # force scoreline consistent with sampled outcome
        win_h = out == 0
        win_a = out == 2
        draw = out == 1
        hg = np.where(win_h & (hg <= ag), ag + 1, hg)
        ag = np.where(win_a & (ag <= hg), hg + 1, ag)
        ag = np.where(draw, hg, ag)

        pts = np.zeros(nT); gd = np.zeros(nT); gf = np.zeros(nT)
        hp = np.where(win_h, 3, np.where(draw, 1, 0))
        ap = np.where(win_a, 3, np.where(draw, 1, 0))
        np.add.at(pts, S.g_home, hp); np.add.at(pts, S.g_away, ap)
        np.add.at(gd, S.g_home, hg - ag); np.add.at(gd, S.g_away, ag - hg)
        np.add.at(gf, S.g_home, hg); np.add.at(gf, S.g_away, ag)

        # rank within group: key = pts, gd, gf, elo (lexicographic via scaling)
        key = pts * 1e9 + gd * 1e6 + gf * 1e3 + S.elo
        winners = []; runners = []; thirds = []
        for _g, idx in group_keys:
            order = idx[np.argsort(-key[idx])]
            winners.append(order[0]); runners.append(order[1])
            thirds.append(order[2])
        thirds = np.array(thirds)
        best_thirds = thirds[np.argsort(-key[thirds])[:8]]
        qualifiers = np.array(winners + runners + list(best_thirds))
        advanced[qualifiers] += 1
        group_winner[np.array(winners)] += 1

        # ---------------- KNOCKOUTS ----------------
        # seed by Elo (desc) then place into standard bracket order
        seeded = qualifiers[np.argsort(-S.elo[qualifiers])]
        bracket = seeded[S.seed_bracket]
        ko_matches = np.zeros(nT)  # KO matches each team played
        current = bracket
        for rnd in KO_ROUNDS:
            a = current[0::2]; b = current[1::2]
            ko_matches[a] += 1; ko_matches[b] += 1
            ediff = S.elo[a] - S.elo[b]
            p = p_adv_model.p_advance(ediff)
            a_adv = rng.random(len(a)) < p
            winners_r = np.where(a_adv, a, b)
            losers_r = np.where(a_adv, b, a)
            stage_reached[losers_r, stage_col[rnd]] += 1
            current = winners_r
        champ = current[0]
        champion[champ] += 1
        stage_reached[champ, stage_col["Champion"]] += 1

        # teams that didn't qualify reached "Group"
        not_q = np.ones(nT, bool); not_q[qualifiers] = False
        stage_reached[not_q, stage_col["Group"]] += 1

        # ---------------- AWARDS ----------------
        matches = np.full(nT, 3.0) + ko_matches  # total matches per team
        lam = S.player_rate * matches[S.player_team_idx]
        goals = rng.poisson(lam)
        boot_goals_sum += goals
        boot_leader[np.argmax(goals)] += 1

    return SimResults(
        n=n_sims, setup=S, champion=champion, advanced=advanced,
        group_winner=group_winner,
        stage_reached=stage_reached, boot_leader=boot_leader,
        boot_goals_sum=boot_goals_sum)


def main() -> None:
    import time
    n = 3000
    t0 = time.time()
    res = simulate(n_sims=n)
    S = res.setup
    print(f"Ran {n} sims in {time.time()-t0:.1f}s\n")

    champ = pd.Series(res.champion / n, index=S.teams).sort_values(ascending=False)
    print("CHECKPOINT top champion odds:")
    print(champ.head(10).to_string(float_format=lambda v: f"{v:.3f}"))

    boot = pd.DataFrame({
        "player": S.players["player_name"], "team": S.players["team"],
        "P_top_scorer": res.boot_leader / n,
        "exp_goals": res.boot_goals_sum / n,
    }).sort_values("P_top_scorer", ascending=False)
    print("\nCHECKPOINT Golden Boot leaders:")
    print(boot.head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

"""Build the real 2026 roster by joining cabcon squad lists to Transfermarkt.

cabcon SquadLists = who is actually in each of the 48 squads (authoritative).
Transfermarkt appearances = real club track record -> per-90 rate features.

Players are matched by normalized surname + date of birth, then looser passes.
Only Transfermarkt players that actually have appearances count as a usable
match (we need a track record). Unmatched players are exported for manual fill-in.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CABCON = (Path("/home/uceedv1/.cache/kagglehub/datasets/cabcon/"
                "fifa-world-cup-2026-squad-lists-all-48-teams/versions/1/"
                "SquadLists.csv"))
TM_DIR = Path("/home/uceedv1/.cache/kagglehub/datasets/davidcariboo/"
              "player-scores/versions/666")

# cabcon team name -> baseline team name (name variants).
TEAM_NAME_MAP = {
    "Cabo Verde": "Cape_Verde",
    "Côte D'Ivoire": "Côte d’Ivoire",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "USA": "United States",
}

# The 6 cabcon teams with no baseline name are the real teams that filled the
# 6 playoff slots. The exact draw assignment isn't modelled, so this is an
# assumed mapping (European -> UEFA slots, others -> intercontinental slots) so
# every baseline team gets a roster. Documented as a simplification.
PLAYOFF_SLOT_MAP = {
    "Bosnia And Herzegovina": "UEFA_Playoff_A",
    "Czechia": "UEFA_Playoff_B",
    "Sweden": "UEFA_Playoff_C",
    "Türkiye": "UEFA_Playoff_D",
    "Congo DR": "Interconf_Playoff_1",
    "Iraq": "Interconf_Playoff_2",
}

TODAY = pd.Timestamp("2026-06-15")
GOALS90_CAP = 1.2  # cap fallback international rate to a sane max


def norm(s) -> str:
    if pd.isna(s):
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def _tokens(*vals) -> set[str]:
    """Normalized name tokens (>=3 chars) across several name fields."""
    out: set[str] = set()
    for v in vals:
        if pd.isna(v):
            continue
        for w in str(v).split():
            t = norm(w)
            if len(t) >= 3:
                out.add(t)
    return out


def load_squads() -> pd.DataFrame:
    sq = pd.read_csv(CABCON)
    sq["team_base"] = sq["Team"].replace(TEAM_NAME_MAP)
    sq["dob"] = pd.to_datetime(sq["DOB"], format="%d/%m/%Y",
                               errors="coerce").dt.strftime("%Y-%m-%d")
    sq["fn"] = sq["First Name(s)"].map(norm)
    # popular surname (shirt name) is what Transfermarkt usually uses
    sq["shirt"] = sq["Name on Shirt"].map(norm)
    sq["tokens"] = [_tokens(a, b, c, d) for a, b, c, d in zip(
        sq["Name on Shirt"], sq["Player Name"],
        sq["First Name(s)"], sq["Last Name(s)"])]
    sq["squad_idx"] = range(len(sq))
    return sq


def load_tm() -> pd.DataFrame:
    tm = pd.read_csv(TM_DIR / "players.csv")
    ap = pd.read_csv(TM_DIR / "appearances.csv",
                     usecols=["player_id", "minutes_played", "goals", "assists"])
    counts = ap.groupby("player_id").agg(
        tm_apps=("player_id", "size"),
        tm_minutes=("minutes_played", "sum"),
        tm_goals=("goals", "sum"),
        tm_assists=("assists", "sum"),
    )
    tm = tm.merge(counts, on="player_id", how="inner")  # only players w/ apps
    tm["dob"] = pd.to_datetime(tm["date_of_birth"],
                               errors="coerce").dt.strftime("%Y-%m-%d")
    tm["shirt"] = tm["last_name"].map(norm)
    tm["fn"] = tm["first_name"].map(norm)
    tm["tokens"] = [_tokens(a, b, c) for a, b, c in zip(
        tm["name"], tm["first_name"], tm["last_name"])]
    return tm


def _pick(cands: list[dict]) -> dict:
    """Among token-overlapping candidates, take the most-played footballer."""
    return max(cands, key=lambda c: c["tm_apps"])


def match_roster() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (matched, unmatched) squad rows.

    Pass 1: same DOB + >=1 shared name token (strong; DOB is near-unique).
    Pass 2: shared shirt-surname token + shared first-name token (no DOB needed).
    """
    sq = load_squads()
    tm = load_tm()
    tm_recs = tm.to_dict("records")

    by_dob: dict[str, list[dict]] = {}
    by_shirt: dict[str, list[dict]] = {}
    for rec in tm_recs:
        if isinstance(rec["dob"], str):
            by_dob.setdefault(rec["dob"], []).append(rec)
        if rec["shirt"]:
            by_shirt.setdefault(rec["shirt"], []).append(rec)

    rows = []
    for r in sq.to_dict("records"):
        toks = r["tokens"]
        cand = None
        if isinstance(r["dob"], str):                               # pass 1
            hits = [c for c in by_dob.get(r["dob"], []) if c["tokens"] & toks]
            if hits:
                cand = _pick(hits)
        if cand is None and r["shirt"]:                             # pass 2
            hits = [c for c in by_shirt.get(r["shirt"], [])
                    if r["fn"] and r["fn"] in c["tokens"]]
            if hits:
                cand = _pick(hits)
        if cand is not None:
            rows.append({"squad_idx": r["squad_idx"],
                         "tm_player_id": int(cand["player_id"]),
                         "tm_apps": int(cand["tm_apps"]),
                         "tm_minutes": float(cand["tm_minutes"]),
                         "tm_goals": float(cand["tm_goals"]),
                         "tm_assists": float(cand["tm_assists"]),
                         "tm_market_value": cand["market_value_in_eur"]})
    matched_map = pd.DataFrame(rows)
    matched = sq.merge(matched_map, on="squad_idx", how="inner")
    unmatched = sq[~sq["squad_idx"].isin(matched["squad_idx"])].copy()
    return matched, unmatched


def build_full_roster() -> pd.DataFrame:
    """All 1248 squad players with rate features.

    Matched players  -> real per-90 club rates from Transfermarkt appearances.
    Unmatched players -> fallback: international goals/caps (real, from the squad
    list) for the scoring rate; position-median for assists.
    """
    sq = load_squads()
    matched, unmatched = match_roster()

    def base_team(t):
        return PLAYOFF_SLOT_MAP.get(t, TEAM_NAME_MAP.get(t, t))

    sq["team_base"] = sq["Team"].map(base_team)
    sq["age"] = (TODAY - pd.to_datetime(sq["DOB"], format="%d/%m/%Y",
                                        errors="coerce")).dt.days / 365.25
    sq["pos"] = sq["Position"]
    sq = sq.rename(columns={"Player Name": "player_name", "Caps": "caps",
                            "Goals": "int_goals"})

    m = matched.set_index("squad_idx")
    rows = []
    for r in sq.to_dict("records"):
        i = r["squad_idx"]
        if i in m.index:
            mm = m.loc[i]
            # raw goal/assist counts and exposure (in 90s) from club career
            rows.append({"tm_player_id": int(mm["tm_player_id"]),
                         "g_total": float(mm["tm_goals"]),
                         "a_total": float(mm["tm_assists"]),
                         "exp90": float(mm["tm_minutes"]) / 90.0,
                         "minutes_total": float(mm["tm_minutes"]),
                         "appearances": mm["tm_apps"],
                         "market_value": mm["tm_market_value"],
                         "matched": True})
        else:
            # fallback exposure: international goals over caps (~one 90 per cap)
            caps = float(r["caps"] or 0)
            rows.append({"tm_player_id": None,
                         "g_total": float(r["int_goals"] or 0),
                         "a_total": np.nan,        # no intl assist data
                         "exp90": caps,
                         "minutes_total": caps * 75.0,
                         "appearances": r["caps"], "market_value": None,
                         "matched": False})
    feat = pd.DataFrame(rows, index=sq.index)
    out = pd.concat([sq[["team_base", "player_name", "pos", "age",
                         "caps", "int_goals"]], feat], axis=1)

    # Empirical-Bayes shrinkage toward a position prior, weight K (~matches).
    # Pulls tiny-sample rates (e.g. 1 goal in 30 mins) back to a sane value.
    K = 8.0
    well = out[out.matched & (out.minutes_total >= 2000)]
    prior_g = (well.groupby("pos")["g_total"].sum()
               / well.groupby("pos")["exp90"].sum())
    prior_a = (well.groupby("pos")["a_total"].sum()
               / well.groupby("pos")["exp90"].sum())
    pg = out["pos"].map(prior_g)
    pa = out["pos"].map(prior_a)
    out["goals_per90"] = (out["g_total"] + pg * K) / (out["exp90"] + K)
    a_total = out["a_total"].fillna(pa * out["exp90"])  # unmatched -> prior
    out["assists_per90"] = (a_total + pa * K) / (out["exp90"] + K)
    out["player_id"] = range(len(out))
    return out


def main() -> None:
    matched, unmatched = match_roster()
    total = len(matched) + len(unmatched)
    print(f"Roster join: {len(matched)}/{total} matched "
          f"({len(matched)/total*100:.0f}%), {len(unmatched)} unmatched\n")

    by_team = (pd.concat([matched.assign(m=1), unmatched.assign(m=0)])
               .groupby("team_base")["m"].agg(["sum", "count"]))
    by_team["pct"] = (by_team["sum"] / by_team["count"] * 100).round(0)
    print("Worst-covered teams:")
    print(by_team.sort_values("pct").head(10).to_string())

    # persist the matched mapping for prep.py / reproducibility
    matched[["squad_idx", "Team", "team_base", "Player Name", "Position",
             "tm_player_id", "tm_apps", "tm_minutes", "tm_goals",
             "tm_assists", "tm_market_value"]].to_csv(
        ROOT / "data" / "roster_tm_map.csv", index=False)

    # export clean Path-A list. Auto-suggestion found 0 reliable (shirt+DOB)
    # matches, so we leave tm_player_id blank rather than inject wrong guesses.
    # Priority: FW/MF drive the Golden Boot; DF/GK can use the fallback rate.
    out = unmatched[["Team", "team_base", "Position", "Player Name",
                     "First Name(s)", "Last Name(s)", "DOB", "Club",
                     "Caps", "Goals"]].copy()
    out["priority"] = out["Position"].map(
        {"FW": "HIGH", "MF": "HIGH"}).fillna("low")
    # columns to fill: club stats over the last 2 seasons (2023/24 + 2024/25)
    out["recent_minutes"] = ""      # required
    out["recent_goals"] = ""        # required
    out["recent_assists"] = ""      # required
    out["recent_appearances"] = ""  # optional
    out["market_value_eur"] = ""    # optional
    out = out.sort_values(["priority", "team_base", "Position"],
                          ascending=[True, True, True])
    dest = ROOT / "outputs" / "unmatched_players.csv"
    out.to_csv(dest, index=False)
    print(f"\nUnmatched by position: "
          f"{unmatched['Position'].value_counts().to_dict()}")
    print(f"HIGH priority (FW/MF): {(out.priority=='HIGH').sum()} | "
          f"low (DF/GK): {(out.priority=='low').sum()}")
    print(f"Wrote {len(out)} unmatched players -> {dest}")


if __name__ == "__main__":
    main()

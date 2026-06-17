"""End-to-end pipeline: prep -> models -> simulate -> results. See PLANS.MD.

Usage:
    python main.py            # full run, N=50,000 sims
    python main.py 10000      # custom sim count
"""
import sys
import time

from src.results import OUTPUTS, build_all, print_all
from src.simulate import build_setup, simulate
from src.team_model import compare_with_sim, fit_team_model


def main(n_sims: int = 50_000) -> None:
    t0 = time.time()
    print(f"World Cup 2026 prediction pipeline | N={n_sims:,} sims")

    print("\n[1/3] Building setup (clean data + fit models A/B/C)...")
    setup = build_setup()

    print("[2/3] Running Monte Carlo simulation...")
    res = simulate(n_sims=n_sims, setup=setup)

    print("[3/3] Aggregating results + saving CSVs...")
    tables = build_all(res, save=True)
    print_all(tables)

    # Independent validation cross-check (historical team-level model).
    print("\n[+] Validation cross-check vs independent historical model...")
    tm = fit_team_model()
    cmp = compare_with_sim(tables["stage_reached"], tm)
    cmp.to_csv(OUTPUTS / "validation_team_vs_sim.csv", index=False)
    print("    Historical model leave-one-tournament-out AUC: "
          + ", ".join(f"{k} {v:.3f}" for k, v in tm.cv_auc.items()))
    print("    SIM reach-QF vs HISTORICAL reach-QF (top 12):")
    print(cmp.head(12).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("    Note: historical model over-rates the 3 hosts (Canada/Mexico/USA)"
          " via is_host; it is a cross-check, not blended into the sim.")

    print(f"\nDone in {time.time() - t0:.1f}s. CSVs saved to {OUTPUTS}/")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    main(n)

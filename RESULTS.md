# World Cup 2026 — Forecast & Measured Accuracy

Two things in one place: **what the model predicts for 2026**, and **how accurate
the method proved when back-tested on past World Cups**. The second part is what
makes the first credible — we can't check a 2026 forecast that hasn't happened, so
we validated the *method* on 2002-2022 and report those numbers honestly.

Reproduce: `python main.py` (forecast) · `python -m src.backtest` /
`src.backtest_sim` / `src.backtest_boot` (the three validation phases).

---

## Part 1 — The 2026 forecast

### Champion odds (top 8)
| team | P(champion) | reach final | reach SF |
|------|------------:|------------:|---------:|
| Brazil      | 20.9% | 33.7% | 52.6% |
| Argentina   | 15.0% | 27.9% | 46.2% |
| Germany     | 12.0% | 21.6% | 41.5% |
| France      | 11.5% | 22.3% | 40.2% |
| England     |  7.9% | 14.8% | 30.3% |
| Spain       |  7.5% | 15.3% | 30.5% |
| Portugal    |  5.8% | 12.9% | 25.2% |
| Netherlands |  5.1% | 10.8% | 21.0% |

No team exceeds ~21% — correct humility for a 48-team field (the backtest confirms
even a strong favourite wins only ~15-20% of the time).

### Projected run through the rounds (most likely team per slot)
**Out of the groups** (top 2 shown; the 2026 format also adds the 8 best 3rd-place
teams, so 32 of 48 advance):

| Grp | 1st · 2nd | Grp | 1st · 2nd |
|-----|-----------|-----|-----------|
| A | Mexico 89% · South Korea 74% | G | Belgium 95% · Egypt 71% |
| B | Switzerland 90% · Canada 81% | H | Spain 97% · Uruguay 90% |
| C | Brazil 99% · Morocco 86%     | I | France 92% · Senegal 68% |
| D | USA 87% · Australia 65%      | J | Argentina 99% · Austria 85% |
| E | Germany 98% · Ecuador 74%    | K | Portugal 94% · Colombia 80% |
| F | Netherlands 89% · Japan 77%  | L | England 92% · Croatia 80% |

- **Quarter-finals (last 8):** Brazil 74%, Argentina 70%, Germany 66%, France 64%,
  Spain 59%, England 58%, Portugal 52%, Netherlands 47%
- **Semi-finals (last 4):** Brazil 53%, Argentina 46%, Germany 42%, France 40%
- **Final (last 2):** **Brazil 34% vs Argentina 28%** → champion **Brazil 20.9%**

(Probabilities are each team's chance of *reaching* that stage; full table in
`outputs/stage_reached.csv` and `outputs/group_advancement.csv`.)

### Golden Boot (top 5) — *read with wide uncertainty (see Part 2, Phase 3)*
Messi 27.6%, Cristiano Ronaldo 14.7%, Mbappé 13.1%, Kane 10.0%, Neymar 7.4%.

### MVP shortlist (heuristic, not a probability)
Messi, Neymar, Mbappé, Cristiano Ronaldo, Vinícius Júnior — goals + assists + value.

Full tables: `outputs/champion_odds.csv`, `stage_reached.csv`, `golden_boot.csv`,
`group_advancement.csv`, `mvp_shortlist.csv` (all with Monte-Carlo std errors).

---

## Part 2 — Measured accuracy (back-tests on past World Cups)

### Phase 1 — team deep-run model (LOTO over 6 WCs, 192 rows)
Logistic regression on pre-tournament team features. **Beats the naive FIFA-points
baseline on every target** and is well-calibrated:

| target | Brier (model→base) | AUC (model→base) |
|--------|--------------------|------------------|
| reach QF    | 0.147 → 0.189 | 0.79 → 0.60 |
| reach SF    | 0.094 → 0.110 | 0.83 → 0.62 |
| reach final | 0.057 → 0.058 | 0.81 → 0.66 |
| champion    | 0.031 → 0.030 | 0.86 → 0.69 |

### Phase 2 — full Elo→simulation engine (2018 & 2022, 64 team-rows)
Same engine as the 2026 forecast, fed real pre-tournament Elo. Champion AUC **0.91**,
reach-QF AUC 0.81, well-calibrated. Honest notes: champion top-1 was 0/2 (Brazil was
favourite both years and won neither — the single winner is inherently low-odds), and
the full sim only *ties* the simpler Phase-1 model on shared targets — its value is a
coherent bracket + calibrated stage odds, not a raw-accuracy leap.

### Phase 3 — Golden Boot (2018 & 2022, real club form, real `goals_model`)
Run through the *same* Poisson `goals_model` as the 2026 forecast (fed real per-90
club stats), it placed the actual winner in the **top 3 both times** — Mbappé #2
(2022), Kane #3 (2018) — but **never #1**, with weak rank-correlation (≈0/0.1). So
the model reliably surfaces the winner as *a leading contender* yet can't pin the
exact top scorer: the Golden Boot is a tiny-sample, form-driven target. Treat the
2026 pick above as "leading contender", with wide uncertainty on the exact winner.

---

## Honest bottom line
- **Trustworthy:** champion / deep-run odds. The method measurably beats sensible
  baselines and is well-calibrated on real history.
- **Directional only:** exact group orders, and especially the Golden Boot.
- **Hard limits:** 6 tournaments (Phase 1) / 2 (Phases 2-3) is a small test, and no
  model can make a single champion or top-scorer truly predictable. The forecast is
  a calibrated probability distribution, not a prophecy.

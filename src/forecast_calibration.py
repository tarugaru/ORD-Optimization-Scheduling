"""How reliable is the "plan a future day" forecast? Score it on every forward-in-time test day.

For each test day (March and August, 62 days) the planner sees only the day's schedule and the earlier months, builds the plan,
forecasts the net gain from every unseen earlier day's delay pattern, and the day's REAL gain is computed afterwards. Two forecasts
per day: with no weather information (all earlier days) and with the day's weather regime known in advance (earlier days of that
regime, if at least MIN_REGIME of them are unseen, else the same as the first).

Needs: python src/build_chrono_split.py first. Writes backtest/chrono/reports/forecast_calibration.csv.
Run from the repo root:  python src/forecast_calibration.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import day_viewer as DV  # noqa: E402
import forecast as FC  # noqa: E402

BUDGET, K, SEED, MIN_REGIME = 2.0, 30, 0, 5
OUT = ROOT / "backtest" / "chrono" / "reports" / "forecast_calibration.csv"


def main():
    problem = FC.chrono_problem()
    if problem:
        sys.exit(f"cannot run: {problem}")
    ctx = DV.load_context(str(FC.CHRONO))
    days = FC.chrono_days()
    rows = []
    for lam in (0.5, 1.0):
        for _, d in days[days["split"] == "test"].sort_values("date").iterrows():
            r = FC.forecast(ctx, d["date"], BUDGET, 0.5, K, SEED)        # plans are always built for lam 0.5
            a = r["actual"]
            real = FC._gain(a["saved"], a["planned"], a["base"], lam)
            s_all = FC.summarize(r["draws"], lam)
            n_reg = int((r["draws"]["regime"] == d["regime"]).sum())
            s_reg = FC.summarize(r["draws"], lam, d["regime"]) if n_reg >= MIN_REGIME else s_all
            rows.append(dict(score_lam=lam, plan_day=str(d["date"].date()), season=d["season"], regime=d["regime"], n_draws=s_all["n"],
                             p10=s_all["p10"], p50=s_all["p50"], p90=s_all["p90"], p_loss=s_all["p_loss"],
                             n_regime_draws=n_reg, p10_reg=s_reg["p10"], p50_reg=s_reg["p50"], p90_reg=s_reg["p90"],
                             realized=real, base_delay=a["base"]))
            print(f"lam {lam} {d['date'].date()} {d['regime']:<18} forecast {s_all['p10']:.2f}/{s_all['p50']:.2f}/{s_all['p90']:.2f}  "
                  f"with regime {s_reg['p10']:.2f}/{s_reg['p50']:.2f}/{s_reg['p90']:.2f}  real {real:.2f}", flush=True)
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print("\nwrote", OUT)
    for lam, g in df.groupby("score_lam"):
        inside = ((g.realized >= g.p10) & (g.realized <= g.p90)).mean()
        inside_r = ((g.realized >= g.p10_reg) & (g.realized <= g.p90_reg)).mean()
        print(f"lam {lam}: realized inside the 80% band: {100 * inside:.0f}% (no weather info), {100 * inside_r:.0f}% (regime known); "
              f"mean |median - realized|: {np.abs(g.p50 - g.realized).mean():.2f} / {np.abs(g.p50_reg - g.realized).mean():.2f} points; "
              f"realized below the median on {100 * (g.realized < g.p50).mean():.0f}% of days")


if __name__ == "__main__":
    main()

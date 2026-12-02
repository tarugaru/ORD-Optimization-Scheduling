"""Plan a "future" day and forecast how the plan would perform, without using that day's realized delays.

Pretend it is the evening before. The planner sees only (a) the day's published schedule and aircraft rotations and (b) the
EARLIER months of data (the chronological split built by src/build_chrono_split.py: Jan-Feb for March, Jun-Jul for August).
It builds the plan exactly as the model does (3 sampled training days per regime), then scores that plan under every unseen
earlier-month day's delay and weather pattern, which gives a distribution of outcomes instead of one number. The day's real
outcome is computed separately so it can be revealed afterwards and checked against the forecast.

Approximations to keep in mind: the day's schedule and rotations are taken from the realized data (a real planner would know
planned rotations only approximately, and flights that later cancel), and another day's delays are mapped onto this schedule by
carrier, flight number and origin (else carrier, origin and hour; else origin and hour), as in the model.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
CHRONO = ROOT / "backtest" / "chrono"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP))
import day_viewer as DV  # noqa: E402

W_STEP, QW = 5, 5


def chrono_problem():
    """None if the forward-in-time inputs and the flight data are available, else a short explanation."""
    if not (CHRONO / "data" / "processed" / "day_index.csv").exists():
        return "the forward-in-time inputs are missing. Run `python src/build_chrono_split.py`."
    link = CHRONO / "data" / "processed" / "ord_chains.parquet"
    if not link.exists():
        return "backtest/chrono/data/processed/ord_chains.parquet (a link to the real file) is missing. Re-run `python src/build_chrono_split.py`."
    return DV.data_problem()


def chrono_days():
    d = pd.read_csv(CHRONO / "data" / "processed" / "day_index.csv", parse_dates=["FlightDate"]).rename(columns={"FlightDate": "date"})
    return d


def _gain(saved, planned, base, lam):
    return 100.0 * (saved - lam * planned) / base


def forecast(ctx, day, budget, plan_lam, k=30, seed=0, n_per=3):
    """Plan `day` from earlier-month scenarios only; score the plan on every unseen earlier day and on the day itself."""
    from ord_model import Scenarios, solve
    rx = ctx["rx"]
    day = pd.Timestamp(day)
    di, info = ctx["day_index"], ctx["info"]
    assert info.loc[day, "split"] == "test", "forecast days must be later than all training days"
    plan, inst = rx.plan_instance(ctx["legs"], day)
    season, regime = info.loc[day, "season"], info.loc[day, "regime"]
    nJ = int(inst.is_ord_dep.sum())
    rng = np.random.default_rng(seed)

    # the plan: same construction as the model (3 sampled training days per regime)
    sdays, sw = rx.pick_scenarios(di, ctx["weights"], season, n_per, rng)
    assert all(info.loc[d, "split"] == "train" for d in sdays)
    E = np.zeros((len(sdays), len(plan)))
    G = np.zeros_like(E)
    CAP = np.zeros((len(sdays), 24))
    for i, sd in enumerate(sdays):
        E[i], G[i] = rx.scenario_values(plan, ctx["legs_by_day"], sd)
        CAP[i] = ctx["cap_by_day"].get(sd, np.full(24, 80.0))
    r = solve(inst, Scenarios(p=sw, e=E, g=G, cap_hr=CAP), k=k, W=W_STEP, QW=QW, B=budget * nJ, lam=plan_lam)
    if not r["success"]:
        raise RuntimeError(f"the solver did not finish: {r['message']}")
    shifts = rx.snap(r["s"], W_STEP, k)
    J = r["J"]
    s_leg = np.zeros(len(plan))
    s_leg[J] = shifts
    planned = float(np.abs(shifts).sum())

    # the forecast: every unseen training-day pattern of the same season (the planning days are excluded); each draw keeps its
    # weather regime so a weather outlook can be applied afterwards (see summarize) without re-solving
    tr = di[(di["split"] == "train") & (di["season"] == season) & (~di["date"].isin(sdays))]
    rows = []
    for _, d in tr.iterrows():
        sd = pd.Timestamp(d["date"])
        e, g = rx.scenario_values(plan, ctx["legs_by_day"], sd)
        cap = ctx["cap_by_day"].get(sd, np.full(24, 80.0))
        fb = DV.forward_pass(inst, e, g, cap, np.zeros(len(plan)), k)
        fp = DV.forward_pass(inst, e, g, cap, s_leg, k)
        rows.append(dict(day=sd, regime=d["regime"], base=fb["total"], saved=fb["total"] - fp["total"], planned=planned))
    draws = pd.DataFrame(rows)

    # what actually happened (kept separate so the app can hide it until asked)
    e_r, g_r = plan["e"].to_numpy(), plan["g"].to_numpy()
    cap_r = ctx["cap_by_day"].get(day, np.full(24, 80.0))
    fb = DV.forward_pass(inst, e_r, g_r, cap_r, np.zeros(len(plan)), k)
    fp = DV.forward_pass(inst, e_r, g_r, cap_r, s_leg, k)
    actual = dict(base=fb["total"], saved=fb["total"] - fp["total"], planned=planned)

    f = plan.iloc[J][["carrier", "flightnum", "origin", "dest", "t"]].copy()
    f["shift_min"] = shifts
    return dict(flights=f, draws=draws, actual=actual,
                meta=dict(day=str(day.date()), season=season, regime=regime, n_departures=nJ, n_plan_days=len(sdays),
                          plan_days=[str(d.date()) for d in sdays], n_draws=len(draws), train_start=str(tr["date"].min().date()) if len(tr) else "",
                          train_end=str(tr["date"].max().date()) if len(tr) else ""))


@st.cache_data(show_spinner="Planning this day and simulating the outcomes (a few seconds)...")
def forecast_cached(day, budget, plan_lam, k, seed):
    return forecast(DV.load_context(str(CHRONO)), day, budget, plan_lam, k, seed)


def summarize(draws, lam, outlook=None):
    """Percentiles and the chance of losing money, from the simulated outcomes; outlook restricts them to one weather regime."""
    if outlook:
        draws = draws[draws["regime"] == outlook]
    if len(draws) == 0:
        return dict(gain=np.array([]), p10=np.nan, p50=np.nan, p90=np.nan, mean=np.nan, p_loss=np.nan, n=0)
    g = _gain(draws["saved"], draws["planned"], draws["base"], lam)
    p10, p50, p90 = np.percentile(g, [10, 50, 90])
    return dict(gain=g.to_numpy(), p10=p10, p50=p50, p90=p90, mean=float(g.mean()), p_loss=float((g < 0).mean()), n=len(g))

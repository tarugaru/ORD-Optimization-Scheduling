"""S2 gate test: does the retiming LP find gains on a few plan days?

Run from anywhere:   python src/gate_test.py            (auto-picks plan days)
                     python src/gate_test.py --plan-days 2026-03-06 2026-01-30
Reads data/processed/ord_chains.parquet and data/processed/ord_flights_wx.parquet
(built by src/build_ord_data.py and src/build_weather_join.py).

How to read the result: the model trades planned shift minutes for unplanned delay minutes.
It only "wins" if a planned minute is cheaper than an unplanned one (lam < 1). The gate
asks: at lam = 0.5, does the weighted objective improve on at least half of the plan days?
This is in-sample on training days; the held-out evaluation comes later.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ord_model import Instance, Scenarios, solve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---- column names in ord_chains.parquet (edit here if your names differ) -----------------
COL = dict(date="FlightDate", tail="Tail_Number", carrier="Carrier", flightnum="FlightNum",
           origin="Origin", dest="Dest", crsdep="CRSDepTime", depdelay="DepDelay",
           arrdelay="ArrDelay", taxiout="TaxiOut", chain="chain_id", leg="leg_idx",
           touches="touches_ord", turn="sched_turn", valid="valid_turn")
# optional: if "status" is missing it is derived from Cancelled / Diverted
OPTIONAL = dict(deptime="DepTime", status="status", cancelled="Cancelled", diverted="Diverted")
WX_COL = dict(date="FlightDate", regime="wx_regime_day")
DEFAULT_MIN_TURN = 25.0


def _regime_by_day(root):
    """Weather regime per day. Tries ord_flights_wx, then ord_weather_hourly; falls back to 'calm' with a warning."""
    for name in ["ord_flights_wx.parquet", "ord_weather_hourly.parquet"]:
        p = os.path.join(root, "data", "processed", name)
        if not os.path.exists(p):
            continue
        w = pd.read_parquet(p)
        rc = WX_COL["regime"] if WX_COL["regime"] in w.columns else next(
            (c for c in w.columns if "regime" in c.lower() and "day" in c.lower()), None)
        dc = next((c for c in [WX_COL["date"], "wx_hour", "wx_date", "date"] if c in w.columns), None)
        if dc is None:
            dc = next((c for c in w.columns if str(w[c].dtype).startswith("datetime")), None)
        if rc is None or dc is None:
            continue
        w = w[[dc, rc]].dropna()
        w["date"] = pd.to_datetime(w[dc]).dt.normalize()
        print(f"Weather regimes from {name} (columns {dc}, {rc})")
        return w.groupby("date")[rc].first()
    print("WARNING: no weather regime column found; treating every day as 'calm'. Capacity will be one value for all days.")
    return pd.Series(dtype=object)


def load(root):
    p = os.path.join(root, "data", "processed", "ord_chains.parquet")
    df = pd.read_parquet(p)
    missing = [v for v in COL.values() if v not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in ord_chains.parquet: {missing}\nAvailable: {list(df.columns)}\n"
                       f"Edit the COL dict at the top of src/gate_test.py.")
    df = df.rename(columns={v: k for k, v in COL.items()})
    for k, v in OPTIONAL.items():
        if v in df.columns and k not in df.columns:
            df = df.rename(columns={v: k})
    if "status" not in df.columns:
        canc = df["cancelled"].fillna(0).astype(float).eq(1) if "cancelled" in df.columns else pd.Series(False, index=df.index)
        div = df["diverted"].fillna(0).astype(float).eq(1) if "diverted" in df.columns else pd.Series(False, index=df.index)
        df["status"] = np.where(canc, "cancelled", np.where(div, "diverted", "operated"))
    df["touches"] = df["touches"].fillna(False).astype(bool)
    df["valid"] = df["valid"].fillna(False).astype(bool)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    regime = _regime_by_day(root)
    print(f"Loaded {len(df):,} legs, {df['date'].nunique()} days, {df['chain'].nunique():,} aircraft-day chains.")
    return df, regime


def prep_legs(df, min_turn=DEFAULT_MIN_TURN, nominal_taxiout=None):
    """Sort chains, find previous legs, compute own delay e and en-route delta g for every leg."""
    df = df.sort_values(["chain", "leg"]).reset_index(drop=True)
    same = df["chain"].eq(df["chain"].shift())
    valid = same & df["valid"]
    df["prev"] = np.where(valid, np.arange(len(df)) - 1, -1)
    df["m"] = min_turn
    df["operated"] = df["status"].astype(str).eq("operated")
    prev_arr = df["arrdelay"].shift()
    pa = np.where(valid & df["operated"].shift(fill_value=False), prev_arr, 0.0)
    propagated = np.maximum(0.0, np.nan_to_num(pa) - (df["turn"].fillna(0).to_numpy() - min_turn))
    dd = df["depdelay"].fillna(0).to_numpy()
    df["e"] = np.where(df["operated"], np.maximum(0.0, dd - propagated), 0.0)
    g = (df["arrdelay"].fillna(0) - df["depdelay"].fillna(0)).to_numpy()
    is_ord_dep = (df["origin"] == "ORD").to_numpy()
    if nominal_taxiout is None:
        nominal_taxiout = float(df.loc[is_ord_dep & df["operated"], "taxiout"].median())
    excess = np.maximum(0.0, df["taxiout"].fillna(nominal_taxiout).to_numpy() - nominal_taxiout)
    g = np.where(is_ord_dep, g - excess, g)
    df["g"] = np.where(df["operated"], g, 0.0)
    h = df["crsdep"].fillna(0).astype(int)
    df["t"] = (h // 100) * 60 + (h % 100)
    df["hour"] = df["t"] // 60
    df["is_ord_dep"] = is_ord_dep
    return df


def capacity_by_regime(df, regime, hours=(7, 21), pct=90, floor=20.0):
    d = df[df["is_ord_dep"] & df["operated"]]
    if "deptime" in d.columns and d["deptime"].notna().any():
        hh = (d["deptime"].fillna(0).astype(int) // 100)
    else:
        hh = d["hour"]
    cnt = d.assign(h=hh).groupby(["date", "h"]).size().rename("n").reset_index()
    cnt = cnt[(cnt["h"] >= hours[0]) & (cnt["h"] <= hours[1])]
    cnt["regime"] = cnt["date"].map(regime).fillna("calm")
    cap = cnt.groupby("regime")["n"].quantile(pct / 100.0).clip(lower=floor)
    overall = float(max(cnt["n"].quantile(pct / 100.0), floor))
    return cap.to_dict(), overall


def plan_instance(df, day):
    d = df[df["date"] == day]
    ord_chains = d.loc[d["touches"], "chain"].unique()
    d = d[d["chain"].isin(ord_chains) & d["status"].astype(str).isin(["operated", "diverted"])].copy()
    d = d.sort_values(["chain", "leg"]).reset_index(drop=True)
    same = d["chain"].eq(d["chain"].shift())
    valid = same & d["valid"]
    d["prev"] = np.where(valid, np.arange(len(d)) - 1, -1)
    t = np.where(d["is_ord_dep"], d["t"], np.nan).astype(float)
    inst = Instance(t=t, prev=d["prev"].to_numpy(), turn=np.where(d["prev"] >= 0, d["turn"], np.nan).astype(float),
                    m=d["m"].to_numpy(dtype=float), is_ord_dep=d["is_ord_dep"].to_numpy(),
                    carrier=d["carrier"].astype(str).to_numpy())
    return d, inst


def scenario_values(plan, legs, day):
    """e and g for plan-day legs, taken from one scenario day (matching rule in the spec)."""
    s = legs[(legs["date"] == day) & legs["operated"]]
    out = plan[["carrier", "flightnum", "origin", "hour"]].copy()
    k1 = s.groupby(["carrier", "flightnum", "origin"])[["e", "g"]].first().reset_index()
    k2 = s.groupby(["carrier", "origin", "hour"])[["e", "g"]].mean().reset_index().rename(columns={"e": "e2", "g": "g2"})
    k3 = s.groupby(["origin", "hour"])[["e", "g"]].mean().reset_index().rename(columns={"e": "e3", "g": "g3"})
    out = out.merge(k1, on=["carrier", "flightnum", "origin"], how="left")
    out = out.merge(k2, on=["carrier", "origin", "hour"], how="left")
    out = out.merge(k3, on=["origin", "hour"], how="left")
    e = out["e"].fillna(out["e2"]).fillna(out["e3"]).fillna(0.0).to_numpy()
    g = out["g"].fillna(out["g2"]).fillna(out["g3"]).fillna(0.0).to_numpy()
    return np.maximum(e, 0.0), g


def pick_plan_days(df, regime, n=5, seed=0):
    days = df[df["is_ord_dep"] & df["operated"]].groupby("date").size()
    days = days[days >= 0.7 * days.median()].index
    rng = np.random.default_rng(seed)
    chosen = []
    for r in ["thunderstorm", "snow / freezing", "high wind", "low vis / ceiling", "calm"]:
        cand = [d for d in days if regime.get(d, "calm") == r]
        if cand:
            chosen.append(pd.Timestamp(cand[int(rng.integers(len(cand)))]))
    return chosen[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--plan-days", nargs="*", default=None)
    ap.add_argument("--n-scen", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budgets", nargs="*", type=float, default=[2, 5, 10], help="avg planned minutes per ORD departure")
    ap.add_argument("--lams", nargs="*", type=float, default=[0.25, 0.5])
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--min-turn", type=float, default=DEFAULT_MIN_TURN)
    ap.add_argument("--cap-pct", type=float, default=90, help="capacity = this percentile of realized hourly ORD departures by regime")
    a = ap.parse_args()

    df, regime = load(a.root)
    legs = prep_legs(df, min_turn=a.min_turn)
    cap_map, cap_all = capacity_by_regime(legs, regime, pct=a.cap_pct)
    print(f"Capacity proxy (ORD departures per hour, p{a.cap_pct:g} by regime):", {k: round(v, 1) for k, v in cap_map.items()}, "overall", round(cap_all, 1))
    plan_days = [pd.Timestamp(x) for x in a.plan_days] if a.plan_days else pick_plan_days(legs, regime, seed=a.seed)
    all_days = np.array(sorted(legs["date"].unique()))
    rng = np.random.default_rng(a.seed)
    rows = []
    for day in plan_days:
        t0 = time.time()
        plan, inst = plan_instance(legs, day)
        if int(inst.is_ord_dep.sum()) == 0:
            print(day.date(), 'has no ORD departures in the chains table; skipped'); continue
        pool = [d for d in all_days if d != np.datetime64(day)]
        scen_days = rng.choice(pool, size=min(a.n_scen, len(pool)), replace=False)
        S = len(scen_days)
        E = np.zeros((S, len(plan))); G = np.zeros((S, len(plan))); cap = np.zeros(S)
        for i, sd in enumerate(scen_days):
            E[i], G[i] = scenario_values(plan, legs, pd.Timestamp(sd))
            cap[i] = cap_map.get(regime.get(pd.Timestamp(sd), "calm"), cap_all)
        sc = Scenarios(p=np.full(S, 1.0 / S), e=E, g=G, cap_hr=cap)
        nJ = int(inst.is_ord_dep.sum())
        base = solve(inst, sc, k=a.k, fix_baseline=True)
        if not base["success"]:
            print(day.date(), "baseline failed:", base["message"]); continue
        for lam in a.lams:
            for b in a.budgets:
                r = solve(inst, sc, k=a.k, B=b * nJ, lam=lam)
                if not r["success"]:
                    print(day.date(), "lam", lam, "budget", b, "failed:", r["message"]); continue
                saved = base["delay_min"] - r["delay_min"]
                q_saved = base["queue_min"] - r["queue_min"]
                wgain = saved - lam * r["shift_total"]
                rows.append(dict(plan_day=day.date(), regime=regime.get(day, "calm"), cap_pct=a.cap_pct, ord_deps=nJ, legs=len(plan),
                                 lam=lam, budget_min_per_flight=b, base_delay_min=base["delay_min"],
                                 base_queue_min=base["queue_min"], delay_saved_min=saved, queue_saved_min=q_saved, other_saved_min=saved - q_saved,
                                 shift_total_min=r["shift_total"], share_shifted=r["share_shifted"],
                                 saved_per_shift_min=saved / r["shift_total"] if r["shift_total"] > 1e-6 else np.nan,
                                 weighted_gain_min=wgain, weighted_gain_pct=100 * wgain / base["delay_min"] if base["delay_min"] > 0 else np.nan))
        print(f"{day.date()} ({regime.get(day, 'calm')}): {nJ} ORD departures, {len(plan)} legs, {S} scenarios, {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    if res.empty:
        print("No results."); return
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print(res.round(2).to_string(index=False))
    os.makedirs(os.path.join(a.root, "reports"), exist_ok=True)
    out = os.path.join(a.root, "reports", "gate_test_results.csv")
    res.to_csv(out, index=False)
    sub = res[(res["lam"] == 0.5)]
    if not sub.empty:
        wins = sub.groupby("plan_day")["weighted_gain_pct"].max().gt(1.0).mean()
        print(f"\nGATE (lam = 0.5): weighted objective improves by more than 1% on {100 * wins:.0f}% of plan days "
              f"-> {'PASS' if wins >= 0.5 else 'FAIL: consider switching to the Southwest version'}")
    print("Saved:", out)


if __name__ == "__main__":
    main()

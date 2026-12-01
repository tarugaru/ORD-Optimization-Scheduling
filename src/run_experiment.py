"""Retiming experiment on the team's data (replaces gate_test.py).

Run from the repo root:   python src/run_experiment.py
What it does, per plan day (default: one held-out TEST day per weather regime):
  1. builds scenarios from TRAINING days of the same season only (no test day is ever used),
     weighted by data/processed/scenario_weights.csv;
  2. uses hourly capacity from data/processed/capacity_profiles.parquet and minimum turnarounds
     from data/processed/ord_min_turnaround.csv (falls back to proxies, with a warning);
  3. solves the LP (in-sample result), then scores the plan on the plan day's REALIZED delays
     (held-out result, with the same model structure; the exact simulator is Sadaf's task).

Options: --all (every day of the plan split), --regime-aware (scenarios only from training days with the
SAME weather regime as the plan day = a perfect-forecast upper bound), --budgets/--lams for sweeps.

Reading the output: 'wgain' = delay minutes saved minus lam * planned shift minutes, as a % of
baseline delay. lam = 1.0 is the strict version (a planned minute costs as much as an unplanned one).
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ord_model import Instance, Scenarios, solve  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MIN_TURN = 25.0
DEP_SHARE = 0.5   # used only if the capacity file has total movements and no departure column

# column names in ord_chains.parquet (edit here if your names differ)
COL = dict(date="FlightDate", tail="Tail_Number", carrier="Carrier", flightnum="FlightNum",
           origin="Origin", dest="Dest", crsdep="CRSDepTime", depdelay="DepDelay",
           arrdelay="ArrDelay", taxiout="TaxiOut", chain="chain_id", leg="leg_idx",
           touches="touches_ord", turn="sched_turn", valid="valid_turn")
OPTIONAL = dict(deptime="DepTime", status="status", cancelled="Cancelled", diverted="Diverted")


def P(root, *parts):
    return os.path.join(root, "data", "processed", *parts)


# ----------------------------------------------------------------------------- loading
def load_chains(root):
    df = pd.read_parquet(P(root, "ord_chains.parquet"))
    missing = [v for v in COL.values() if v not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in ord_chains.parquet: {missing}\nAvailable: {list(df.columns)}")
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
    print(f"Loaded {len(df):,} legs, {df['date'].nunique()} days, {df['chain'].nunique():,} aircraft-day chains.")
    return df


def load_day_index(root):
    d = pd.read_csv(P(root, "day_index.csv"))
    d = d.rename(columns={"FlightDate": "date"})
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    print(f"day_index.csv: {int((d['split'] == 'train').sum())} train days, {int((d['split'] == 'test').sum())} test days.")
    return d


def load_weights(root):
    w = pd.read_csv(P(root, "scenario_weights.csv"))
    return w


def load_min_turn(root):
    f = P(root, "ord_min_turnaround.csv")
    if not os.path.exists(f):
        print("WARNING: ord_min_turnaround.csv not found; using a constant minimum turnaround of", DEFAULT_MIN_TURN)
        return None
    t = pd.read_csv(f)
    vcol = next((c for c in t.columns if c.lower() == "min_turn_used"), None) or next((c for c in t.columns if "min_turn" in c.lower()), None)
    acol = next((c for c in t.columns if c.lower() in ("airport", "origin", "station")), None)
    if acol is None:
        acol = next((c for c in t.columns if t[c].dtype == object), None)
    if vcol is None or acol is None:
        print("WARNING: could not read ord_min_turnaround.csv (columns:", list(t.columns), "); using constant", DEFAULT_MIN_TURN)
        return None
    print(f"Minimum turnaround from ord_min_turnaround.csv (airport column '{acol}', value column '{vcol}').")
    return t.set_index(acol)[vcol].astype(float)


def load_capacity(root):
    """Dict: date -> array of 24 hourly ORD departure capacities (observed hourly weather, training-only estimates)."""
    f = P(root, "capacity_profiles.parquet")
    if not os.path.exists(f):
        print("WARNING: capacity_profiles.parquet not found; using realized-throughput proxy.")
        return None, "proxy"
    c = pd.read_parquet(f)
    print("capacity_profiles.parquet columns:", list(c.columns))
    cols = list(c.columns)
    low = {x: str(x).lower() for x in cols}
    dcol = next((x for x in cols if low[x] in ("flightdate", "date")), None)
    hcol = next((x for x in cols if low[x] in ("hour", "hr", "clock_hour", "hour_of_day", "wx_hour_of_day")), None)
    if dcol is None or hcol is None:
        tcol = next((x for x in cols if str(c[x].dtype).startswith("datetime")), None)
        if tcol is None:
            print("WARNING: no date/hour columns in capacity_profiles.parquet; using proxy.")
            return None, "proxy"
        ts = pd.to_datetime(c[tcol])
        c = c.assign(_d=ts.dt.normalize(), _h=ts.dt.hour)
        dcol, hcol = "_d", "_h"
    numeric = [x for x in cols if pd.api.types.is_numeric_dtype(c[x]) and "mult" not in low[x] and x not in (hcol,)]
    ccol = None
    for pat in [r"cap.*dep.*used", r"dep.*cap.*used", r"cap.*dep", r"dep.*used", r"cap.*tot.*used", r"cap.*used", r"^cap"]:
        ccol = next((x for x in numeric if re.search(pat, low[x])), None)
        if ccol:
            break
    if ccol is None:
        print("WARNING: no capacity column found; using proxy.")
        return None, "proxy"
    is_dep = "dep" in low[ccol]
    val = c[ccol].astype(float) * (1.0 if is_dep else DEP_SHARE)
    df = pd.DataFrame({"d": pd.to_datetime(c[dcol]).dt.normalize(), "h": c[hcol].astype(int), "v": val})
    out = {}
    for day, g in df.groupby("d"):
        arr = np.full(24, np.nan)
        arr[g["h"].to_numpy()] = g["v"].to_numpy()
        fill = np.nanmedian(arr) if np.isfinite(arr).any() else 80.0
        out[day] = np.where(np.isnan(arr), fill, arr)
    med = np.nanmedian([a[7:21].mean() for a in out.values()])
    note = f"column '{ccol}' ({'departures per hour' if is_dep else f'total movements scaled by {DEP_SHARE}'}); median daytime value {med:.0f}/hr"
    print("Capacity:", note)
    return out, note


def proxy_capacity(legs, day_index, pct=95):
    d = legs[legs["is_ord_dep"] & legs["operated"]]
    cnt = d.groupby(["date", "hour"]).size().rename("n").reset_index()
    cnt = cnt[(cnt["hour"] >= 7) & (cnt["hour"] <= 21)]
    reg = day_index.set_index("date")["regime"]
    cnt["regime"] = cnt["date"].map(reg).fillna("calm")
    cap = cnt.groupby("regime")["n"].quantile(pct / 100.0).clip(lower=20.0)
    allv = float(cnt["n"].quantile(pct / 100.0))
    return {day: np.full(24, float(cap.get(r, allv))) for day, r in reg.items()}


# ----------------------------------------------------------------------------- preparation
def prep_legs(df, min_turn_map=None):
    df = df.sort_values(["chain", "leg"]).reset_index(drop=True)
    same = df["chain"].eq(df["chain"].shift())
    valid = same & df["valid"]
    df["prev"] = np.where(valid, np.arange(len(df)) - 1, -1)
    df["operated"] = df["status"].astype(str).eq("operated")
    if min_turn_map is not None:
        m = df["origin"].map(min_turn_map).fillna(DEFAULT_MIN_TURN).to_numpy(dtype=float)
    else:
        m = np.full(len(df), DEFAULT_MIN_TURN)
    df["m"] = m
    prev_arr = df["arrdelay"].shift()
    pa = np.where(valid & df["operated"].shift(fill_value=False), prev_arr, 0.0)
    propagated = np.maximum(0.0, np.nan_to_num(pa) - (df["turn"].fillna(0).to_numpy() - m))
    dd = df["depdelay"].fillna(0).to_numpy()
    df["e"] = np.where(df["operated"], np.maximum(0.0, dd - propagated), 0.0)
    g = (df["arrdelay"].fillna(0) - df["depdelay"].fillna(0)).to_numpy()
    is_ord_dep = (df["origin"] == "ORD").to_numpy()
    nominal = float(df.loc[is_ord_dep & df["operated"], "taxiout"].median())
    excess = np.maximum(0.0, df["taxiout"].fillna(nominal).to_numpy() - nominal)
    g = np.where(is_ord_dep, g - excess, g)
    df["g"] = np.where(df["operated"], g, 0.0)
    h = df["crsdep"].fillna(0).astype(int)
    df["t"] = (h // 100) * 60 + (h % 100)
    df["hour"] = df["t"] // 60
    df["is_ord_dep"] = is_ord_dep
    return df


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


def scenario_values(plan, legs_by_day, day):
    """e and g for plan-day legs taken from one TRAINING day (matching rule in the spec)."""
    s = legs_by_day[day]
    s = s[s["operated"]]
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


def adjust_weights(weights, how):
    """Regime-weight sensitivity: default (team file), uniform (each regime equal), stormy (thunderstorm and snow x3)."""
    w = weights.copy()
    if how == "uniform":
        w["weight"] = w.groupby("season")["regime"].transform(lambda x: 1.0 / len(x))
    elif how == "stormy":
        mult = w["regime"].str.contains("thunder|snow", case=False).map({True: 3.0, False: 1.0})
        w["weight"] = w["weight"] * mult
        w["weight"] = w["weight"] / w.groupby("season")["weight"].transform("sum")
    return w


def pick_scenarios(day_index, weights, season, n_per, rng, regime_only=None, n_regime=9, exclude=None):
    tr = day_index[(day_index["split"] == "train") & (day_index["season"] == season)]
    if exclude is not None:
        tr = tr[tr["date"] != exclude]
    if regime_only is not None:
        g = tr[tr["regime"] == regime_only]
        if len(g) > 0:
            n = min(n_regime, len(g))
            pick = rng.choice(g["date"].to_numpy(), size=n, replace=False)
            return [pd.Timestamp(d) for d in pick], np.full(n, 1.0 / n)
    wmap = weights[weights["season"] == season].set_index("regime")["weight"].to_dict()
    days, w = [], []
    for r, g in tr.groupby("regime"):
        n = min(n_per, len(g))
        pick = rng.choice(g["date"].to_numpy(), size=n, replace=False)
        for d in pick:
            days.append(pd.Timestamp(d))
            w.append(wmap.get(r, len(g) / len(tr)) / n)
    w = np.array(w, dtype=float)
    return days, w / w.sum()


def pick_all_days(day_index, ord_counts, split, min_share=0.7):
    d = day_index[day_index["split"] == split]
    d = d[d["date"].map(ord_counts).fillna(0) >= min_share * ord_counts.median()]
    return [pd.Timestamp(x) for x in d["date"]]


def pick_plan_days(day_index, ord_counts, split, n, seed, min_share=0.7):
    d = day_index[day_index["split"] == split]
    d = d[d["date"].map(ord_counts).fillna(0) >= min_share * ord_counts.median()]
    rng = np.random.default_rng(seed)
    chosen = []
    for r in ["thunderstorm", "snow / freezing", "high wind", "low vis / ceiling", "calm"]:
        cand = d[d["regime"] == r]["date"].to_list()
        if cand:
            chosen.append(pd.Timestamp(cand[int(rng.integers(len(cand)))]))
    return chosen[:n]


def snap(s, W, k):
    return np.clip(np.round(np.asarray(s) / W) * W, 0, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--plan-split", default="test", choices=["test", "train"])
    ap.add_argument("--plan-days", nargs="*", default=None)
    ap.add_argument("--n-plan", type=int, default=5)
    ap.add_argument("--scen-per-regime", type=int, default=3)
    ap.add_argument("--budgets", nargs="*", type=float, default=[5], help="average planned minutes per ORD departure")
    ap.add_argument("--lams", nargs="*", type=float, default=[0.5, 1.0])
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="use every day of the plan split")
    ap.add_argument("--regime-aware", action="store_true", help="scenarios only from training days with the same regime as the plan day")
    ap.add_argument("--regime-n", type=int, default=9, help="scenario days when --regime-aware")
    ap.add_argument("--min-share", type=float, default=0.7, help="skip plan days with fewer ORD departures than this share of the median day (0 = keep every day)")
    ap.add_argument("--regime-weights", default="default", choices=["default", "uniform", "stormy"], help="scenario mix: team weights, equal per regime, or storm-heavy")
    ap.add_argument("--rho", type=float, default=None, help="add-on J: each carrier's average |shift| <= rho * overall budget average (e.g. 1.5)")
    ap.add_argument("--export-plans", action="store_true", help="write plan files (flight_id, shift_min) for every day and setting to reports/plans/")
    ap.add_argument("--cap-mult", type=float, default=1.0, help="multiply hourly capacity (plan and scoring), e.g. 0.9 or 1.2")
    ap.add_argument("--cap-mult-eval", type=float, default=None, help="multiply capacity only when scoring (plan assumes --cap-mult): tests a wrong capacity assumption")
    a = ap.parse_args()
    W = 5

    day_index = load_day_index(a.root)
    weights = adjust_weights(load_weights(a.root), a.regime_weights)
    raw = load_chains(a.root)
    legs = prep_legs(raw, load_min_turn(a.root))
    cap_by_day, cap_note = load_capacity(a.root)
    if cap_by_day is None:
        cap_by_day = proxy_capacity(legs, day_index)
    cm_eval = a.cap_mult if a.cap_mult_eval is None else a.cap_mult_eval
    cap_plan = {d: v * a.cap_mult for d, v in cap_by_day.items()}
    cap_eval = {d: v * cm_eval for d, v in cap_by_day.items()}
    print(f"Capacity multiplier: plan x{a.cap_mult:g}, scoring x{cm_eval:g}")
    ord_counts = legs[legs["is_ord_dep"] & legs["operated"]].groupby("date").size()
    legs_by_day = {d: g for d, g in legs.groupby("date")}
    info = day_index.set_index("date")

    if a.plan_days:
        plan_days = [pd.Timestamp(x) for x in a.plan_days]
    elif a.all:
        plan_days = pick_all_days(day_index, ord_counts, a.plan_split, a.min_share)
    else:
        plan_days = pick_plan_days(day_index, ord_counts, a.plan_split, a.n_plan, a.seed, a.min_share)
    mode = "regime-aware" if a.regime_aware else "unconditional"
    if a.all and not a.plan_days:
        sd = day_index[day_index["split"] == a.plan_split]
        cnt = sd["date"].map(ord_counts).fillna(0)
        thr = a.min_share * ord_counts.median()
        dropped = sd[cnt < thr].assign(ord_departures=cnt[cnt < thr])
        if len(dropped):
            print(f"Skipped {len(dropped)} {a.plan_split} days with fewer than {thr:.0f} ORD departures ({a.min_share:.0%} of the median day, {ord_counts.median():.0f}):")
            print(dropped[["date", "season", "regime", "ord_departures"]].to_string(index=False))
    print(f"{len(plan_days)} plan days from the {a.plan_split} split; scenarios: {mode}")
    rng = np.random.default_rng(a.seed)
    rows = []
    exp = {}
    for day in plan_days:
        t0 = time.time()
        season, regime, split = info.loc[day, "season"], info.loc[day, "regime"], info.loc[day, "split"]
        plan, inst = plan_instance(legs, day)
        nJ = int(inst.is_ord_dep.sum())
        if nJ == 0:
            print(day.date(), "has no ORD departures in chains; skipped"); continue
        sdays, sw = pick_scenarios(day_index, weights, season, a.scen_per_regime, rng,
                                   regime_only=regime if a.regime_aware else None, n_regime=a.regime_n, exclude=day)
        assert all(info.loc[d, "split"] == "train" for d in sdays), "leakage: a non-training day was picked"
        S = len(sdays)
        E = np.zeros((S, len(plan))); G = np.zeros((S, len(plan))); CAP = np.zeros((S, 24))
        for i, sd in enumerate(sdays):
            E[i], G[i] = scenario_values(plan, legs_by_day, sd)
            CAP[i] = cap_plan.get(sd, np.full(24, 80.0 * a.cap_mult))
        sc = Scenarios(p=sw, e=E, g=G, cap_hr=CAP)
        real = Scenarios(p=np.array([1.0]), e=plan["e"].to_numpy()[None, :], g=plan["g"].to_numpy()[None, :],
                         cap_hr=cap_eval.get(day, np.full(24, 80.0 * cm_eval))[None, :])
        base = solve(inst, sc, k=a.k, W=W, fix_baseline=True)
        base_ho = solve(inst, real, k=a.k, W=W, fix_baseline=True)
        if not base["success"] or not base_ho["success"]:
            print(day.date(), "baseline failed"); continue
        for lam in a.lams:
            for b in a.budgets:
                r = solve(inst, sc, k=a.k, W=W, B=b * nJ, lam=lam, rho=a.rho)
                if not r["success"]:
                    print(day.date(), "lam", lam, "budget", b, "failed:", r["message"]); continue
                saved = base["delay_min"] - r["delay_min"]
                # held-out: score the (rounded) plan on the plan day's realized delays
                ho = None
                used_s = None
                for plan_s in (snap(r["s"], W, a.k), np.floor(np.maximum(r["s"], 0) / W) * W):
                    ho = solve(inst, real, k=a.k, W=W, fix_shifts=plan_s)
                    if ho["success"]:
                        used_s = plan_s
                        break
                if a.export_plans:
                    sub = plan.iloc[r["J"]]
                    fid = (sub["date"].dt.strftime("%Y%m%d") + "_" + sub["carrier"].astype(str) + sub["flightnum"].astype(str)
                           + "_" + sub["origin"].astype(str) + "_" + sub["dest"].astype(str) + "_"
                           + sub["crsdep"].fillna(0).astype(int).astype(str).str.zfill(4))
                    shifts_out = used_s if used_s is not None else snap(r["s"], W, a.k)
                    exp.setdefault((lam, b), []).append(pd.DataFrame({
                        "plan_day": day.date(), "flight_id": fid.to_numpy(), "chain_id": sub["chain"].to_numpy(),
                        "leg_idx": sub["leg"].to_numpy(), "tail": sub["tail"].astype(str).to_numpy(),
                        "carrier": sub["carrier"].astype(str).to_numpy(), "flightnum": sub["flightnum"].to_numpy(),
                        "origin": sub["origin"].to_numpy(), "dest": sub["dest"].to_numpy(),
                        "sched_dep_min": sub["t"].to_numpy(), "shift_min": np.asarray(shifts_out, dtype=float),
                        "shift_lp": r["s"]}))
                row = dict(plan_day=day.date(), split=split, season=season, regime=regime, mode=mode, k=a.k, regime_weights=a.regime_weights,
                           min_share=a.min_share,
                           cap_mult=a.cap_mult, cap_mult_eval=cm_eval,
                           ord_deps=nJ, legs=len(plan),
                           n_scen=S, lam=lam, budget_min_per_flight=b,
                           base_delay_min=base["delay_min"], delay_saved_min=saved, shift_total_min=r["shift_total"],
                           wgain_pct=100 * (saved - lam * r["shift_total"]) / base["delay_min"])
                if ho is not None and ho["success"]:
                    hs = base_ho["delay_min"] - ho["delay_min"]
                    sh = float(np.abs(ho["s"]).sum())
                    row.update(ho_base_delay_min=base_ho["delay_min"], ho_delay_saved_min=hs, ho_shift_total_min=sh,
                               ho_wgain_pct=100 * (hs - lam * sh) / base_ho["delay_min"],
                               ho_wgain_pct_strict=100 * (hs - sh) / base_ho["delay_min"])
                rows.append(row)
        if len(plan_days) <= 12 or len(rows) % 20 == 0:
            print(f"{day.date()} [{split}, {season}, {regime}]: {nJ} ORD departures, {len(plan)} legs, {S} scenarios, {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    if res.empty:
        print("No results."); return
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    if len(res) <= 25:
        print(res.round(2).to_string(index=False))
    os.makedirs(os.path.join(a.root, "reports"), exist_ok=True)
    tag = "" if (a.cap_mult == 1.0 and cm_eval == 1.0) else f"_cap{a.cap_mult:g}_eval{cm_eval:g}"
    if a.rho is not None:
        tag += f"_rho{a.rho:g}"
    if a.k != 30:
        tag += f"_k{a.k}"
    if a.regime_weights != "default":
        tag += f"_w{a.regime_weights}"
    if a.plan_split == "train":
        tag += "_loo-train"
    if a.min_share != 0.7:
        tag += f"_ms{a.min_share:g}"
    out = os.path.join(a.root, "reports", f"experiment_results_{mode}{tag}.csv")
    res.to_csv(out, index=False)
    if "ho_wgain_pct" in res.columns:
        g = res.groupby(["lam", "budget_min_per_flight"])
        sm = g.agg(days=("ho_wgain_pct", "size"), ho_mean=("ho_wgain_pct", "mean"), ho_sd=("ho_wgain_pct", "std"),
                   ho_min=("ho_wgain_pct", "min"), ho_max=("ho_wgain_pct", "max"),
                   strict_mean=("ho_wgain_pct_strict", "mean"), strict_min=("ho_wgain_pct_strict", "min"),
                   positive=("ho_wgain_pct", lambda x: int((x > 0).sum())))
        sm["ho_se"] = sm["ho_sd"] / np.sqrt(sm["days"])
        sm["strict_positive"] = g["ho_wgain_pct_strict"].apply(lambda x: int((x > 0).sum()))
        print("\nHELD-OUT summary (% of baseline delay; plan scored on each day's realized delays):")
        print(sm[["days", "ho_mean", "ho_se", "ho_min", "ho_max", "positive", "strict_mean", "strict_min", "strict_positive"]].round(2).to_string())
        if res["regime"].nunique() > 1 and len(res) > 10:
            gb = res.groupby(["regime", "lam", "budget_min_per_flight"])
            br = gb.agg(days=("ho_wgain_pct", "size"), gain=("ho_wgain_pct", "mean"), sd=("ho_wgain_pct", "std"),
                        strict=("ho_wgain_pct_strict", "mean"))
            br["se"] = br["sd"] / np.sqrt(br["days"])
            print("\nBy weather regime and budget (held-out gain %, with number of days and standard error):")
            print(br[["days", "gain", "se", "strict"]].round(2).to_string())
    if a.export_plans and exp:
        pdir = os.path.join(a.root, "reports", "plans")
        os.makedirs(pdir, exist_ok=True)
        first = True
        for (lam, b), frames in sorted(exp.items()):
            fr = pd.concat(frames, ignore_index=True)
            dup = int(fr.duplicated(["plan_day", "flight_id"]).sum())
            if dup:
                print(f"WARNING: {dup} duplicate flight_id rows; join on (plan_day, chain_id, leg_idx) instead")
            fname = f"plans_{mode}_lam{lam:g}_B{b:g}{tag}.parquet"
            fr.to_parquet(os.path.join(pdir, fname))
            if first:
                d0 = fr["plan_day"].iloc[0]
                fr[fr["plan_day"] == d0].to_csv(os.path.join(pdir, "example_plan_one_day.csv"), index=False)
                first = False
        print(f"Plan files written to {pdir} ({len(exp)} settings) plus example_plan_one_day.csv")
    print("Capacity:", cap_note)
    print("Saved:", out)


if __name__ == "__main__":
    main()

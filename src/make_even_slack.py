"""Even-slack comparison plan (for A6).

For every plan day in a plan file, builds a comparison plan with the SAME total planned minutes as
the optimized plan, spread evenly instead of targeted: the same shift (one 5-minute step) is given to
every k-th eligible ORD departure, in order of scheduled time. Then scores both plans on the day's
realized delays with the same rules as run_experiment.py.

Usage (repo root):
  python src/make_even_slack.py --plan reports/plans/plans_unconditional_lam0.5_B2_rho1.5.parquet
  python src/make_even_slack.py --plan <file> --eligible prev_turn     # only flights that follow a valid turn

Eligible = ORD departures for which a 5-minute shift is feasible, i.e. the turn AFTER the flight keeps
at least the minimum turnaround (slack >= 5). 'prev_turn' additionally requires a valid previous leg.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ord_model import Scenarios, solve  # noqa: E402
import run_experiment as rx  # noqa: E402


def max_feasible_shift(inst, k, W):
    """Largest feasible shift (minutes, multiple of W) for each leg that is an ORD departure."""
    L = len(inst.t)
    nxt = -np.ones(L, dtype=int)
    for l in range(L):
        p = inst.prev[l]
        if p >= 0:
            nxt[p] = l
    out = np.full(L, float(k))
    for l in np.flatnonzero(inst.is_ord_dep):
        n = nxt[l]
        if n >= 0:
            slack = max(inst.turn[n] - inst.m[n], 0.0)
            out[l] = np.floor(min(k, slack) / W) * W
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=rx.ROOT)
    ap.add_argument("--plan", required=True, help="optimized plan file (parquet) from run_experiment --export-plans")
    ap.add_argument("--eligible", default="feasible", choices=["feasible", "prev_turn"])
    ap.add_argument("--lams", nargs="*", type=float, default=[0.5, 1.0])
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--cap-mult", type=float, default=1.0)
    a = ap.parse_args()
    W = 5

    final = pd.read_parquet(a.plan)
    final["plan_day"] = pd.to_datetime(final["plan_day"]).dt.normalize()
    day_index = rx.load_day_index(a.root)
    legs = rx.prep_legs(rx.load_chains(a.root), rx.load_min_turn(a.root))
    cap_by_day, _ = rx.load_capacity(a.root)
    if cap_by_day is None:
        cap_by_day = rx.proxy_capacity(legs, day_index)

    rows, out_frames = [], []
    for day, fd in final.groupby("plan_day"):
        plan, inst = rx.plan_instance(legs, day)
        J = np.flatnonzero(inst.is_ord_dep)
        key = pd.MultiIndex.from_arrays([plan["chain"].to_numpy()[J], plan["leg"].to_numpy()[J]])
        opt_s = fd.set_index(["chain_id", "leg_idx"])["shift_min"].reindex(key).fillna(0.0).to_numpy()
        maxs = max_feasible_shift(inst, a.k, W)[J]
        has_prev = inst.prev[J] >= 0
        elig = (maxs >= W) & (has_prev if a.eligible == "prev_turn" else True)
        n_target = int(round(opt_s.sum() / W))
        n_use = min(n_target, int(elig.sum()))
        even_s = np.zeros(len(J))
        if n_use > 0:
            idx_e = np.flatnonzero(elig)
            idx_e = idx_e[np.argsort(inst.t[J][idx_e], kind="stable")]
            pick = idx_e[np.floor((np.arange(n_use) + 0.5) * len(idx_e) / n_use).astype(int)]
            even_s[pick] = W
        real = Scenarios(p=np.array([1.0]), e=plan["e"].to_numpy()[None, :], g=plan["g"].to_numpy()[None, :],
                         cap_hr=(cap_by_day.get(day, np.full(24, 80.0)) * a.cap_mult)[None, :])
        base = solve(inst, real, k=a.k, W=W, fix_baseline=True)
        ev_opt = solve(inst, real, k=a.k, W=W, fix_shifts=opt_s)
        ev_even = solve(inst, real, k=a.k, W=W, fix_shifts=even_s)
        if not (base["success"] and ev_opt["success"] and ev_even["success"]):
            print(day.date(), "scoring failed; skipped"); continue
        for lam in a.lams:
            for name, ev, s_vec in (("optimized", ev_opt, opt_s), ("even_slack", ev_even, even_s)):
                saved = base["delay_min"] - ev["delay_min"]
                P = float(np.abs(s_vec).sum())
                rows.append(dict(plan_day=day.date(), regime=day_index.set_index("date").loc[day, "regime"], lam=lam,
                                 plan=name, base_delay_min=base["delay_min"], delay_saved_min=saved, planned_min=P,
                                 shifted_flights=int((s_vec > 0).sum()), eligible_flights=int(elig.sum()),
                                 gain_pct=100 * (saved - lam * P) / base["delay_min"]))
        sub = plan.iloc[J]
        out_frames.append(pd.DataFrame({
            "plan_day": day.date(), "flight_id": fd.set_index(["chain_id", "leg_idx"])["flight_id"].reindex(key).to_numpy(),
            "chain_id": sub["chain"].to_numpy(), "leg_idx": sub["leg"].to_numpy(), "tail": sub["tail"].astype(str).to_numpy(),
            "carrier": sub["carrier"].astype(str).to_numpy(), "flightnum": sub["flightnum"].to_numpy(),
            "origin": sub["origin"].to_numpy(), "dest": sub["dest"].to_numpy(), "sched_dep_min": sub["t"].to_numpy(),
            "shift_min": even_s, "max_shift_feasible": maxs}))
    res = pd.DataFrame(rows)
    if res.empty:
        print("No results."); return
    os.makedirs(os.path.join(a.root, "reports", "plans"), exist_ok=True)
    base_name = os.path.splitext(os.path.basename(a.plan))[0].replace("plans_", "")
    pq = os.path.join(a.root, "reports", "plans", f"even_slack_{a.eligible}_from_{base_name}.parquet")
    pd.concat(out_frames, ignore_index=True).to_parquet(pq)
    csv = os.path.join(a.root, "reports", f"even_slack_comparison_{a.eligible}_{base_name}.csv")
    res.to_csv(csv, index=False)
    print(f"\nDays scored: {res['plan_day'].nunique()}; eligible = {a.eligible}; shift per chosen flight = {W} min")
    g = res.groupby(["lam", "plan"]).agg(days=("gain_pct", "size"), gain_mean=("gain_pct", "mean"), gain_sd=("gain_pct", "std"),
                                         planned_min=("planned_min", "mean"), shifted_flights=("shifted_flights", "mean"))
    g["gain_se"] = g["gain_sd"] / np.sqrt(g["days"])
    print("\nGain (% of baseline delay) at equal total planned minutes:")
    print(g[["days", "gain_mean", "gain_se", "planned_min", "shifted_flights"]].round(2).to_string())
    wide = res.pivot_table(index=["plan_day", "lam"], columns="plan", values="gain_pct").reset_index()
    wide["diff"] = wide["optimized"] - wide["even_slack"]
    print("\nOptimized minus even slack (percentage points):")
    print(wide.groupby("lam")["diff"].agg(["mean", "min", "max", lambda x: int((x > 0).sum())]).rename(
        columns={"<lambda_0>": "days_optimized_better"}).round(2).to_string())
    print("\nSaved:", csv, "\n      ", pq)


if __name__ == "__main__":
    main()

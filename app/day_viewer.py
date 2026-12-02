"""Day viewer: solve and score the retiming plan for one held-out test day, live.

Core solver and scorer used by app/dashboard.py (coordinator app) and app/analyst_dashboard.py (analyst app, render_analyst). Needs data/processed/ord_chains.parquet (Git LFS) plus the other
model inputs; the model code is src/ord_model.py and src/run_experiment.py (not modified).

Per-leg delays are rebuilt with a forward pass written from docs/MODEL_RULES_for_simulator.md (section 3 and 4) so the
viewer can show delay by hour. That pass is checked against the model's own scorer on every solve (see the
"Check against the model scorer" box); if they ever disagree, the viewer says so.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

W_STEP, QW = 5, 5                    # shift step and queue bin, minutes (the committed runs use these)
BLUE, ORANGE, GREY, GREEN = "#2a6fbb", "#c8553d", "#8a8f98", "#3a8f5c"


# ------------------------------------------------------------------ data
def data_problem():
    """None if the live data is available, else a short explanation."""
    f = ROOT / "data" / "processed" / "ord_chains.parquet"
    if not f.exists():
        return "data/processed/ord_chains.parquet is missing."
    if f.read_bytes()[:40].startswith(b"version https://git-lfs"):
        return "data/processed/ord_chains.parquet is a Git LFS placeholder. Run `git lfs pull`."
    try:
        import pyarrow  # noqa: F401
        if int(pyarrow.__version__.split(".")[0]) < 20:
            return f"pyarrow {pyarrow.__version__} cannot read every project file. Run `python -m pip install -U pyarrow`."
    except ImportError:
        return "pyarrow is not installed."
    return None


@st.cache_resource(show_spinner="Loading flight data (this takes a while the first time)...")
def load_context(root=str(ROOT)):
    """Load flights, split, weights, capacity and minimum turnarounds from <root>/data/processed (default: the repo)."""
    import run_experiment as rx
    day_index = rx.load_day_index(root)
    weights = rx.load_weights(root)
    legs = rx.prep_legs(rx.load_chains(root), rx.load_min_turn(root))
    cap_by_day, cap_note = rx.load_capacity(root)
    if cap_by_day is None:
        cap_by_day = rx.proxy_capacity(legs, day_index)
    ord_counts = legs[legs["is_ord_dep"] & legs["operated"]].groupby("date").size()
    return dict(rx=rx, day_index=day_index, weights=weights, legs=legs, cap_by_day=cap_by_day, cap_note=cap_note,
                legs_by_day={d: g for d, g in legs.groupby("date")}, info=day_index.set_index("date"),
                ord_counts=ord_counts, min_ops=0.7 * ord_counts.median())


# ------------------------------------------------------------------ model: solve and score one day
def forward_pass(inst, e, g, cap_hr, s_leg, k, mu=1.0):
    """Unplanned delay of every leg for given shifts (rules file, sections 3 and 4). Returns per-leg d and total."""
    t, prev, turn, m, isd = inst.t, inst.prev, inst.turn, inst.m, inst.is_ord_dep
    L = len(t)
    J = np.flatnonzero(isd)
    T = int(np.ceil(((np.nanmax(t[J]) if len(J) else 0) + k + 1) / QW)) + 1
    hour_of_bin = np.minimum((np.arange(T) * QW) // 60, 23).astype(int)
    cap_bin = np.maximum(np.asarray(cap_hr, float)[hour_of_bin] * QW / 60.0, 1.0)
    bins = np.clip(np.floor((t[J] + s_leg[J]) / QW).astype(int), 0, T - 1)
    n = np.bincount(bins, minlength=T).astype(float)
    q = np.zeros(T)
    run = 0.0
    for b in range(T):
        run = max(0.0, run + n[b] - cap_bin[b])
        q[b] = run
    wait = QW * q / cap_bin
    h0 = np.clip(np.floor(np.nan_to_num(t) / QW).astype(int), 0, T - 1)
    d = np.zeros(L)
    for l in range(L):
        p = prev[l]
        if p < 0:
            d[l] = max(e[l], 0.0)
        else:
            w = wait[h0[p]] if isd[p] else 0.0
            slack = (turn[l] + s_leg[l] - s_leg[p]) - m[l]
            d[l] = max(e[l], d[p] + g[p] + w - slack)
    return dict(d=d, q=q, wait=wait, queue_min=mu * QW * q.sum(), total=d.sum() + mu * QW * q.sum())


def solve_day(ctx, day, budget, lam, k=30, cap_plan=1.0, cap_eval=1.0, rho=None, regime_aware=False, n_per=3, seed=0):
    """Plan one day from training-day scenarios only, then score it on the day's realized delays."""
    from ord_model import Scenarios, solve
    rx = ctx["rx"]
    day = pd.Timestamp(day)
    info, day_index = ctx["info"], ctx["day_index"]
    assert info.loc[day, "split"] == "test", "the day viewer only plans held-out test days"
    plan, inst = rx.plan_instance(ctx["legs"], day)
    rng = np.random.default_rng(seed)
    season, regime = info.loc[day, "season"], info.loc[day, "regime"]
    sdays, sw = rx.pick_scenarios(day_index, ctx["weights"], season, n_per, rng, regime_only=regime if regime_aware else None)
    assert all(info.loc[d, "split"] == "train" for d in sdays), "scenario days must be training days"
    E = np.zeros((len(sdays), len(plan)))
    G = np.zeros_like(E)
    CAP = np.zeros((len(sdays), 24))
    for i, sd in enumerate(sdays):
        E[i], G[i] = rx.scenario_values(plan, ctx["legs_by_day"], sd)
        CAP[i] = ctx["cap_by_day"].get(sd, np.full(24, 80.0)) * cap_plan
    sc = Scenarios(p=sw, e=E, g=G, cap_hr=CAP)
    cap_real = ctx["cap_by_day"].get(day, np.full(24, 80.0)) * cap_eval
    real = Scenarios(p=np.array([1.0]), e=plan["e"].to_numpy()[None, :], g=plan["g"].to_numpy()[None, :], cap_hr=cap_real[None, :])
    nJ = int(inst.is_ord_dep.sum())
    base_ho = solve(inst, real, k=k, W=W_STEP, QW=QW, fix_baseline=True)
    r = solve(inst, sc, k=k, W=W_STEP, QW=QW, B=budget * nJ, lam=lam, rho=rho)
    if not r["success"]:
        raise RuntimeError(f"the solver did not finish: {r['message']}")
    ho, used = None, None
    for s_vec in (rx.snap(r["s"], W_STEP, k), np.floor(np.maximum(r["s"], 0) / W_STEP) * W_STEP):
        ho = solve(inst, real, k=k, W=W_STEP, QW=QW, fix_shifts=s_vec)
        if ho["success"]:
            used = s_vec
            break
    J = r["J"]
    s_leg = np.zeros(len(plan))
    s_leg[J] = used
    e_r, g_r = plan["e"].to_numpy(), plan["g"].to_numpy()
    fb = forward_pass(inst, e_r, g_r, cap_real, np.zeros(len(plan)), k)
    fp = forward_pass(inst, e_r, g_r, cap_real, s_leg, k)

    base, saved, P = base_ho["delay_min"], base_ho["delay_min"] - ho["delay_min"], float(np.abs(used).sum())
    f = plan.iloc[J][["carrier", "flightnum", "origin", "dest", "t"]].copy()
    f["shift_min"] = used
    f["hour"] = (f["t"] // 60).astype(int)
    f["delay_base"] = fb["d"][J]
    f["delay_plan"] = fp["d"][J]
    f["sched"] = f["t"].apply(lambda mm: f"{int(mm) // 60:02d}:{int(mm) % 60:02d}")
    f["new_sched"] = (f["t"] + f["shift_min"]).apply(lambda mm: f"{int(mm) // 60:02d}:{int(mm) % 60:02d}")
    isd = inst.is_ord_dep
    parts = pd.DataFrame({
        "part": ["ORD departures", "Other legs (downstream)", "ORD departure queue"],
        "baseline": [fb["d"][isd].sum(), fb["d"][~isd].sum(), fb["queue_min"]],
        "plan": [fp["d"][isd].sum(), fp["d"][~isd].sum(), fp["queue_min"]]})
    dep_orig = np.bincount(f["hour"], minlength=24)[:24].astype(float)
    dep_new = np.bincount(((f["t"] + f["shift_min"]) // 60).astype(int).clip(0, 23), minlength=24)[:24].astype(float)
    queue = pd.DataFrame({"minute": np.arange(len(fb["wait"])) * QW, "wait_base": fb["wait"], "wait_plan": fp["wait"]})
    nb = 24 * 4
    b_old = np.bincount((f["t"] // 15).astype(int).clip(0, nb - 1), minlength=nb)[:nb].astype(float)
    b_new = np.bincount(((f["t"] + f["shift_min"]) // 15).astype(int).clip(0, nb - 1), minlength=nb)[:nb].astype(float)
    bank15 = pd.DataFrame({"minute": np.arange(nb) * 15, "scheduled": b_old, "after_plan": b_new,
                           "capacity": [cap_real[min((i * 15) // 60, 23)] * 15 / 60 for i in range(nb)]})
    summary = dict(day=str(day.date()), season=season, regime=regime, ord_departures=nJ, n_scen=len(sdays),
                   baseline=base, saved=saved, planned=P, shifted=int((used > 0).sum()),
                   gain=100 * (saved - lam * P) / base, gain_strict=100 * (saved - P) / base,
                   check_base=abs(fb["total"] - base), check_plan=abs(fp["total"] - ho["delay_min"]),
                   base_total_fwd=fb["total"], plan_total_fwd=fp["total"], plan_total_model=ho["delay_min"])
    return dict(summary=summary, flights=f, parts=parts, bank15=bank15, queue=queue,
                capacity=pd.DataFrame({"hour": range(24), "scheduled": dep_orig, "after_plan": dep_new, "capacity": cap_real}))


@st.cache_data(show_spinner="Solving this day (a few seconds)...")
def solve_cached(day, budget, lam, k, cap_plan, cap_eval, rho, regime_aware, seed):
    return solve_day(load_context(), day, budget, lam, k, cap_plan, cap_eval, rho, regime_aware, seed=seed)


# ------------------------------------------------------------------ page
def render_analyst():
    st.subheader("Day viewer: plan and score one held-out test day")
    problem = data_problem()
    if problem:
        st.warning(f"The day viewer needs the full flight data, which is not available here: {problem} "
                   "The **Price of slack** view works without it.")
        return
    ctx = load_context()
    di, info = ctx["day_index"], ctx["info"]
    test = di[di["split"] == "test"].sort_values("date")
    counts = ctx["ord_counts"]

    def label(d):
        n = int(counts.get(d, 0))
        skipped = " (skipped in the 46-day results)" if n < ctx["min_ops"] else ""
        return f"{d.date()} · {info.loc[d, 'regime']} · {n} ORD departures{skipped}"

    labels = {label(d): d for d in test["date"]}
    default = next((l for l, d in labels.items() if info.loc[d, "regime"] == "thunderstorm" and "skipped" not in l), list(labels)[0])
    sb = st.sidebar
    day = labels[sb.selectbox("Test day", list(labels), index=list(labels).index(default))]
    budget = sb.select_slider("Budget (avg planned min per ORD departure)", [0.5, 1.0, 2.0, 3.0, 5.0, 8.0], value=2.0)
    lam = sb.slider("lam: cost of a planned minute vs an unplanned one", 0.1, 1.0, 0.5, 0.05,
                    help="Used to build the plan and to score it. 1.0 = equally bad; the plan shows the equal-cost result as well.")
    k = sb.selectbox("Shift limit k (minutes)", [30, 20, 15, 10], index=0)
    cap_plan = sb.select_slider("Capacity the plan assumes (x the estimate)", [0.8, 0.9, 1.0, 1.1, 1.2], value=1.0)
    cap_eval = sb.select_slider("Capacity in reality (x the estimate)", [0.8, 0.9, 1.0, 1.1, 1.2], value=1.0,
                                help="Set different from the plan to test a wrong capacity estimate.")
    fair = sb.checkbox("Carrier fairness cap (rho 1.5)", value=False)
    ra = sb.checkbox("Plan from training days with the same weather regime", value=False,
                     help="A perfect-forecast upper bound: it assumes you knew the day's regime in advance.")
    seed = sb.selectbox("Scenario draw (random seed)", list(range(10)), index=0,
                        help="The plan uses 3 training days sampled per regime. A different draw gives a slightly different plan. "
                             "Seed 0 reproduces the committed result for the first day of a run; other days in reports/ used one shared "
                             "random stream, so they can differ a little.")
    sb.caption("The plan is built only from training days of the same season (3 sampled per regime) and scored on this day's "
               "realized delays. Same model as src/run_experiment.py.")

    res = solve_cached(str(day.date()), budget, lam, k, cap_plan, cap_eval, 1.5 if fair else None, ra, seed)
    s, f = res["summary"], res["flights"]

    st.markdown(f"**{s['day']}** · {s['season']} · **{s['regime']}** · {s['ord_departures']} ORD departures · "
                f"planned from {s['n_scen']} training-day scenarios")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Unplanned delay, no plan", f"{s['baseline']:,.0f} min")
    c2.metric("Unplanned minutes saved", f"{s['saved']:,.0f}", help=f"{100 * s['saved'] / s['baseline']:.2f}% of the baseline")
    c3.metric("Planned minutes spent", f"{s['planned']:,.0f}")
    c4.metric("Flights moved", f"{s['shifted']} of {s['ord_departures']}",
              help=f"{100 * s['shifted'] / s['ord_departures']:.0f}% of ORD departures")
    c5.metric(f"Net gain at lam {lam:g}", f"{s['gain']:.2f}%", delta=f"{s['gain_strict']:.2f}% if equal cost", delta_color="off")
    exch = s["saved"] / s["planned"] if s["planned"] else float("nan")
    st.caption(f"Each planned minute saved about **{exch:.2f}** unplanned minutes on this day. "
               f"The plan only pays while a planned minute costs less than that.")

    moved = f[f["shift_min"] > 0]
    a, b = st.columns(2)
    with a:
        st.markdown("**Where the planned minutes go** (by original scheduled hour)")
        h = f.groupby("hour").agg(minutes=("shift_min", "sum"), moved=("shift_min", lambda x: int((x > 0).sum()))).reindex(range(24), fill_value=0)
        fig = go.Figure(go.Bar(x=h.index, y=h["minutes"], marker_color=ORANGE, customdata=h["moved"],
                               hovertemplate="hour %{x}:00<br>%{y} planned min<br>%{customdata} flights moved<extra></extra>"))
        fig.update_layout(xaxis_title="Scheduled hour", yaxis_title="Planned minutes", height=320, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("**Departures per hour against capacity**")
        cp = res["capacity"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cp["hour"], y=cp["scheduled"], name="scheduled", marker_color=GREY))
        fig.add_trace(go.Bar(x=cp["hour"], y=cp["after_plan"], name="after the plan", marker_color=BLUE))
        fig.add_trace(go.Scatter(x=cp["hour"], y=cp["capacity"], name="capacity estimate", mode="lines", line=dict(color="black", dash="dot")))
        fig.update_layout(barmode="group", xaxis_title="Hour", yaxis_title="ORD departures", height=320,
                          margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.markdown("**Unplanned delay of ORD departures, by hour** (mean per flight)")
        d = f.groupby("hour").agg(base=("delay_base", "mean"), plan=("delay_plan", "mean")).reindex(range(24))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d["base"], name="no plan", mode="lines+markers", line=dict(color=GREY)))
        fig.add_trace(go.Scatter(x=d.index, y=d["plan"], name="with plan", mode="lines+markers", line=dict(color=GREEN)))
        fig.update_layout(xaxis_title="Original scheduled hour", yaxis_title="Minutes", height=320, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("**Where the saving lands**")
        pt = res["parts"].copy()
        pt["saved"] = pt["baseline"] - pt["plan"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pt["part"], y=pt["baseline"], name="no plan", marker_color=GREY))
        fig.add_trace(go.Bar(x=pt["part"], y=pt["plan"], name="with plan", marker_color=GREEN))
        fig.update_layout(barmode="group", yaxis_title="Unplanned delay (min)", height=320, margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("In the model most of the saving is a shorter ORD departure queue; the rest is the ORD departures' own delay and "
                   "the aircraft's later legs.")

    st.markdown("**Who is moved**")
    car = f.groupby("carrier").agg(departures=("shift_min", "size"), moved=("shift_min", lambda x: int((x > 0).sum())),
                                   avg_shift_min=("shift_min", "mean"), planned_min=("shift_min", "sum")).reset_index()
    car["share_of_departures"] = car["departures"] / car["departures"].sum()
    car["share_of_planned_min"] = car["planned_min"] / max(car["planned_min"].sum(), 1)
    st.dataframe(car.sort_values("departures", ascending=False).head(10).round(2), hide_index=True, use_container_width=True)

    st.markdown("**The biggest moves**")
    top = moved.sort_values(["shift_min", "delay_base"], ascending=False).head(15)
    top = top.assign(flight=top["carrier"].astype(str) + top["flightnum"].astype(int).astype(str))
    st.dataframe(top[["flight", "dest", "sched", "new_sched", "shift_min", "delay_base", "delay_plan"]]
                 .rename(columns={"sched": "scheduled", "new_sched": "moved to", "shift_min": "shift (min)",
                                  "delay_base": "delay, no plan", "delay_plan": "delay, with plan"}).round(1),
                 hide_index=True, use_container_width=True)

    with st.expander("Check against the model scorer"):
        ok = s["check_base"] < 1e-6 * max(s["baseline"], 1) and s["check_plan"] < 1e-6 * max(s["baseline"], 1)
        st.write(f"The per-leg delays above come from a forward pass written from the model rules. Totals: no plan "
                 f"{s['base_total_fwd']:,.2f} vs model {s['baseline']:,.2f}; with plan {s['plan_total_fwd']:,.2f} vs model "
                 f"{s['plan_total_model']:,.2f}.")
        (st.success if ok else st.error)("Matches the model scorer." if ok else "Does NOT match the model scorer. Do not trust the hourly charts.")
    st.caption("One day, one draw of 3 scenario days per regime: single-day results are noisy (try other scenario draws in the sidebar). "
               "The headline results in the Price of slack view average over all test days. Model-based; an upper bound on "
               "coordination gains.")

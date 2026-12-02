"""ORD retiming: the ANALYST dashboard (the first version, kept for reference).

The coordinator-facing app is app/dashboard.py. This one exposes every setting (lam, k, capacity cases, seeds).

Run from the repo root:   streamlit run app/analyst_dashboard.py

Two views. "Price of slack" is read-only: it needs only the saved results in reports/ (no solving, no large data).
"Day viewer" (app/day_viewer.py) solves and scores one test day live and needs data/processed/ord_chains.parquet.
Every number is a held-out score: the plan for each test day is built from training days only and
scored on that day's realized delays. Results are model-based and an upper bound on coordination gains.

Scoring at any cost of a planned minute: gain(lam) = 100 * (delay_saved - lam * planned_minutes) / baseline_delay.
This reproduces the saved ho_wgain_pct (lam 0.5) and ho_wgain_pct_strict (lam 1.0) columns exactly, so the lam slider
re-scores the SAME plans; it does not re-optimize them.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
THIN_DAYS = 8                       # regimes with fewer test days are flagged as indicative only
BLUE, ORANGE, GREY = "#2a6fbb", "#c8553d", "#8a8f98"

st.set_page_config(page_title="ORD retiming: price of slack", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data
def load_results():
    frames = []
    for f in sorted(REPORTS.glob("experiment_results_*.csv")):
        d = pd.read_csv(f)
        name = f.stem[len("experiment_results_"):]
        d["file"] = name
        d["rho"] = float(m.group(1)) if (m := re.search(r"_rho([\d.]+)", name)) else np.nan
        for c, default in (("k", 30), ("cap_mult", 1.0), ("cap_mult_eval", 1.0), ("min_share", 0.7)):
            d[c] = d[c].fillna(default) if c in d else default
        d["regime_weights"] = d["regime_weights"].fillna("default") if "regime_weights" in d else "default"
        frames.append(d)
    R = pd.concat(frames, ignore_index=True)
    R = R[R["ho_wgain_pct"].notna()].copy()
    R["plan_day"] = pd.to_datetime(R["plan_day"])
    R["saved_pct"] = 100 * R["ho_delay_saved_min"] / R["ho_base_delay_min"]
    R["planned_per_flight"] = R["ho_shift_total_min"] / R["ord_deps"]
    return R


def gain_at(df, lam_eval):
    return 100 * (df["ho_delay_saved_min"] - lam_eval * df["ho_shift_total_min"]) / df["ho_base_delay_min"]


@st.cache_data
def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = np.random.default_rng(seed).choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def curve(df, lam_eval):
    """One row per budget: mean daily values, bootstrap CI over days, break-even lam."""
    rows = []
    for B, g in df.groupby("budget_min_per_flight"):
        gain = gain_at(g, lam_eval)
        lo, hi = boot_ci(gain.to_numpy())
        rows.append(dict(budget=B, days=g["plan_day"].nunique(), planned=g["planned_per_flight"].mean(),
                         saved=g["saved_pct"].mean(), gain=gain.mean(), lo=lo, hi=hi,
                         pos=int((gain > 0).sum()),
                         breakeven=g["ho_delay_saved_min"].sum() / g["ho_shift_total_min"].sum()))
    return pd.DataFrame(rows)


R = load_results()
base = R[(R["mode"] == "unconditional") & R["rho"].isna() & (R["regime_weights"] == "default") & (R["split"] == "test")]

# ---------------------------------------------------------------- header
st.title("Retiming O'Hare departures")
st.info(
    "**How to read this.** Each plan pushes some ORD departures a few minutes later to cut *unplanned* delay. "
    "These are **held-out, model-based** scores (plans use training days only, scored on each test day's real delays) "
    "and an **upper bound on coordination gains**. The gain depends on **lam**, the cost of a planned minute relative "
    "to an unplanned one, which is an assumption: BTS has no passenger, crew or gate data to measure it."
)

# ---------------------------------------------------------------- view switch
view = st.sidebar.radio("View", ["Price of slack", "Day viewer"],
                        help="Price of slack reads the saved results. Day viewer solves and scores one held-out day live "
                             "(needs data/processed/ord_chains.parquet).")
if view == "Day viewer":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import day_viewer
    day_viewer.render_analyst()
    st.stop()
st.subheader("Price of slack: held-out results across all test days")

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Setting")
days_choice = st.sidebar.radio(
    "Test days", ["46 days (skips 2 storm days)", "All 48 days"],
    help="The runner skips plan days with under 70% of the median ORD departures: 2026-01-25 (snow) and "
         "2026-03-15 (thunderstorm). All 48 days is available for the default setting only.")
ms = 0.7 if days_choice.startswith("46") else 0.0
fam = base[np.isclose(base["min_share"], ms)]
k_opts = sorted(fam["k"].unique(), reverse=True)
k = st.sidebar.selectbox("Shift limit k (max minutes a flight moves)", k_opts, index=0)
fam = fam[fam["k"] == k]
cap_pairs = sorted({(a, b) for a, b in zip(fam["cap_mult"], fam["cap_mult_eval"])}, key=lambda t: (t[0] != 1.0 or t[1] != 1.0, t))
cap_label = lambda p: ("Plan and reality agree on capacity" if p == (1.0, 1.0) else
                       f"Plan assumes {p[0]:g}x capacity, real capacity is {p[1]:g}x")
cap_by_label = {cap_label(p): p for p in cap_pairs}
cap = cap_by_label[st.sidebar.selectbox("Capacity case", list(cap_by_label), index=0)]
fam = fam[(fam["cap_mult"] == cap[0]) & (fam["cap_mult_eval"] == cap[1])]
plan_lams = sorted(fam["lam"].unique())
plan_lam = st.sidebar.radio("Plans optimized for lam =", plan_lams, index=0, horizontal=True,
                            help="The lam used when the plan was built. 0.5 means the plan assumed a planned minute costs half "
                                 "an unplanned one.")
df = fam[fam["lam"] == plan_lam]
lam_eval = st.sidebar.slider("Score at lam =", 0.0, 1.5, 0.5, 0.05,
                             help="Cost of one planned minute relative to one unplanned minute when SCORING. 1.0 = equally bad. "
                                  "This re-scores the same plans; it does not rebuild them.")
budgets = sorted(df["budget_min_per_flight"].unique())
B_sel = st.sidebar.selectbox("Budget (avg planned min per ORD departure)", budgets,
                             index=min(1, len(budgets) - 1))
overlay = st.sidebar.checkbox("Overlay the default setting (k = 30, normal capacity, 46 days, lam 0.5 plans)", value=False)

st.sidebar.caption(f"{df['plan_day'].nunique()} test days in this setting. Source: reports/experiment_results_*.csv")

# ---------------------------------------------------------------- headline metrics
cv = curve(df, lam_eval)
sel = cv[cv["budget"] == B_sel].iloc[0]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(f"Net gain at lam {lam_eval:g}", f"{sel.gain:.2f}%", help=f"95% interval over days: {sel.lo:.2f}% to {sel.hi:.2f}%")
c2.metric("Unplanned delay saved", f"{sel.saved:.2f}%", help="Mean of daily percentages of the baseline delay.")
c3.metric("Planned minutes per flight", f"{sel.planned:.2f}")
c4.metric("Break-even lam", f"{sel.breakeven:.2f}",
          help="Unplanned minutes saved per planned minute (pooled over days). Above this cost for a planned minute, the plan loses.")
c5.metric("Days with a positive gain", f"{int(sel.pos)} of {int(sel.days)}")
st.caption(f"95% interval for the net gain: {sel.lo:.2f}% to {sel.hi:.2f}% (bootstrap over test days). "
           f"**Break-even lam {sel.breakeven:.2f}** means each planned minute saves about {sel.breakeven:.2f} unplanned minutes, "
           f"so the plan only pays while a planned minute costs less than that.")

# ---------------------------------------------------------------- curves
left, right = st.columns(2)

if overlay:
    dflt = base[np.isclose(base["min_share"], 0.7) & (base["k"] == 30) & (base["cap_mult"] == 1.0)
                & (base["cap_mult_eval"] == 1.0) & (base["lam"] == 0.5)]
    cv0 = curve(dflt, lam_eval)

with left:
    st.subheader("Delay saved vs planned minutes")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cv["planned"], y=cv["saved"], mode="lines+markers", name="selected",
                             line=dict(color=BLUE), text=[f"budget {b:g}" for b in cv["budget"]], hovertemplate="%{text}<br>%{x:.2f} planned min/flight<br>%{y:.2f}% saved<extra></extra>"))
    if overlay:
        fig.add_trace(go.Scatter(x=cv0["planned"], y=cv0["saved"], mode="lines+markers", name="default",
                                 line=dict(color=GREY, dash="dot")))
    fig.update_layout(xaxis_title="Planned minutes per ORD departure", yaxis_title="Unplanned delay saved (% of baseline)",
                      height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader(f"Net gain at lam {lam_eval:g}")
    fig = go.Figure()
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.add_trace(go.Scatter(x=cv["planned"], y=cv["gain"], mode="lines+markers", name="selected", line=dict(color=ORANGE),
                             error_y=dict(type="data", symmetric=False, array=cv["hi"] - cv["gain"], arrayminus=cv["gain"] - cv["lo"]),
                             text=[f"budget {b:g}" for b in cv["budget"]],
                             hovertemplate="%{text}<br>%{x:.2f} planned min/flight<br>%{y:.2f}% net gain<extra></extra>"))
    if overlay:
        fig.add_trace(go.Scatter(x=cv0["planned"], y=cv0["gain"], mode="lines+markers", name="default", line=dict(color=GREY, dash="dot")))
    fig.update_layout(xaxis_title="Planned minutes per ORD departure", yaxis_title="Net gain (% of baseline), 95% interval",
                      height=380, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- dependence on lam
st.subheader("How the answer depends on the cost of a planned minute")
lams = np.round(np.arange(0.0, 1.51, 0.05), 2)
fig = go.Figure()
fig.add_hline(y=0, line_color="black", line_width=1)
for B in budgets:
    g = df[df["budget_min_per_flight"] == B]
    fig.add_trace(go.Scatter(x=lams, y=[gain_at(g, l).mean() for l in lams], mode="lines", name=f"budget {B:g}"))
fig.add_vline(x=lam_eval, line_dash="dot", line_color=GREY)
fig.update_layout(xaxis_title="Cost of a planned minute relative to an unplanned one (lam)",
                  yaxis_title="Net gain (% of baseline)", height=360, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)
st.caption("Each line is one budget; where it crosses zero is that plan's break-even lam. The same plans are re-scored at every lam "
           "(they were built for lam " + f"{plan_lam:g}" + "). Left of the crossing the plan helps; right of it, the plan costs more than it saves.")

# ---------------------------------------------------------------- by regime
st.subheader(f"By weather regime (budget {B_sel:g}, lam {lam_eval:g})")
g = df[df["budget_min_per_flight"] == B_sel].copy()
g["gain"] = gain_at(g, lam_eval)
rg = g.groupby("regime").agg(days=("plan_day", "nunique"), gain=("gain", "mean"), saved=("saved_pct", "mean"),
                              positive=("gain", lambda s: int((s > 0).sum()))).reset_index()
order = ["calm", "high wind", "low vis / ceiling", "snow / freezing", "thunderstorm"]
rg["o"] = rg["regime"].map({r: i for i, r in enumerate(order)})
rg = rg.sort_values("o").drop(columns="o")
rg["note"] = np.where(rg["days"] < THIN_DAYS, "few days: indicative only", "")
fig = go.Figure(go.Bar(x=rg["regime"], y=rg["gain"], marker_color=[GREY if d < THIN_DAYS else BLUE for d in rg["days"]],
                       text=[f"{v:.2f}%<br>{d} days" for v, d in zip(rg["gain"], rg["days"])], textposition="outside"))
fig.update_layout(yaxis_title="Net gain (% of baseline)", height=340, margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)
st.dataframe(rg.rename(columns={"gain": f"net gain at lam {lam_eval:g} (%)", "saved": "delay saved (%)", "positive": "days positive"}).round(2),
             hide_index=True, use_container_width=True)
st.caption(f"Grey bars have fewer than {THIN_DAYS} test days. Thunderstorm days benefit least: retiming cannot recover capacity "
           "that weather removed.")

# ---------------------------------------------------------------- other checks
with st.expander("Other checks (default setting: budget 2, lam 0.5 plans, 46 days)"):
    def b2(name):
        d = R[(R["file"] == name) & (R["lam"] == 0.5) & (R["budget_min_per_flight"] == 2.0)]
        return d

    chk = []
    for label, name in (("Team regime weights", "unconditional"), ("Equal weights per regime", "unconditional_wuniform"),
                        ("Storm-heavy weights (thunderstorm and snow x3)", "unconditional_wstormy"),
                        ("Carrier fairness cap (rho 1.5)", "unconditional_rho1.5")):
        d = b2(name)
        if len(d):
            chk.append(dict(check=label, days=d["plan_day"].nunique(), gain_lam_0_5=d["ho_wgain_pct"].mean(),
                            equal_cost_view=d["ho_wgain_pct_strict"].mean()))
    st.dataframe(pd.DataFrame(chk).round(2), hide_index=True, use_container_width=True)
    loo = R[(R["file"] == "unconditional_loo-train") & (R["lam"] == 0.5) & (R["budget_min_per_flight"] == 2.0)]
    if len(loo):
        st.markdown("**Leave-one-day-out on training days** (not a pure held-out test; capacity profiles use all training days):")
        t = loo.groupby("regime").agg(days=("plan_day", "nunique"), gain_lam_0_5=("ho_wgain_pct", "mean")).round(2).reset_index()
        st.dataframe(t, hide_index=True, use_container_width=True)
    ra = R[(R["file"] == "regime-aware") & (R["lam"] == 0.5)]
    de = R[(R["file"] == "unconditional") & (R["lam"] == 0.5) & (R["budget_min_per_flight"] == 5.0)]
    if len(ra) and len(de):
        st.markdown(f"**Regime-aware planning** (perfect knowledge of the regime), budget 5, lam 0.5: "
                    f"{ra['ho_wgain_pct'].mean():.2f}% against {de['ho_wgain_pct'].mean():.2f}% without it.")

st.caption("Model-based results; BTS has no crew, maintenance, gate or passenger data. The model's zero-shift delay is on average "
           "7.5% below the real delay on the test days. See README.md for the full limitations.")

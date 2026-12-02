"""ORD schedule retiming: the coordinator dashboard.

Run from the repo root:   streamlit run app/dashboard.py

Four screens, one question each:
  1. The answer          - does a small, planned retiming of ORD departures pay? (reads reports/, no solving)
  2. One day, step by step - the schedule, the recommendation (with a plan download), and a replay against what happened
                            (solves the day live; needs data/processed/ord_chains.parquet, otherwise falls back to saved plans)
  3. What could go wrong - storm days and a wrong capacity estimate
  4. Plan a future day   - pretend it is the evening before: plan from earlier months only, forecast the outcome, then reveal
                            what actually happened (needs backtest/chrono/, see src/build_chrono_split.py)

Every number is held-out: plans use training days only and are scored on each test day's realized delays. Results are
model-based and an upper bound on coordination gains. The analyst version with every setting is app/analyst_dashboard.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT_BT = Path(__file__).resolve().parent.parent / "backtest" / "chrono"
import charts as CH  # noqa: E402
import common as C  # noqa: E402
import day_viewer as DV  # noqa: E402
import forecast as FC  # noqa: E402

st.set_page_config(page_title="ORD schedule retiming", layout="wide")

# ------------------------------------------------------------------ header and the three controls
st.title("Can small schedule changes cut delay at O'Hare?")
st.markdown(
    "Moving some ORD departures a few minutes later spreads them out of the busiest minutes at the runway, which shortens the "
    "departure queue (and gives a little more slack to aircraft). This tool shows what that would have achieved on **held-out days** "
    "of 2026, and what it costs in planned schedule change.")

c1, c2 = st.columns(2)
lam = c1.slider("How costly is a planned minute, compared with an unplanned one?", 0.0, 1.5, 0.5, 0.05,
                help="0.5 = half as costly (passengers, crews and gates can plan around a published change). "
                     "1.0 = equally costly. This is an assumption: the data cannot measure it.")
budget = c2.select_slider("How much schedule change? (average minutes per ORD departure)", [1.0, 2.0, 3.0, 5.0], value=2.0)

# ------------------------------------------------------------------ advanced settings (collapsed)
R = C.load_results()
with st.sidebar.expander("Advanced settings", expanded=False):
    st.caption("Defaults reproduce the headline results.")
    all48 = st.checkbox("Include the 2 storm days the runner skips (48 days)", value=False, key="all48",
                        help="The runner skips days with under 70% of the median ORD departures: 2026-01-25 and 2026-03-15.")
    ms = 0.0 if all48 else 0.7
    k = st.selectbox("Longest any flight may move (minutes)", C.available_k(R, ms), index=0, key="k")
    lams_avail = sorted(C.family(R, ms, k, plan_lam=None)["lam"].unique())
    plan_lam = st.radio("Plans were built assuming a planned minute costs", lams_avail, index=0, horizontal=True, key="plan_lam",
                        help="The slider above re-scores these same plans. For the live one-day plan this is the cost it is built for.")
    st.markdown("**Live one-day plan only**")
    cap_plan = st.select_slider("Capacity the plan assumes (x the estimate)", [0.8, 0.9, 1.0, 1.1, 1.2], value=1.0, key="cap_plan")
    cap_eval = st.select_slider("Capacity in reality (x the estimate)", [0.8, 0.9, 1.0, 1.1, 1.2], value=1.0, key="cap_eval")
    fair = st.checkbox("Carrier fairness cap (1.5x)", value=False, key="fair")
    same_regime = st.checkbox("Plan from days with the same weather", value=False, key="same_regime",
                              help="A perfect-forecast upper bound; it did not help in the results.")
    seed = st.selectbox("Scenario draw", list(range(10)), index=0, key="seed",
                        help="The plan uses 3 sampled training days per regime; another draw gives a slightly different plan.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · The answer", "2 · One day, step by step", "3 · What could go wrong", "4 · Plan a future day"])


# ------------------------------------------------------------------ screen 1
def screen_answer():
    df = C.family(R, ms, k, (1.0, 1.0), plan_lam)
    s = C.budget_summary(df, budget, lam)
    if s is None:
        st.warning("No saved results for this combination.")
        return
    if s["gain"] > 0:
        st.markdown(
            f"### At a cost of {lam:g} per planned minute, the plan nets a **{s['gain']:.1f}% cut in unplanned delay**")
        st.markdown(
            f"Spending **{s['planned']:.1f} planned minutes per flight** avoids **{s['saved_pct']:.1f}%** of unplanned delay. "
            f"The net benefit is {s['gain']:.2f}% (95% interval {s['lo']:.2f}% to {s['hi']:.2f}%), positive on "
            f"**{s['positive']} of {s['days']}** test days.")
    else:
        st.markdown(f"### At a cost of {lam:g} per planned minute, the plan **does not pay**")
        st.markdown(f"It avoids {s['saved_pct']:.1f}% of unplanned delay but spends {s['planned']:.1f} planned minutes per flight, "
                    f"a net {s['gain']:.2f}% (95% interval {s['lo']:.2f}% to {s['hi']:.2f}%). The break-even cost is {s['breakeven']:.2f}.")

    plans = C.load_plan_file(plan_lam, budget) if k == 30 else None
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Net gain", f"{s['gain']:.2f}%")
    m2.metric("Unplanned delay avoided", f"{s['saved_pct']:.2f}%")
    if plans is not None:
        moved = plans["shift_min"] > 0
        m3.metric("Departures moved", f"{100 * moved.mean():.0f}%", help=f"Average move among those: {plans.loc[moved, 'shift_min'].mean():.0f} minutes")
    else:
        m3.metric("Planned minutes per flight", f"{s['planned']:.2f}")
    m4.metric("Break-even cost", f"{s['breakeven']:.2f}",
              help="Each planned minute avoids about this many unplanned minutes. Above this cost, the plan loses.")

    a, b = st.columns([2, 3])
    with a:
        st.markdown("**An average day, in aircraft-minutes**")
        st.plotly_chart(CH.ledger(s["saved_min_day"], s["planned_min_day"], lam), use_container_width=True)
        st.caption(f"Baseline: about {s['base_min_day']:,.0f} unplanned aircraft-minutes a day (every leg of the aircraft that touch "
                   f"ORD, plus the modeled departure queue). At the headline setting most of the saving is a shorter ORD departure "
                   f"queue (see screen 2), which is a modeled quantity that depends on the capacity estimate.")
    with b:
        st.markdown("**How the answer depends on that cost**")
        lams = np.round(np.arange(0.0, 1.61, 0.05), 2)
        gains = {B: np.array([C.gain_at(df[df["budget_min_per_flight"] == B], l).mean() for l in lams])
                 for B in sorted(df["budget_min_per_flight"].unique())}
        st.plotly_chart(CH.breakeven(dict(lams=lams, gain=gains), lam, budget, s["breakeven"]), use_container_width=True)
        st.caption(f"Each planned minute avoids about **{s['breakeven']:.2f}** unplanned minutes, so retiming is close to a one-for-one "
                   f"swap. It pays only while a planned minute costs less than that.")

    st.markdown("### When does the model add slack?")
    hp = plans if plans is not None else C.load_plan_file(0.5, 2.0)
    if hp is None:
        st.info("The saved plan files could not be read (they need pyarrow 26 or later), so this chart is not shown.")
    else:
        st.plotly_chart(CH.slack_heatmap(hp, C.day_index()), use_container_width=True)
        st.caption("Each column is a test day, each row an hour; darker means the plan moves flights in that hour later by more. "
                   "The pattern is nearly the same in every weather regime: mostly the morning bank. In practice it is a standing "
                   "schedule adjustment, not a storm response.")


# ------------------------------------------------------------------ screen 2
def to_csv(f, day):
    out = pd.DataFrame({"date": str(pd.Timestamp(day).date()), "carrier": f["carrier"].astype(str),
                        "flight": f["carrier"].astype(str) + f["flightnum"].astype(int).astype(str),
                        "origin": f["origin"], "dest": f["dest"],
                        "scheduled_time": f["t"].map(C.hhmm), "recommended_time": (f["t"] + f["shift_min"]).map(C.hhmm),
                        "shift_minutes": f["shift_min"].astype(int), "moved": f["shift_min"] > 0})
    return out.sort_values(["scheduled_time", "carrier"]).to_csv(index=False).encode()


def screen_day():
    problem = DV.data_problem()
    live = problem is None
    di = C.day_index()
    test = di[di["split"] == "test"].sort_values("date")
    if live:
        ctx = DV.load_context()
        counts, min_ops, info = ctx["ord_counts"], ctx["min_ops"], ctx["info"]
    else:
        st.info(f"Live planning is not available here ({problem}) so this screen shows the saved plans only: the schedule and "
                "the recommendation, without the replay. Everything else works.")

    def label(row):
        d = row["date"]
        txt = f"{d:%a %b %d, %Y} · {row['regime']}"
        if live and counts.get(d, 0) < min_ops:
            txt += " · skipped in the 46-day results"
        return txt

    labels = {label(r): r["date"] for _, r in test.iterrows()}
    default = next((l for l, d in labels.items() if "thunderstorm" in l and "skipped" not in l), list(labels)[0])
    day = labels[st.selectbox("Pick a held-out test day", list(labels), index=list(labels).index(default), key="day")]
    st.caption("A test day was never used to build any plan. The plan below uses only that day's published schedule and delay "
               "patterns from other days of the same season.")

    if live:
        res = DV.solve_cached(str(day.date()), budget, plan_lam, k, cap_plan, cap_eval, 1.5 if fair else None, same_regime, seed)
        s, f = res["summary"], res["flights"]
    else:
        p = C.load_plan_file(plan_lam, budget)
        if p is None:
            st.warning("No saved plan for this setting, or the plan files cannot be read (they need pyarrow 26 or later).")
            return
        p = p[p["plan_day"] == day]
        f = p.rename(columns={"sched_dep_min": "t"})[["carrier", "flightnum", "origin", "dest", "t", "shift_min"]].copy()
        f["flightnum"] = f["flightnum"].astype(float)
        s = None
    n, moved = len(f), f[f["shift_min"] > 0]

    # ---- step 1
    st.markdown("## 1 · The schedule as published")
    if live:
        b15 = res["bank15"]
        rush = b15[(b15["minute"] >= 6 * 60) & (b15["minute"] < 22 * 60)]
        over = int((rush["scheduled"] > rush["capacity"] + 1e-9).sum())
        over_after = int((rush["after_plan"] > rush["capacity"] + 1e-9).sum())
        st.plotly_chart(CH.bank_chart(b15), use_container_width=True)
        st.caption(f"{n:,} ORD departures. **{over} of 64 daytime 15-minute windows** are scheduled above the capacity estimate "
                   f"(red bars; the estimate is an hourly rate divided by 4). After the plan (blue line) it is {over_after}. "
                   "The estimate is a proxy from realized hourly departures, not the true runway limit.")
    else:
        st.caption(f"{n:,} ORD departures. Hourly capacity comparison needs live planning.")

    # ---- step 2
    st.markdown("## 2 · The recommendation")
    if len(moved) == 0:
        st.markdown("The plan moves **no flights** on this day at this setting.")
    else:
        st.markdown(f"Move **{len(moved):,} of {n:,}** departures ({100 * len(moved) / n:.0f}%), by **{moved['shift_min'].mean():.0f} minutes** "
                    f"on average: **{int(f['shift_min'].sum()):,} planned minutes** in total.")
        fig = CH.swim_lanes(f)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Each arrow is one flight, from its scheduled time to the recommended time, grouped by carrier. Hover for the flight.")
        top = moved.sort_values(["shift_min", "t"], ascending=[False, True]).head(12)
        top = pd.DataFrame({"flight": top["carrier"].astype(str) + top["flightnum"].astype(int).astype(str), "to": top["dest"],
                            "scheduled": top["t"].map(C.hhmm), "recommended": (top["t"] + top["shift_min"]).map(C.hhmm),
                            "move (min)": top["shift_min"].astype(int)})
        st.markdown("**The biggest moves**")
        st.dataframe(top, hide_index=True, use_container_width=True)
    st.download_button("Download the retimed schedule for this day (CSV)", to_csv(f, day),
                       file_name=f"ord_retiming_plan_{pd.Timestamp(day).date()}.csv", mime="text/csv",
                       help="Every ORD departure that day with its scheduled time, the recommended time and the move.")

    # ---- step 3
    if not live:
        return
    st.markdown("## 3 · Replay against what actually happened")
    gain = 100 * (s["saved"] - lam * s["planned"]) / s["baseline"]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Unplanned delay, no plan", f"{s['baseline']:,.0f} min")
    r2.metric("With the plan", f"{s['baseline'] - s['saved']:,.0f} min", delta=f"−{s['saved']:,.0f}", delta_color="inverse")
    r3.metric("Planned minutes spent", f"{s['planned']:,.0f}")
    r4.metric(f"Net gain at cost {lam:g}", f"{gain:.2f}%")
    a, b = st.columns([3, 2])
    pt = res["parts"].assign(saved=lambda d: d["baseline"] - d["plan"])
    share_q = float(pt.loc[pt["part"] == "ORD departure queue", "saved"].sum() / max(pt["saved"].sum(), 1e-9))
    with a:
        st.markdown("**The modeled wait at the runway, with and without the plan**")
        st.plotly_chart(CH.queue_chart(res["queue"]), use_container_width=True)
        st.caption("The model treats the runway as a queue: more departures than the capacity estimate in a 5-minute window build a wait. "
                   "Moving flights out of the crowded minutes shortens it. The wait is modeled, not observed, so it depends on the "
                   "capacity estimate.")
    with b:
        st.markdown("**Where the saving lands**")
        st.plotly_chart(CH.where_saved(res["parts"]), use_container_width=True)
        st.caption(f"On this day **{100 * share_q:.0f}%** of the saving is the shorter ORD departure queue. Across the 46 test days at the "
                   "default setting it averages 83%; the ORD departures' own delay is about 10% and later legs about 7%.")
    ok = s["check_base"] < 1e-6 * max(s["baseline"], 1) and s["check_plan"] < 1e-6 * max(s["baseline"], 1)
    st.caption("This is one day with one draw of 3 sampled scenario days per regime, so single-day numbers are noisy "
               "(try another draw under Advanced settings). The first screen averages over all test days. "
               + ("The hourly figures match the model's own scorer exactly." if ok else "**Warning: the hourly figures do not match the model's scorer.**"))


# ------------------------------------------------------------------ screen 3
def screen_risks():
    base_ms0 = C.family(R, 0.0, 30, (1.0, 1.0), plan_lam)
    df = base_ms0[base_ms0["budget_min_per_flight"] == budget]
    skipped = sorted(set(base_ms0["plan_day"].dt.strftime("%Y-%m-%d")) - set(C.family(R, 0.7, 30, (1.0, 1.0), plan_lam)["plan_day"].dt.strftime("%Y-%m-%d")))
    st.markdown("### Every test day")
    if df.empty:
        st.info("No saved results for the all-days setting.")
    else:
        st.plotly_chart(CH.every_day(df, lam, skipped), use_container_width=True)
        bad = df.assign(gain=C.gain_at(df, lam))
        top3 = bad.nlargest(max(len(bad) // 5, 1), "ho_base_delay_min")["gain"].mean()
        rest = bad.drop(bad.nlargest(max(len(bad) // 5, 1), "ho_base_delay_min").index)["gain"].mean()
        st.caption(f"All {df['plan_day'].nunique()} test days, including the two storm days the runner skips. The plan helps most on "
                   f"ordinary days: the 20% of days with the most delay net **{top3:.1f}%** on average, the rest **{rest:.1f}%**. "
                   "Retiming cannot recover capacity that weather removed.")

    ch = C.load_chrono()
    st.markdown("### Does it hold going forward?")
    if ch is None:
        st.info("The forward-in-time backtest has not been run. Run `python src/build_chrono_split.py`, then the command in its docstring.")
    else:
        rnd = C.family(R, 0.0, 30, (1.0, 1.0), 0.5)
        chd = ch[ch["lam"] == 0.5]
        series = []
        for name, d in ((f"Random split ({rnd['plan_day'].nunique()} test days)", rnd),
                        (f"Forward in time ({chd['plan_day'].nunique()} test days: March and August)", chd)):
            rows = []
            for B in (1.0, 2.0, 3.0, 5.0):
                sm = C.budget_summary(d, B, lam)
                if sm:
                    rows.append(dict(budget=B, gain=sm["gain"], lo=sm["lo"], hi=sm["hi"]))
            series.append((name, rows))
        st.plotly_chart(CH.forward_check(series, lam), use_container_width=True)
        sm_c = C.budget_summary(chd, budget, lam)
        st.caption(f"In the forward test, plans use only the earlier months (January and February; June and July) and are scored on "
                   f"the next month, with scenario weights, capacity and minimum turnarounds also estimated from the earlier months only. "
                   f"At your setting the net gain is **{sm_c['gain']:.2f}%** (95% interval {sm_c['lo']:.2f}% to {sm_c['hi']:.2f}%), positive on "
                   f"{sm_c['positive']} of {sm_c['days']} days. It is one split of one year, and the test months are the harder ones "
                   "(more delay per day), so treat it as supporting evidence, not proof.")

    st.markdown("### What if the capacity estimate is wrong?")
    cases = []
    for name, cap in (("0.9× (less than estimated)", (1.0, 0.9)), ("1.0× (as estimated)", (1.0, 1.0)), ("1.2× (more than estimated)", (1.0, 1.2))):
        d = C.family(R, 0.7, 10, cap, 0.5)
        sm = C.budget_summary(d, budget, lam)
        if sm:
            cases.append((name, sm["breakeven"]))
    if cases:
        st.plotly_chart(CH.capacity_stress(cases, lam), use_container_width=True)
        worst = min(cases, key=lambda c: c[1])
        verdict = (f"At your cost of {lam:g}, the plan still pays in every case." if worst[1] > lam else
                   f"At your cost of {lam:g}, the plan **loses money if real capacity is {worst[0].split(' ')[0]} the estimate**.")
        st.caption("These are plans limited to 10-minute moves, scored when real capacity differs from what the plan assumed. "
                   "If the airport is less congested than assumed, the plan pads for delay that never happens. " + verdict +
                   " Our capacity estimate can understate real capacity, so the right-hand bar is a real exposure.")

    with st.expander("What this analysis does not cover"):
        st.markdown(
            "- **Passengers, crews, gates and airline response.** The unit here is aircraft delay minutes; none of these are in the data, "
            "and the model assumes airlines hit a retimed schedule.\n"
            "- **A future schedule.** Plans use each day's actual aircraft rotations and flights that operated, which a real planner would "
            "only know approximately. A forward-in-time backtest (above) gives similar results, but it is one split of one year.\n"
            "- **Precise results for rare weather.** Regimes other than calm have 4 to 8 test days.\n"
            "- **Delay understated.** The model's baseline is on average 7.5% below real delay, and the plan uses 3 sampled training days "
            "per regime.\n"
            "- **An upper bound.** The results assume the airlines coordinate fully.")


def future_results(res, day, outlook):
    """Sections 1 to 3 of the Plan a future day screen for one forecast result."""
    m, f = res["meta"], res["flights"]
    st.markdown("## 1 · The plan")
    n, moved = len(f), f[f["shift_min"] > 0]
    st.markdown(f"Built from {m['n_plan_days']} sampled days between {m['train_start']} and {m['train_end']}. "
                f"Move **{len(moved):,} of {n:,}** departures ({100 * len(moved) / max(n, 1):.0f}%), by **{moved['shift_min'].mean() if len(moved) else 0:.0f} minutes** "
                f"on average: **{int(f['shift_min'].sum()):,} planned minutes** in total.")
    if len(moved):
        st.plotly_chart(CH.swim_lanes(f), use_container_width=True)
    st.download_button("Download the retimed schedule for this day (CSV)", to_csv(f, day), file_name=f"ord_retiming_plan_{m['day']}.csv",
                       mime="text/csv", key="future_dl")

    st.markdown("## 2 · What to expect")
    sm = FC.summarize(res["draws"], lam, outlook)
    if sm["n"] == 0:
        st.warning("No unseen earlier days have that weather: the few there are were used to build the plan itself. "
                   "Choose \"No forecast\" or another outlook to see a forecast.")
        return
    if sm["n"] < 5:
        st.warning(f"Only {sm['n']} earlier days match that weather, so this forecast is rough.")
    reveal = st.checkbox("Reveal what actually happened", value=False, key=f"future_reveal_{m['day']}")
    a = res["actual"]
    actual = FC._gain(a["saved"], a["planned"], a["base"], lam) if reveal else None
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Typical net gain", f"{sm['p50']:.2f}%")
    e2.metric("Likely range (10% to 90%)", f"{sm['p10']:.1f}% to {sm['p90']:.1f}%")
    e3.metric("Chance the plan loses money", f"{100 * sm['p_loss']:.0f}%", help="Share of simulated days where the net gain at your cost is below zero.")
    e4.metric("Days simulated", f"{sm['n']}")
    st.plotly_chart(CH.forecast_hist(sm["gain"], sm["p10"], sm["p50"], sm["p90"], lam, actual), use_container_width=True)
    st.caption(f"Each bar counts earlier days: the plan is applied to this day's schedule under that day's delays and weather. "
               f"Shaded band = the middle 80%. {'Weather outlook applied: ' + outlook + '. ' if outlook else 'No weather information is used. '}"
               "Green = the plan pays at your cost, red = it loses.")
    dg = res["draws"].assign(gain=lambda d: FC._gain(d["saved"], d["planned"], d["base"], lam))
    st.markdown("**The same simulation by weather**")
    st.plotly_chart(CH.forecast_by_weather(dg), use_container_width=True)
    st.caption("What the plan nets if the day turns out like each kind of earlier day (number of days in brackets). Stormy weather pulls the "
               "outcome down. Knowing the weather helps the forecast only modestly overall (see the reliability check below), partly because there are few earlier storm days.")

    if reveal:
        st.markdown("## 3 · What actually happened")
        pct = 100 * float((sm["gain"] < actual).mean())
        st.markdown(f"On **{m['day']}** the weather regime was **{m['regime']}** and the plan netted **{actual:.2f}%** at your cost. "
                    f"That is below {pct:.0f}% of the simulated days (the forecast's typical value was {sm['p50']:.2f}%).")
        if outlook is None and m["regime"] != "calm" and pct < 30:
            st.caption("With no weather information the forecast is climatological, so a stormy day tends to land below it. Select the weather outlook above to see the weather-specific forecast.")


def screen_future():
    st.markdown("### Pretend it is the evening before")
    st.markdown("Pick a day in March or August. The planner sees **only that day's published schedule and the earlier months** "
                "(January and February for March; June and July for August). It builds the plan, then simulates how the plan would do under "
                "every unseen delay pattern from those earlier months. Only afterwards do you reveal what actually happened.")
    problem = FC.chrono_problem()
    if problem:
        st.warning(f"This screen needs the forward-in-time inputs and the full flight data: {problem}")
        return
    days = FC.chrono_days()
    test = days[days["split"] == "test"].sort_values("date")
    labels = {f"{d:%a %b %d, %Y}": d for d in test["date"]}
    c1, c2 = st.columns(2)
    day = labels[c1.selectbox("Day to plan", list(labels), index=list(labels).index("Sun Mar 15, 2026") if "Sun Mar 15, 2026" in labels else 0,
                              key="future_day")]
    season = test.loc[test["date"] == day, "season"].iloc[0]
    train_counts = days[(days["split"] == "train") & (days["season"] == season)]["regime"].value_counts()
    opts = {"No forecast: any weather": None}
    opts.update({f"{r} ({int(train_counts[r])} earlier days)": r for r in C.REGIME_ORDER if r in train_counts.index})
    outlook = opts[c2.selectbox("Weather outlook for that day", list(opts), key="future_outlook",
                                help="Narrows the simulation to earlier days with that weather. It shifts the forecast most for storms, but there are few earlier storm days.")]
    key = (str(day.date()), budget, plan_lam, k, seed)
    if st.button("Plan this day", type="primary", key="plan_btn"):
        st.session_state["future_key"] = key
    if st.session_state.get("future_key") != key:
        st.info("Choose a day and press **Plan this day**. Changing the day, the amount of schedule change or the advanced settings needs a new run; "
                "the cost slider and the weather outlook update instantly.")
    else:
        future_results(FC.forecast_cached(*key), day, outlook)

    st.markdown("## How reliable is this kind of forecast?")
    cal_f = ROOT_BT / "reports" / "forecast_calibration.csv"
    if not cal_f.exists():
        st.info("Run `python src/forecast_calibration.py` to score the forecast on all 62 forward-in-time test days.")
        return
    cal = pd.read_csv(cal_f)
    sl = 0.5 if lam < 0.75 else 1.0
    cal = cal[cal["score_lam"] == sl]
    inside = ((cal["realized"] >= cal["p10"]) & (cal["realized"] <= cal["p90"])).mean()
    inside_r = ((cal["realized"] >= cal["p10_reg"]) & (cal["realized"] <= cal["p90_reg"])).mean()
    st.plotly_chart(CH.calibration_band(cal, sl), use_container_width=True)
    ins = (cal["realized"] >= cal["p10"]) & (cal["realized"] <= cal["p90"])
    calm, storm = cal["regime"] == "calm", cal["regime"] == "thunderstorm"
    bias = (cal["p50"] - cal["realized"]).mean()
    st.caption(f"Every March and August test day, planned from the earlier months only (budget 2, shown for cost {sl:g}). "
               f"The real outcome fell inside the 80% band on **{100 * inside:.0f}%** of days with no weather information ({100 * inside_r:.0f}% "
               f"when the day's weather regime was known in advance), so the band is a little too narrow. By weather: **{100 * ins[calm].mean():.0f}%** "
               f"inside on calm days ({int(calm.sum())}) but only **{100 * ins[storm].mean():.0f}%** on thunderstorm days ({int(storm.sum())}). "
               f"On average the typical forecast is {bias:+.2f} points above the real outcome, so treat it as slightly optimistic"
               + (", and more so at equal cost, where the gains are small and the forecast is clearly too high." if sl >= 1.0 else ".")
               + " It is one split of one year, and the schedule and aircraft rotations are taken from the day itself, which a real planner would only know approximately.")


with tab1:
    screen_answer()
with tab2:
    screen_day()
with tab3:
    screen_risks()
with tab4:
    screen_future()

with st.expander("Terms"):
    st.markdown(
        "- **Planned minute:** a minute a departure is moved later in the published schedule.\n"
        "- **Unplanned delay:** delay beyond the schedule, which passengers and crews cannot plan around.\n"
        "- **Cost of a planned minute:** how bad a planned minute is relative to an unplanned one (the slider). Retiming only pays if it is cheaper.\n"
        "- **Break-even cost:** the cost at which the plan stops paying; about the number of unplanned minutes each planned minute avoids.\n"
        "- **Held-out:** the plan is built without ever seeing the day it is scored on.")
st.caption("Model-based results on BTS flight data and KORD weather, Jan–Mar and Jun–Aug 2026. An upper bound on coordination gains.")

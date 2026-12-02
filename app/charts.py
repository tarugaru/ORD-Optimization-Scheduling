"""Plotly figure builders for the coordinator dashboard. Pure functions: data in, figure out.

Colour language (used everywhere): grey = no plan / as scheduled, blue = with the plan, green = delay avoided,
red = cost or over capacity.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from common import REGIME_ORDER, hhmm

GREY, BLUE, GREEN, RED, INK = "#9aa0a8", "#2a6fbb", "#2f8f5b", "#c8553d", "#1f2933"
FONT = dict(family="Inter, Helvetica, Arial, sans-serif", size=14, color=INK)


def _style(fig, height=380, **kw):
    opts = dict(template="plotly_white", height=height, font=FONT, margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", y=1.1, x=0))
    opts.update(kw)
    fig.update_layout(**opts)
    return fig


# ------------------------------------------------------------------ screen 1: the answer
def ledger(saved_min, planned_min, lam):
    """Waterfall of an average day: unplanned minutes avoided, minus the cost of the planned minutes, equals the net."""
    cost = lam * planned_min
    net = saved_min - cost
    fig = go.Figure(go.Waterfall(
        x=["Unplanned delay avoided", f"Cost of {planned_min:,.0f} planned minutes", "Net benefit"],
        y=[saved_min, -cost, net], measure=["relative", "relative", "total"],
        text=[f"+{saved_min:,.0f}", f"−{cost:,.0f}", f"{net:+,.0f}"], textposition="outside",
        increasing=dict(marker=dict(color=GREEN)), decreasing=dict(marker=dict(color=RED)),
        totals=dict(marker=dict(color=BLUE if net >= 0 else RED)), connector=dict(line=dict(color=GREY, width=1))))
    fig.update_yaxes(title="Aircraft-minutes per average day", rangemode="tozero")
    return _style(fig, height=360, showlegend=False)


def breakeven(curves, lam_now, budget_now, breakeven_now):
    """Net gain against the cost of a planned minute, one line per budget; green zone = the plan pays."""
    lams = curves["lams"]
    top = max(np.nanmax(v) for v in curves["gain"].values()) * 1.15
    bot = min(np.nanmin(v) for v in curves["gain"].values()) * 1.1
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=top, fillcolor=GREEN, opacity=0.07, line_width=0)
    fig.add_hrect(y0=bot, y1=0, fillcolor=RED, opacity=0.07, line_width=0)
    shades = {1: "#a9c4e4", 2: "#6f9fd6", 3: "#3e7cc2", 5: "#1c4f8c"}
    for b, y in curves["gain"].items():
        sel = b == budget_now
        fig.add_trace(go.Scatter(x=lams, y=y, mode="lines", name=f"{b:g} min per flight",
                                 line=dict(color=shades.get(b, BLUE), width=5 if sel else 2.5),
                                 hovertemplate="cost %{x:.2f}<br>net gain %{y:.2f}%<extra>" + f"{b:g} min/flight</extra>"))
    yn = curves["gain"][budget_now]
    here = float(np.interp(lam_now, lams, yn))
    fig.add_trace(go.Scatter(x=[lam_now], y=[here], mode="markers", name="your setting",
                             marker=dict(size=15, color=INK, line=dict(color="white", width=2))))
    if breakeven_now and lams[0] <= breakeven_now <= lams[-1]:
        fig.add_vline(x=breakeven_now, line_dash="dash", line_color=INK, line_width=1.5)
        fig.add_annotation(x=breakeven_now, y=top * 0.93, text=f"break-even {breakeven_now:.2f}", showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=13))
    fig.add_annotation(x=lams[0], y=top, text="the plan pays", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(color=GREEN, size=13))
    fig.add_annotation(x=lams[0], y=bot, text="the plan costs more than it saves", showarrow=False, xanchor="left",
                       yanchor="bottom", font=dict(color=RED, size=13))
    fig.update_xaxes(title="Cost of a planned minute, relative to an unplanned one")
    fig.update_yaxes(title="Net gain (% of unplanned delay)", range=[bot, top], zeroline=True, zerolinecolor=INK)
    return _style(fig, height=420)


def slack_heatmap(plans, day_idx):
    """When does the model add slack? Mean shift per scheduled hour for every test day, grouped by weather regime."""
    p = plans.merge(day_idx[["date", "regime"]], left_on="plan_day", right_on="date")
    p["hour"] = (p["sched_dep_min"] // 60).astype(int)
    p = p[(p["hour"] >= 5) & (p["hour"] <= 23)]
    days = (p[["plan_day", "regime"]].drop_duplicates()
            .assign(o=lambda d: d["regime"].map({r: i for i, r in enumerate(REGIME_ORDER)}))
            .sort_values(["o", "plan_day"]).reset_index(drop=True))
    z = p.pivot_table(index="hour", columns="plan_day", values="shift_min", aggfunc="mean").reindex(columns=days["plan_day"])
    hours = list(z.index)
    text = np.array([[f"{d.date()} · {r}" for d, r in zip(days["plan_day"], days["regime"])] for _ in hours])
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=list(range(len(days))), y=[f"{h:02d}:00" for h in hours], customdata=text,
                               colorscale=[[0, "#fbf3ec"], [0.35, "#f2b27c"], [1, "#a8391d"]], zmin=0,
                               colorbar=dict(title="avg shift<br>(min)"),
                               hovertemplate="%{customdata}<br>%{y}: %{z:.1f} min average shift<extra></extra>"))
    start = 0
    for r in REGIME_ORDER:
        n = int((days["regime"] == r).sum())
        if n:
            fig.add_vline(x=start - 0.5, line_color="white", line_width=3)
            fig.add_annotation(x=start + n / 2 - 0.5, y=1.0, yref="paper", text=f"{r} ({n})", showarrow=False, yanchor="bottom",
                               font=dict(size=12))
            start += n
    fig.update_xaxes(showticklabels=False, title="Test days, grouped by weather regime")
    fig.update_yaxes(autorange="reversed", title="Scheduled departure hour")
    return _style(fig, height=470, margin=dict(l=10, r=10, t=55, b=10))


# ------------------------------------------------------------------ screen 2: one day
def bank_chart(b):
    """Departures per 15 minutes against the capacity estimate (hourly estimate / 4); windows scheduled above it are red."""
    b = b[(b["minute"] >= 5 * 60) & (b["minute"] < 24 * 60)]
    x = (b["minute"] + 7.5) / 60
    over = b["scheduled"] > b["capacity"] + 1e-9
    fig = go.Figure()
    fig.add_trace(go.Bar(x=x, y=b["scheduled"], width=0.23, name="as scheduled",
                         marker_color=[RED if o else GREY for o in over], opacity=0.9,
                         customdata=[hhmm(m) for m in b["minute"]], hovertemplate="%{customdata}: %{y:.0f} departures<extra>as scheduled</extra>"))
    fig.add_trace(go.Scatter(x=x, y=b["after_plan"], name="after the plan", mode="lines", line=dict(color=BLUE, width=3, shape="hvh"),
                             hovertemplate="%{y:.0f} departures<extra>after the plan</extra>"))
    fig.add_trace(go.Scatter(x=x, y=b["capacity"], name="capacity estimate", mode="lines",
                             line=dict(color=INK, dash="dot", width=2, shape="hv")))
    fig.update_xaxes(title="Hour of day (ORD local)", dtick=2, range=[4.9, 24])
    fig.update_yaxes(title="ORD departures per 15 minutes")
    return _style(fig, height=380, barmode="overlay")


def swim_lanes(flights, top_n=8):
    """Every flight the plan moves, one lane per carrier: a short arrow from scheduled to new time."""
    f = flights[flights["shift_min"] > 0].copy()
    if f.empty:
        return None
    order = flights.groupby("carrier").size().sort_values(ascending=False).index[:top_n].tolist()
    f["lane"] = f["carrier"].where(f["carrier"].isin(order), "other")
    lanes = order + (["other"] if (f["lane"] == "other").any() else [])
    ypos = {c: len(lanes) - 1 - i for i, c in enumerate(lanes)}
    rng = np.random.default_rng(0)
    f["y"] = f["lane"].map(ypos) + rng.uniform(-0.3, 0.3, len(f))
    f["x0"], f["x1"] = f["t"] / 60, (f["t"] + f["shift_min"]) / 60
    sizes = sorted(f["shift_min"].unique())
    ramp = {s: c for s, c in zip([5, 10, 15, 20, 25, 30], ["#f4c27a", "#ee9a52", "#e0733a", "#c8553d", "#a23a31", "#7a2229"])}
    fig = go.Figure()
    for s in sizes:
        g = f[f["shift_min"] == s]
        xs, ys = [], []
        for a, b, y in zip(g["x0"], g["x1"], g["y"]):
            xs += [a, b, None]
            ys += [y, y, None]
        col = ramp.get(int(s), RED)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=3), name=f"{int(s)} min", hoverinfo="skip",
                                 legendgroup=str(s)))
        fig.add_trace(go.Scatter(x=g["x1"], y=g["y"], mode="markers", marker=dict(color=col, size=6, symbol="triangle-right"),
                                 showlegend=False, legendgroup=str(s),
                                 customdata=np.stack([g["carrier"].astype(str) + g["flightnum"].astype(int).astype(str), g["dest"],
                                                      g["x0"].map(lambda v: hhmm(v * 60)), g["x1"].map(lambda v: hhmm(v * 60))], axis=1),
                                 hovertemplate="%{customdata[0]} to %{customdata[1]}<br>%{customdata[2]} → %{customdata[3]}<extra></extra>"))
    fig.update_yaxes(tickvals=[ypos[c] for c in lanes], ticktext=lanes, range=[-0.6, len(lanes) - 0.4], title="Carrier")
    fig.update_xaxes(title="Time of day (scheduled → recommended)", dtick=2, range=[4.5, 24])
    return _style(fig, height=max(330, 48 * len(lanes) + 120), legend=dict(orientation="h", y=1.12, title="shift"))


def queue_chart(q):
    """The modeled wait at the ORD runway through the day, with and without the plan; the gap is most of the saving."""
    q = q[(q["minute"] >= 5 * 60) & (q["minute"] < 24 * 60)]
    x = q["minute"] / 60
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=q["wait_base"], name="no plan", mode="lines", line=dict(color=GREY, width=2.5, shape="hv")))
    fig.add_trace(go.Scatter(x=x, y=q["wait_plan"], name="with the plan", mode="lines", line=dict(color=BLUE, width=2.5, shape="hv"),
                             fill="tonexty", fillcolor="rgba(47,143,91,0.25)"))
    fig.update_xaxes(title="Hour of day (ORD local)", dtick=2)
    fig.update_yaxes(title="Modeled wait for a departure (minutes)", rangemode="tozero")
    return _style(fig, height=380)


def where_saved(parts):
    """Where the saving lands: ORD departures, the aircraft's later legs, or the ORD queue."""
    d = parts.assign(saved=parts["baseline"] - parts["plan"])
    fig = go.Figure(go.Bar(y=d["part"], x=d["saved"], orientation="h", marker_color=[BLUE, GREEN, GREY][:len(d)],
                           text=[f"{v:,.0f} min" for v in d["saved"]], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Unplanned minutes avoided", rangemode="tozero")
    return _style(fig, height=230, showlegend=False)


# ------------------------------------------------------------------ screen 3: what could go wrong
def every_day(df, lam_eval, skipped):
    """One dot per test day: how much unplanned delay it had and what the plan netted. Skipped storm days are labelled."""
    from common import gain_at
    d = df.copy()
    d["gain"] = gain_at(d, lam_eval)
    pal = {"calm": GREY, "high wind": "#7aa6d6", "low vis / ceiling": "#8e6bbf", "snow / freezing": "#4fb0c6", "thunderstorm": RED}
    fig = go.Figure()
    fig.add_hline(y=0, line_color=INK, line_width=1)
    for r in REGIME_ORDER:
        g = d[d["regime"] == r]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g["ho_base_delay_min"] / 1000, y=g["gain"], mode="markers", name=r,
                                 marker=dict(size=11, color=pal[r], line=dict(color="white", width=1)),
                                 customdata=g["plan_day"].dt.strftime("%Y-%m-%d"),
                                 hovertemplate="%{customdata}<br>%{x:.0f}k unplanned min<br>%{y:.2f}% net<extra>" + r + "</extra>"))
    for day in skipped:
        g = d[d["plan_day"] == pd.Timestamp(day)]
        if len(g):
            fig.add_annotation(x=float(g["ho_base_delay_min"].iloc[0]) / 1000, y=float(g["gain"].iloc[0]), text=f"{day[5:]}<br>skipped in<br>the 46-day results",
                               showarrow=True, arrowhead=2, ax=0, ay=-48, font=dict(size=11))
    fig.update_xaxes(title="Unplanned delay with no plan (thousand aircraft-minutes)")
    fig.update_yaxes(title="Net gain (% of unplanned delay)")
    return _style(fig, height=420)


def capacity_stress(cases, lam_now):
    """Break-even cost of a planned minute if real capacity differs from the estimate; red when it falls below yours."""
    names = [c[0] for c in cases]
    vals = [c[1] for c in cases]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=[GREEN if v > lam_now else RED for v in vals],
                           text=[f"{v:.2f}" for v in vals], textposition="outside"))
    fig.add_hline(y=lam_now, line_dash="dash", line_color=INK,
                  annotation_text=f"your cost: {lam_now:.2f}", annotation_position="top left")
    fig.update_xaxes(title="Real capacity compared with the estimate")
    fig.update_yaxes(title="Break-even cost of a planned minute", rangemode="tozero")
    return _style(fig, height=360, showlegend=False)


def forward_check(series, lam_now):
    """Net gain by budget for the random-split test days and the chronological (forward-in-time) test days, with 95% intervals."""
    fig = go.Figure()
    fig.add_hline(y=0, line_color=INK, line_width=1)
    offs = {0: -0.06, 1: 0.06}
    cols = [GREY, BLUE]
    for i, (name, rows) in enumerate(series):
        x = [r["budget"] + offs[i] for r in rows]
        fig.add_trace(go.Scatter(x=x, y=[r["gain"] for r in rows], mode="lines+markers", name=name,
                                 line=dict(color=cols[i], width=3), marker=dict(size=10),
                                 error_y=dict(type="data", symmetric=False, array=[r["hi"] - r["gain"] for r in rows],
                                              arrayminus=[r["gain"] - r["lo"] for r in rows]),
                                 hovertemplate="%{y:.2f}% net<extra>" + name + "</extra>"))
    fig.update_xaxes(title="Average schedule change (minutes per ORD departure)", tickvals=[1, 2, 3, 5])
    fig.update_yaxes(title=f"Net gain at cost {lam_now:g} (% of unplanned delay)")
    return _style(fig, height=380)


# ------------------------------------------------------------------ screen 4: plan a future day
_REGIME_COL = {"calm": GREY, "high wind": "#7aa6d6", "low vis / ceiling": "#8e6bbf", "snow / freezing": "#4fb0c6", "thunderstorm": RED}


def forecast_hist(gain, p10, p50, p90, lam, actual=None):
    """Distribution of the plan's net gain over every unseen delay pattern; red where the plan loses money."""
    gain = np.asarray(gain, float)
    lo, hi = min(gain.min(), 0) - 0.2, gain.max() + 0.2
    if actual is not None:
        lo, hi = min(lo, actual - 0.2), max(hi, actual + 0.2)
    edges = np.linspace(lo, hi, 26)
    counts, _ = np.histogram(gain, bins=edges)
    mid = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    fig.add_vrect(x0=p10, x1=p90, fillcolor=BLUE, opacity=0.10, line_width=0)
    fig.add_trace(go.Bar(x=mid, y=counts, width=(edges[1] - edges[0]) * 0.92, marker_color=[GREEN if m >= 0 else RED for m in mid],
                         name="simulated days", hovertemplate="%{x:.2f}% net: %{y} days<extra></extra>"))
    fig.add_vline(x=0, line_color=INK, line_width=1)
    fig.add_vline(x=p50, line_color=BLUE, line_width=3)
    fig.add_annotation(x=p50, y=1.0, yref="paper", text=f"typical {p50:.1f}%", showarrow=False, yanchor="bottom", font=dict(color=BLUE, size=13))
    fig.add_annotation(x=p10, y=0.92, yref="paper", text=f"10%: {p10:.1f}", showarrow=False, xanchor="right", font=dict(size=12, color=BLUE))
    fig.add_annotation(x=p90, y=0.92, yref="paper", text=f"90%: {p90:.1f}", showarrow=False, xanchor="left", font=dict(size=12, color=BLUE))
    if actual is not None:
        fig.add_vline(x=actual, line_color=INK, line_width=4, line_dash="dot")
        fig.add_annotation(x=actual, y=0.35, yref="paper", text=f"what actually<br>happened: {actual:.2f}%", showarrow=True, arrowhead=2,
                           ax=0, ay=-40, font=dict(size=13, color=INK), bgcolor="white", bordercolor=INK)
    fig.update_xaxes(title=f"Net gain at cost {lam:g} (% of unplanned delay)")
    fig.update_yaxes(title="Simulated days")
    return _style(fig, height=380, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))


def forecast_by_weather(draws_gain):
    """The same simulated outcomes, one row per weather regime: what the plan nets if tomorrow looks like that regime."""
    rng = np.random.default_rng(0)
    order = [r for r in REGIME_ORDER if r in set(draws_gain["regime"])]
    ypos = {r: len(order) - 1 - i for i, r in enumerate(order)}
    fig = go.Figure()
    fig.add_vline(x=0, line_color=INK, line_width=1)
    for r in order:
        g = draws_gain[draws_gain["regime"] == r]
        fig.add_trace(go.Scatter(x=g["gain"], y=ypos[r] + rng.uniform(-0.2, 0.2, len(g)), mode="markers",
                                 marker=dict(size=9, color=_REGIME_COL.get(r, GREY), opacity=0.6, line=dict(color="white", width=0.5)),
                                 hovertemplate="%{x:.2f}% net<extra>" + r + "</extra>", showlegend=False))
        fig.add_trace(go.Scatter(x=[g["gain"].mean()], y=[ypos[r]], mode="markers",
                                 marker=dict(size=17, color=INK, symbol="diamond", line=dict(color="white", width=2)), showlegend=False,
                                 hovertemplate=f"average {g['gain'].mean():.2f}% over {len(g)} days<extra>{r}</extra>"))
    fig.update_yaxes(tickvals=[ypos[r] for r in order], ticktext=[f"{r} ({int((draws_gain['regime'] == r).sum())})" for r in order],
                     range=[-0.6, len(order) - 0.4])
    fig.update_xaxes(title="Net gain (% of unplanned delay); diamond = average")
    return _style(fig, height=max(280, 60 * len(order) + 100), showlegend=False)


def calibration_band(df, lam):
    """For every forward-in-time test day: the forecast 80% band and where the real outcome landed (green = inside, red = outside)."""
    d = df.sort_values("plan_day").copy()
    d["x"] = pd.to_datetime(d["plan_day"])
    inside = (d["realized"] >= d["p10"]) & (d["realized"] <= d["p90"])
    xs, ys = [], []
    for x, a, b in zip(d["x"], d["p10"], d["p90"]):
        xs += [x, x, None]
        ys += [a, b, None]
    fig = go.Figure()
    fig.add_hline(y=0, line_color=INK, line_width=1)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(42,111,187,0.45)", width=6), name="forecast 80% band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=d["x"], y=d["p50"], mode="markers", marker=dict(size=6, color=BLUE, symbol="line-ew-open"), name="forecast typical",
                             hovertemplate="%{x|%b %d}: typical %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["x"], y=d["realized"], mode="markers", name="what actually happened",
                             marker=dict(size=9, color=[GREEN if i else RED for i in inside], line=dict(color="white", width=1)),
                             customdata=d["regime"], hovertemplate="%{x|%b %d} · %{customdata}<br>actual %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(title=f"Net gain at cost {lam:g} (%)")
    fig.update_xaxes(title="Test day")
    return _style(fig, height=380)

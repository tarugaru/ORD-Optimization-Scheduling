"""Shared data helpers for the coordinator dashboard (app/dashboard.py).

Everything here reads the saved results in reports/ (plus data/processed/day_index.csv). No solving.

Scoring at any cost of a planned minute: gain(lam) = 100 * (delay_saved - lam * planned_minutes) / baseline_delay.
This reproduces the saved ho_wgain_pct (lam 0.5) and ho_wgain_pct_strict (lam 1.0) columns exactly, so a lam slider
re-scores the SAME plans; it does not rebuild them.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
REGIME_ORDER = ["calm", "high wind", "low vis / ceiling", "snow / freezing", "thunderstorm"]
THIN_DAYS = 8                       # regimes with fewer test days are flagged as indicative only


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


def family(R, ms=0.7, k=30, cap=(1.0, 1.0), plan_lam=0.5):
    """One experiment family: held-out unconditional runs with the default weights and no fairness cap.
    plan_lam=None keeps every lam the plans were built for."""
    d = R[(R["mode"] == "unconditional") & R["rho"].isna() & (R["regime_weights"] == "default") & (R["split"] == "test")]
    d = d[np.isclose(d["min_share"], ms) & (d["k"] == k) & (d["cap_mult"] == cap[0]) & (d["cap_mult_eval"] == cap[1])]
    return d if plan_lam is None else d[d["lam"] == plan_lam]


def available_k(R, ms):
    d = R[(R["mode"] == "unconditional") & R["rho"].isna() & (R["regime_weights"] == "default") & (R["split"] == "test")]
    return sorted(d[np.isclose(d["min_share"], ms)]["k"].unique(), reverse=True)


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


def budget_summary(df, budget, lam_eval):
    """Mean daily values at one budget, with a bootstrap interval over days and the break-even lam."""
    g = df[df["budget_min_per_flight"] == budget]
    if g.empty:
        return None
    gain = gain_at(g, lam_eval)
    lo, hi = boot_ci(gain.to_numpy())
    return dict(days=int(g["plan_day"].nunique()), saved_pct=g["saved_pct"].mean(), planned=g["planned_per_flight"].mean(),
                gain=gain.mean(), lo=lo, hi=hi, positive=int((gain > 0).sum()),
                breakeven=g["ho_delay_saved_min"].sum() / g["ho_shift_total_min"].sum(),
                saved_min_day=g["ho_delay_saved_min"].mean(), planned_min_day=g["ho_shift_total_min"].mean(),
                base_min_day=g["ho_base_delay_min"].mean())


@st.cache_data
def day_index():
    d = pd.read_csv(ROOT / "data" / "processed" / "day_index.csv", parse_dates=["FlightDate"])
    return d.rename(columns={"FlightDate": "date"})


@st.cache_data
def load_plan_file(lam, budget):
    """A saved plan file (k = 30) as a DataFrame, or None if it is missing or cannot be read (needs pyarrow 26+)."""
    f = REPORTS / "plans" / f"plans_unconditional_lam{lam:g}_B{budget:g}.parquet"
    if not f.exists():
        return None
    try:
        p = pd.read_parquet(f)
    except Exception:
        return None
    p["plan_day"] = pd.to_datetime(p["plan_day"])
    return p


@st.cache_data
def load_chrono():
    """Held-out results of the chronological backtest (src/build_chrono_split.py), or None if it has not been run."""
    f = ROOT / "backtest" / "chrono" / "reports" / "experiment_results_unconditional_ms0.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["plan_day"] = pd.to_datetime(d["plan_day"])
    d["saved_pct"] = 100 * d["ho_delay_saved_min"] / d["ho_base_delay_min"]
    d["planned_per_flight"] = d["ho_shift_total_min"] / d["ord_deps"]
    return d


def hhmm(minutes):
    m = int(round(minutes))
    return f"{m // 60:02d}:{m % 60:02d}"

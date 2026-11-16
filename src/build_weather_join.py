"""Join hourly KORD weather onto the ORD files and define weather regimes.

Inputs : data/processed/ord_flights.parquet, data/ord_only_chains.parquet (from build_ord_data.py), data/raw/weather/*.csv
Outputs: data/processed/ord_weather_hourly.parquet  one row per ORD clock hour: flags + hourly regime + day regime
         data/ord_flights_wx.parquet      ord_flights + weather at the ORD hour of each movement
         data/ord_only_chains_wx.parquet  ord_only_chains + the same weather columns
Join key `wx_hour` = scheduled ORD-local hour of the movement: departures use scheduled departure,
arrivals use scheduled arrival (both in ORD local time, same clock as the IEM data pulled in America/Chicago).
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC, WXDIR = ROOT / "data" / "processed", ROOT / "data" / "raw" / "weather"

AP = "ORD"
WX = {"winter": (WXDIR / "ord_asos_2026q1.csv", "2026-01-01", "2026-04-01"),
      "summer": (WXDIR / "ord_asos_2026_jun_aug.csv", "2026-06-01", "2026-09-01")}
WX_COLS = ["ifr","lifr","snow","frz","tstorm","ts_overhead","rain","heat","wind","vsby","tmpf",
           "tstorm_prev_hr","wx_regime_hour","wx_regime_day","wx_missing"]

def hourly_weather(path, start, end):
    w = pd.read_csv(path, na_values=["", "M"]); w["valid"] = pd.to_datetime(w.valid)
    w = w[(w.valid >= start) & (w.valid < end)].copy(); w["hour"] = w.valid.dt.floor("h")
    ceil = np.full(len(w), np.inf)                         # ceiling = lowest BKN/OVC/VV layer (ft)
    for k in "123":
        m = w[f"skyc{k}"].isin(["BKN","OVC","VV"]); ceil = np.where(m, np.minimum(ceil, w[f"skyl{k}"].fillna(np.inf)), ceil)
    wxc = w.wxcodes.fillna("")
    w["ifr"] = (w.vsby < 3) | (ceil < 1000); w["lifr"] = (w.vsby < 1) | (ceil < 500)
    w["snow"] = wxc.str.contains("SN|SG|PL"); w["frz"] = wxc.str.contains("FZ")
    w["tstorm"] = wxc.str.contains("TS")                   # any TS group, incl. VCTS (in vicinity)
    w["ts_overhead"] = wxc.str.contains(r"(?<!VC)TS")      # TS at the station (not just VCTS)
    w["rain"] = wxc.str.contains("RA|DZ"); w["heat"] = w.tmpf >= 90
    w["wind"] = w[["sknt","gust"]].max(axis=1)             # kt, incl. gusts
    h = (w.groupby("hour").agg(ifr=("ifr","max"), lifr=("lifr","max"), snow=("snow","max"), frz=("frz","max"),
          tstorm=("tstorm","max"), ts_overhead=("ts_overhead","max"), rain=("rain","max"), heat=("heat","max"),
          wind=("wind","max"), vsby=("vsby","min"), tmpf=("tmpf","max"))
         .reindex(pd.date_range(start, pd.Timestamp(end) - pd.Timedelta(hours=1), freq="h")))
    h.index.name = "hour"; h["wx_missing"] = h.ifr.isna()
    for c in ["ifr","lifr","snow","frz","tstorm","ts_overhead","rain","heat"]: h[c] = h[c].fillna(False).astype(bool)
    h["tstorm_prev_hr"] = h.tstorm.shift(fill_value=False)
    # HOURLY regime, first match wins
    h["wx_regime_hour"] = np.select([h.tstorm, h.snow | h.frz, h.ifr, h.wind >= 25],
                                    ["thunderstorm","snow / freezing","low vis / ceiling","high wind"], default="calm")
    # DAY regime: identical rule to eda.ipynb (operating hours 06-22 local; TS>=1h, snow+frz>=3h, IFR>=3h, gust>=25kt)
    ops = h[(h.index.hour >= 6) & (h.index.hour <= 22)]
    d = ops.groupby(ops.index.floor("D")).agg(ts_h=("tstorm","sum"), sf_h=("snow","sum"), fz_h=("frz","sum"),
                                              ifr_h=("ifr","sum"), wmax=("wind","max"))
    d["wx_regime_day"] = np.select([d.ts_h >= 1, (d.sf_h + d.fz_h) >= 3, d.ifr_h >= 3, d.wmax >= 25],
                                   ["thunderstorm","snow / freezing","low vis / ceiling","high wind"], default="calm")
    h["wx_regime_day"] = h.index.floor("D").map(d.wx_regime_day)
    return h.reset_index()

hw = pd.concat([hourly_weather(*v).assign(season=k) for k, v in WX.items()], ignore_index=True)
hw["season"] = pd.Categorical(hw.season, ["winter","summer"])
hw.to_parquet(PROC / "ord_weather_hourly.parquet", index=False)

def attach(df, hour):
    key = pd.DataFrame({"season": df.season.values, "hour": hour.values})
    m = key.merge(hw[["season","hour"] + WX_COLS].rename(columns={"hour":"hour"}), on=["season","hour"], how="left")
    out = df.copy(); out["wx_hour"] = hour.values
    for c in WX_COLS: out[c] = m[c].values
    out["wx_missing"] = out.wx_missing.fillna(True).astype(bool)     # no weather row at all
    for c in ["ifr","lifr","snow","frz","tstorm","ts_overhead","rain","heat","tstorm_prev_hr"]: out[c] = out[c].fillna(False).astype(bool)
    return out

fl = pd.read_parquet(PROC / "ord_flights.parquet")
dep = fl.direction == "dep"
sched_dep = fl.FlightDate + pd.to_timedelta(fl.CRSDepTime.fillna(0).astype(int) % 2400 // 100, unit="h")
sched_arr = fl.FlightDate + pd.to_timedelta(fl.CRSArrTime.fillna(0).astype(int) % 2400 // 100, unit="h")
fl_wx = attach(fl, pd.Series(np.where(dep, sched_dep, sched_arr)).dt.floor("h"))
fl_wx.to_parquet(PROC / "ord_flights_wx.parquet", index=False)

ch = pd.read_parquet(PROC / "ord_only_chains.parquet")
h_ch = pd.Series(np.where(ch.Origin == AP, ch.sch_dep, ch.sch_arr)).dt.floor("h")   # sch_arr is dest(ORD)-local
ch_wx = attach(ch, h_ch); ch_wx.to_parquet(PROC / "ord_only_chains_wx.parquet", index=False)

# ---- tables -----------------------------------------------------------------------
dq = pd.read_csv(PROC / "ord_data_quality.csv", index_col="metric")
dq = dq[~dq.index.isin(["legs with no weather row", "  share"])]
dq.loc["legs with no weather row"] = fl_wx.groupby("season", observed=True).wx_missing.sum().astype(int).values
dq.loc["  share of ORD legs"] = (dq.loc["legs with no weather row"] / dq.loc["ORD legs"]).round(4)
pd.DataFrame({c: [int(v) if v % 1 == 0 else v for v in dq[c]] for c in dq.columns}, index=dq.index, dtype=object).to_csv(PROC / "ord_data_quality.csv")

deps = fl_wx[fl_wx.direction == "dep"]; opd = deps[deps.status == "operated"]
dayk = deps.assign(day=deps.wx_hour.dt.floor("D"))
day = (dayk.groupby(["season", "day"], observed=True).agg(regime=("wx_regime_day", "first"), cancel=("Cancelled", "mean"), deps=("Cancelled", "size"))
       .join(opd.assign(day=opd.wx_hour.dt.floor("D")).groupby(["season", "day"], observed=True).DepDelay.apply(lambda s: s.clip(lower=0).mean()).rename("delay")))
ORDER = ["calm", "high wind", "low vis / ceiling", "snow / freezing", "thunderstorm"]
rt = (day.reset_index().groupby(["season", "regime"], observed=True)
      .agg(days=("day", "size"), mean_dep_delay_min=("delay", "mean"), worst_day_delay_min=("delay", "max"), cancel_rate=("cancel", "mean"), deps_per_day=("deps", "mean"))
      .reset_index())
rt["share_of_days"] = rt.days / rt.groupby("season", observed=True).days.transform("sum")
rt["regime"] = pd.Categorical(rt.regime, ORDER); rt = rt.sort_values(["season", "regime"]).round(3)
rt.to_csv(PROC / "ord_regime_table.csv", index=False)
print("\nREGIME TABLE (days per regime by season)"); print(rt.to_string(index=False))
print("\nDATA-QUALITY TABLE"); print(dq.to_string())

# ---- report -----------------------------------------------------------------------
print("hours covered by an observation:"); print(hw.groupby("season", observed=True).apply(lambda g: f"{(~g.wx_missing).sum()} of {len(g)}").to_string())
print("\nthunderstorm hours (any TS / at station / prev-hour):")
print(hw.groupby("season", observed=True)[["tstorm","ts_overhead","tstorm_prev_hr"]].agg(["sum","mean"]).round(3).to_string())
print("\nhourly regime (share of hours):"); print(pd.crosstab(hw.season, hw.wx_regime_hour, normalize="index").round(3).to_string())
days = hw.assign(day=hw.hour.dt.floor("D")).drop_duplicates(["season","day"])
print("\nday regime (days):"); print(pd.crosstab(days.season, days.wx_regime_day).to_string())
for name, d in [("ord_flights_wx", fl_wx), ("ord_only_chains_wx", ch_wx)]:
    print(f"\n{name}: {len(d):,} rows, rows with no weather hour: {d.wx_missing.sum():,}")
o = fl_wx[(fl_wx.direction=="dep")&(fl_wx.Cancelled==0)&(fl_wx.Diverted==0)&fl_wx.DepDelay.notna()]
print("\nsanity: ORD mean positive dep delay / cancel rate by hourly regime")
x = fl_wx[fl_wx.direction=="dep"]
print(pd.concat([o.groupby(["season","wx_regime_hour"], observed=True).DepDelay.apply(lambda s: s.clip(lower=0).mean()).rename("delay"),
                 x.groupby(["season","wx_regime_hour"], observed=True).Cancelled.mean().rename("cancel"),
                 x.groupby(["season","wx_regime_hour"], observed=True).size().rename("deps")], axis=1).round(3).to_string())

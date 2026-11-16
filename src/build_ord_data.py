"""Build O'Hare (ORD) analysis files from the BTS On-Time files.

Winter = months 1-3, Summer = months 6-8 (2026). Outputs (data/processed/):
  ord_flights.parquet : every leg with Origin or Dest == ORD, labeled by season
  ord_only_chains.parquet : chains rebuilt from ONLY the legs touching ORD (gaps where the aircraft is elsewhere)
  ord_chains.parquet  : the FULL aircraft chains (all legs, any airport) of every tail that
                        touches ORD in that season, with chain features (rebuilt per season)
Run:  python src/build_ord_data.py
"""
import os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent        # project root, so it runs from any directory

AP, MAX_TURN_MIN = "ORD", 240
SEASONS = {"winter": [1, 2, 3], "summer": [6, 7, 8]}
RAW = ROOT / "data" / "raw" / "flights"
OUT = ROOT / "data" / "processed"
USECOLS = ["FlightDate","Marketing_Airline_Network","Operating_Airline ","Tail_Number",
           "Flight_Number_Operating_Airline","Origin","Dest","CRSDepTime","DepTime","DepDelay",
           "CRSArrTime","ArrTime","ArrDelay","Cancelled","CancellationCode","Diverted",
           "CRSElapsedTime","ActualElapsedTime","Distance","CarrierDelay","WeatherDelay",
           "NASDelay","SecurityDelay","LateAircraftDelay","TaxiOut","TaxiIn"]

def load():
    parts = []
    for season, months in SEASONS.items():
        for m in months:
            d = pd.read_csv(RAW / f"On_Time_Marketing_Carrier_On_Time_Performance_2026_{m}.csv",
                            usecols=USECOLS, low_memory=False)
            d["season"] = season; parts.append(d)
    raw = pd.concat(parts, ignore_index=True)
    raw.columns = raw.columns.str.strip()
    raw = raw.rename(columns={"Operating_Airline": "Carrier", "Flight_Number_Operating_Airline": "FlightNum"})
    raw["FlightDate"] = pd.to_datetime(raw["FlightDate"])
    raw["season"] = pd.Categorical(raw.season, ["winter", "summer"])
    return raw

def hhmm_min(s):
    s = s.fillna(0).astype(int) % 2400
    return (s // 100) * 60 + s % 100

def chain_flags(f):
    """Cleaning flags (rows are KEPT, never dropped from ord_flights). A leg can enter a chain only if in_chain."""
    out = pd.DataFrame(index=f.index)
    out["missing_tail"] = f.Tail_Number.isna()
    out["bad_tail"] = f.Tail_Number.notna() & (f.Tail_Number.str.upper().isin(["UNKNOWN", "", "0"]) | (f.Tail_Number.str.len() < 4))
    out["missing_elapsed"] = f.CRSElapsedTime.isna()
    out["in_chain"] = ~(out.missing_tail | out.bad_tail | out.missing_elapsed)
    out["chain_drop_reason"] = np.select([out.missing_tail, out.bad_tail, out.missing_elapsed],
                                         ["missing tail", "non-physical tail", "missing scheduled elapsed time"], default="")
    return out

def build_chains(frame):
    """Same logic as eda.ipynb, but chains are keyed on (season, tail) so none can cross seasons."""
    f = frame[chain_flags(frame).in_chain].copy()
    dm, am = hhmm_min(f.CRSDepTime), hhmm_min(f.CRSArrTime)
    f["sch_dep"] = f.FlightDate + pd.to_timedelta(dm, unit="m")
    diff = (am - (dm + f.CRSElapsedTime)) % 1440          # tz offset (whole hours) / midnight wrap
    diff = np.where(diff > 720, diff - 1440, diff)
    f["sch_arr"] = f.sch_dep + pd.to_timedelta(f.CRSElapsedTime + diff, unit="m")
    f = f.sort_values(["season", "Tail_Number", "sch_dep"]).reset_index(drop=True)
    g = f.groupby(["season", "Tail_Number"], observed=True)
    for c, n in [("Dest","prev_dest"),("sch_arr","prev_sch_arr"),("ArrDelay","prev_arr_delay"),("Cancelled","prev_cancel"),
                 ("Diverted","prev_divert"),("FlightDate","prev_date"),("Carrier","prev_carrier"),("FlightNum","prev_flight")]:
        f[n] = g[c].shift()
    f["sched_turn"] = (f.sch_dep - f.prev_sch_arr).dt.total_seconds() / 60
    f["continuous"] = f.prev_dest == f.Origin
    f["same_day"] = f.prev_date == f.FlightDate
    gd = f.groupby(["season", "Tail_Number", "FlightDate"], observed=True)
    f["leg_idx"] = gd.cumcount(); f["legs_after"] = gd.cumcount(ascending=False)
    f["chain_id"] = (f.season.astype(str) + "|" + f.Tail_Number + "|" + f.FlightDate.dt.strftime("%Y-%m-%d"))
    # usable same-airport, same-day turnaround (the buffer we can optimize)
    f["valid_turn"] = f.continuous & f.same_day & (f.sched_turn > 0) & (f.sched_turn <= MAX_TURN_MIN)
    f["touches_ord"] = (f.Origin == AP) | (f.Dest == AP)
    return f

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    raw = load()
    print(f"loaded {len(raw):,} rows:", raw.season.value_counts().to_dict())

    ord_fl = raw[(raw.Origin == AP) | (raw.Dest == AP)].copy()
    ord_fl["direction"] = np.where(ord_fl.Origin == AP, "dep", "arr")
    ord_fl["status"] = np.select([ord_fl.Cancelled == 1, ord_fl.Diverted == 1], ["cancelled", "diverted"], default="operated")
    ord_fl["missing_delay"] = (ord_fl.status == "operated") & (ord_fl.ArrDelay.isna() | ord_fl.DepDelay.isna())
    ord_fl = ord_fl.join(chain_flags(ord_fl))      # keep every row; flag instead of drop
    ord_fl.to_parquet(OUT / "ord_flights.parquet", index=False)

    tails = raw.loc[(raw.Origin == AP) | (raw.Dest == AP), ["season", "Tail_Number"]].dropna().drop_duplicates()
    sub = raw.merge(tails, on=["season", "Tail_Number"])          # all legs of ORD-touching tails, same season
    chains = build_chains(sub)
    chains.to_parquet(OUT / "ord_chains.parquet", index=False)

    ord_only = build_chains(ord_fl.drop(columns=["direction"]))
    assert len(ord_only) == int(ord_fl.in_chain.sum()), "chain filter and in_chain flag disagree"
    ord_only["ord_turn"] = ord_only.valid_turn & (ord_only.prev_dest == AP) & (ord_only.Origin == AP)   # arr ORD -> dep ORD
    ord_only.to_parquet(OUT / "ord_only_chains.parquet", index=False)
    print(f"ord_only_chains.parquet: {len(ord_only):,} legs, {ord_only.chain_id.nunique():,} aircraft-days")
    print(ord_only.groupby("season", observed=True).agg(legs=("FlightNum","size"), tails=("Tail_Number","nunique"),
          ord_turns=("ord_turn","sum"), continuity=("continuous","mean")).to_string())

    # ---- data-quality table (ORD legs, all carriers) ----
    S = ord_fl.groupby("season", observed=True)
    op = ord_fl[ord_fl.status == "operated"].groupby("season", observed=True)
    pairs = ord_only[ord_only.prev_dest.notna()].groupby("season", observed=True)
    cnt = lambda m: m.groupby(ord_fl.season, observed=True).sum()
    dq = pd.DataFrame({
        "ORD legs": S.size(), "  departures": cnt(ord_fl.direction == "dep"), "  arrivals": cnt(ord_fl.direction == "arr"),
        "operated legs": cnt(ord_fl.status == "operated"),
        "cancelled legs": cnt(ord_fl.status == "cancelled"), "  weather (B)": cnt((ord_fl.status == "cancelled") & (ord_fl.CancellationCode == "B")),
        "  carrier (A)": cnt((ord_fl.status == "cancelled") & (ord_fl.CancellationCode == "A")),
        "  NAS (C)": cnt((ord_fl.status == "cancelled") & (ord_fl.CancellationCode == "C")),
        "diverted legs": cnt(ord_fl.status == "diverted"),
        "missing tail (all legs)": cnt(ord_fl.missing_tail), "  of which cancelled": cnt(ord_fl.missing_tail & (ord_fl.status == "cancelled")),
        "non-physical tail": cnt(ord_fl.bad_tail), "missing scheduled elapsed time": cnt(ord_fl.missing_elapsed),
        "operated legs missing a delay value": cnt(ord_fl.missing_delay),
        "legs excluded from chains": cnt(~ord_fl.in_chain), "legs in ORD-only chains": S.in_chain.sum(),
        "aircraft-days in chains": ord_only.groupby("season", observed=True).chain_id.nunique(),
        "distinct tails in chains": ord_only.groupby("season", observed=True).Tail_Number.nunique(),
        "consecutive ORD-leg pairs": pairs.size(), "  continuous (prev dest = next origin)": pairs.continuous.sum(),
        "  usable turn (same airport/day, 0-240 min)": pairs.valid_turn.sum(), "  arrive ORD -> depart ORD turns": ord_only.groupby("season", observed=True).ord_turn.sum(),
    }).T.astype("int64")
    for lab, num, den in [("cancel rate", "cancelled legs", "ORD legs"), ("diversion rate", "diverted legs", "ORD legs"),
                          ("missing-tail share", "missing tail (all legs)", "ORD legs"), ("excluded-from-chains share", "legs excluded from chains", "ORD legs"),
                          ("continuity", "  continuous (prev dest = next origin)", "consecutive ORD-leg pairs")]:
        dq.loc[lab] = (dq.loc[num] / dq.loc[den]).round(4)
    dq.index.name = "metric"; dq.to_csv(OUT / "ord_data_quality.csv")

    print(f"\nord_flights.parquet: {len(ord_fl):,} rows")
    print(ord_fl.groupby(["season","direction"], observed=True).size().unstack().to_string())
    print(f"\nord_chains.parquet: {len(chains):,} legs, {chains.chain_id.nunique():,} aircraft-days")
    s = chains.groupby("season", observed=True).agg(legs=("FlightNum","size"), tails=("Tail_Number","nunique"),
          ord_legs=("touches_ord","sum"), valid_turns=("valid_turn","sum"))
    s["continuity"] = chains[chains.prev_dest.notna()].groupby("season", observed=True).continuous.mean()
    print(s.to_string())

"""Build the inputs for a chronological (forward-in-time) backtest.

The committed results use a random stratified train/test split, so a "future" test day can sit between training days.
Here the split is chronological: train on the earlier months of each season, test on the last month
(winter: train Jan-Feb, test Mar; summer: train Jun-Jul, test Aug). Everything that is ESTIMATED from data is rebuilt from
the training months only: scenario weights, hourly capacity profiles and minimum turnarounds.

Output is a separate "root" for src/run_experiment.py (so nothing in reports/ is overwritten):
  backtest/chrono/data/processed/{day_index.csv, scenario_weights.csv, capacity_profiles.parquet,
                                  ord_min_turnaround.csv, ord_chains.parquet (symlink to the real file)}

Then run the model on it:
  python src/run_experiment.py --root backtest/chrono --all --budgets 1 2 3 5 --lams 0.5 1.0 --min-share 0

Behaviour worth knowing (it is what a forward planner would face):
  * a weather regime with no training days (or a season x hour-weather cell with no training hours) has no scenarios or
    capacity of its own; capacity then falls back to the value pooled across seasons, else to that season's calm value;
  * two small things are still computed on all days and are not rebuilt here: the median ORD taxi-out used to separate
    queue wait from taxi-out (a single number) and the 70% day-size rule's median (use --min-share 0 to avoid it).

Run from anywhere:  python src/build_chrono_split.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT_ROOT = ROOT / "backtest" / "chrono"
OUT = OUT_ROOT / "data" / "processed"

TEST_MONTHS = {"winter": [3], "summer": [8]}      # the last month of each season is the test set
HOURS = range(6, 22)                              # 06:00-21:59 ORD local, as in scenarios_capacity.ipynb
CAP_Q, MIN_HOURS = 0.95, 40                       # capacity quantile and thin-cell threshold (same as the notebook)
Q, K, MIN_N, FLOOR, CEIL = 0.025, 100, 50, 15, 60  # minimum-turnaround settings (same as min_turnaround.ipynb)


def build_split():
    day = pd.read_csv(PROC / "day_index.csv", parse_dates=["FlightDate"])
    day["split"] = np.where([m in TEST_MONTHS[s] for m, s in zip(day["FlightDate"].dt.month, day["season"])], "test", "train")
    return day


def weights(day):
    ct = day.pivot_table(index=["season", "regime"], columns="split", values="FlightDate", aggfunc="size", fill_value=0)
    for c in ("train", "test"):
        if c not in ct:
            ct[c] = 0
    w = ct.reset_index()
    w = w[w["train"] > 0].rename(columns={"train": "n_train_days"})
    w["thin"] = w["n_train_days"] < 5
    w["weight"] = w["n_train_days"] / w.groupby("season")["n_train_days"].transform("sum")
    return ct.reset_index(), w[["season", "regime", "n_train_days", "thin", "weight"]]


def capacity(day):
    flights = pd.read_parquet(PROC / "ord_flights_wx.parquet", columns=["FlightDate", "direction", "DepTime", "ArrTime", "Cancelled", "Diverted"])
    f = flights[(flights.Cancelled == 0) & (flights.Diverted == 0)].merge(day[["FlightDate", "split"]], on="FlightDate")
    f = f[f.split == "train"].copy()
    t = f.DepTime.where(f.direction == "dep", f.ArrTime)
    f = f[t.notna()].assign(hour=(t[t.notna()] // 100).astype(int) % 24)
    f = f[f.hour.isin(HOURS)]
    cnt = f.groupby(["FlightDate", "direction", "hour"], observed=True).size().unstack("direction", fill_value=0).reset_index()
    grid = day[day.split == "train"][["season", "FlightDate"]].merge(pd.DataFrame({"hour": list(HOURS)}), how="cross")
    cnt = grid.merge(cnt, on=["FlightDate", "hour"], how="left").fillna({"dep": 0, "arr": 0})
    cnt["tot"] = cnt.dep + cnt.arr
    cnt["hr"] = cnt.FlightDate + pd.to_timedelta(cnt.hour, unit="h")
    wxh = pd.read_parquet(PROC / "ord_weather_hourly.parquet").reset_index(drop=True)
    wxh = wxh[~wxh.wx_missing][["hour", "wx_regime_hour"]].rename(columns={"hour": "hr"})
    cnt = cnt.merge(wxh, on="hr").dropna(subset=["wx_regime_hour"])

    def stats(g):
        return dict(n_hours=len(g), cap_total=np.quantile(g.tot, CAP_Q), cap_dep=np.quantile(g.dep, CAP_Q), cap_arr=np.quantile(g.arr, CAP_Q))

    cells = {(s, w): stats(g) for (s, w), g in cnt.groupby(["season", "wx_regime_hour"])}
    pooled = {w: stats(g) for w, g in cnt.groupby("wx_regime_hour")}
    # full profile for every day (train and test) from that hour's observed weather, using training-only estimates
    prof = day[["FlightDate", "season", "regime", "split"]].merge(pd.DataFrame({"hour": list(HOURS)}), how="cross")
    prof["hr"] = prof.FlightDate + pd.to_timedelta(prof.hour, unit="h")
    prof = prof.merge(wxh, on="hr", how="left")
    prof["wx_filled"] = prof.wx_regime_hour.isna()
    prof["wx_regime_hour"] = prof.wx_regime_hour.fillna("calm")
    used, how = [], []
    for s, w in zip(prof["season"], prof["wx_regime_hour"]):
        c = cells.get((s, w))
        if c and c["n_hours"] >= MIN_HOURS:
            used.append(c); how.append("own")
        elif w in pooled and pooled[w]["n_hours"] >= 1:
            used.append(pooled[w]); how.append("pooled")
        else:
            used.append(cells[(s, "calm")]); how.append("calm fallback")
    prof["cap_total"] = [u["cap_total"] for u in used]
    prof["cap_dep"] = [u["cap_dep"] for u in used]
    prof["cap_arr"] = [u["cap_arr"] for u in used]
    prof["cap_basis"] = how
    prof["cap_multiplier"] = 1.0
    prof = prof.rename(columns={"regime": "day_regime"}).drop(columns="hr")
    table = pd.DataFrame([dict(season=s, wx_regime_hour=w, **v) for (s, w), v in cells.items()])
    return prof, table


def min_turnaround(day):
    d = pd.read_parquet(PROC / "ord_chains.parquet", columns=["FlightDate", "Origin", "valid_turn", "Cancelled", "Diverted", "prev_cancel",
                                                              "prev_divert", "sched_turn", "DepDelay", "prev_arr_delay"])
    d = d[d.FlightDate.isin(set(day.loc[day.split == "train", "FlightDate"]))]
    t = d[d.valid_turn & (d.Cancelled == 0) & (d.Diverted == 0) & (d.prev_cancel == 0) & (d.prev_divert == 0)].copy()
    t["act"] = t.sched_turn + t.DepDelay - t.prev_arr_delay
    t = t[(t.act >= 5) & (t.act <= 360)]
    pooled = t.act.quantile(Q)
    rows = []
    for ap, g in t.groupby("Origin"):
        a = g.act.to_numpy()
        n = len(a)
        w = n / (n + K)
        rows.append(dict(airport=ap, n_turns=n, min_turn_used=int(round(np.clip(w * np.quantile(a, Q) + (1 - w) * pooled, FLOOR, CEIL))),
                         fallback=n < MIN_N))
    return pd.DataFrame(rows).sort_values("n_turns", ascending=False).reset_index(drop=True), pooled


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    day = build_split()
    ct, w = weights(day)
    day[["FlightDate", "season", "regime", "split"]].to_csv(OUT / "day_index.csv", index=False)
    w.to_csv(OUT / "scenario_weights.csv", index=False)
    ct.to_csv(OUT_ROOT / "split_summary.csv", index=False)
    prof, cap = capacity(day)
    prof.to_parquet(OUT / "capacity_profiles.parquet", index=False)
    cap.to_csv(OUT_ROOT / "capacity_cells_training_only.csv", index=False)
    mt, pooled = min_turnaround(day)
    mt.to_csv(OUT / "ord_min_turnaround.csv", index=False)
    link = OUT / "ord_chains.parquet"
    if link.is_symlink() or link.exists():
        link.unlink()
    os.symlink(PROC / "ord_chains.parquet", link)

    print(f"split: {int((day.split == 'train').sum())} train days, {int((day.split == 'test').sum())} test days")
    for s in TEST_MONTHS:
        g = day[day.season == s]
        tr, te = g[g.split == "train"].FlightDate, g[g.split == "test"].FlightDate
        print(f"  {s}: train {tr.min().date()} to {tr.max().date()} ({len(tr)} days), test {te.min().date()} to {te.max().date()} ({len(te)} days)")
    print("\nregime x split (days):\n", ct.to_string(index=False))
    unseen = ct[(ct.train == 0) & (ct.test > 0)]
    if len(unseen):
        print("\nregimes with test days but NO training days (planned from other regimes' scenarios):\n", unseen.to_string(index=False))
    print("\ncapacity basis for the 06-21 hours of test days:\n",
          prof[prof.split == "test"].groupby(["season", "cap_basis"]).size().unstack(fill_value=0).to_string())
    print(f"\nmin turnaround: {len(mt)} airports, pooled p{Q * 100:g} = {pooled:.1f} min, median used {mt.min_turn_used.median():.0f} min")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

# Delay-Robust Scheduling at O'Hare (ORD): data pipeline

Builds O'Hare analysis datasets from BTS On-Time Performance flight files and hourly KORD weather, for two seasons: **winter** (Jan–Mar 2026) and **summer** (Jun–Aug 2026).

## Quick start

```bash
python src/build_ord_data.py        # 1. flights -> ORD files, cleaning flags, aircraft chains, data-quality table
python src/build_weather_join.py    # 2. weather flags, regimes, join, regime table
```

Then run these notebooks (Run All; either order). They write the modeling inputs:

```
notebooks/scenarios_capacity.ipynb  # 3. train/test split, scenario files, weights, hourly capacity
notebooks/min_turnaround.ipynb      # 4. minimum turnaround by airport and by airport x carrier
```

Run steps 1 and 2 first; step 2 reads step 1's output, and step 3 reads step 2's. Step 4 only needs `ord_chains.parquet` from step 1. Needs `pandas`, `pyarrow` and `jupyter` (the Anaconda Python has all three). Run from anywhere; paths are resolved from the project root. Everything in `data/processed/` is generated and can be deleted and rebuilt. Steps 1 and 2 take about 30 s; the notebooks take longer (a minute or two each).

The raw flight CSVs and `ord_chains.parquet` are stored with Git LFS. Run `git lfs install` before cloning or pulling.

## Layout

```
├── README.md
├── src/
│   ├── build_ord_data.py               step 1
│   └── build_weather_join.py           step 2
├── data/
│   ├── raw/                            inputs, never modified
│   │   ├── flights/On_Time_Marketing_Carrier_On_Time_Performance_2026_{1,2,3,6,7,8}.csv   raw BTS flights
│   │   └── weather/ord_asos_2026q1.csv, ord_asos_2026_jun_aug.csv                         KORD hourly weather
│   └── processed/                      generated outputs (below)
├── notebooks/
│   ├── eda.ipynb                       winter EDA: Southwest chains, ORD deep dive, weather feasibility
│   ├── eda_summer.ipynb                summer vs winter comparison and verdict
│   ├── scenarios_capacity.ipynb        train/test split, scenario files, weights, hourly capacity proxy
│   └── min_turnaround.ipynb            minimum turnaround by airport and carrier (replaces the guessed 25 min)
└── reports/                            HTML exports of earlier notebook runs (eda, eda_summer, eda_ORD, readme)
```

The notebooks find the data from the project root whether you start Jupyter in the root or in `notebooks/`. The HTML in `reports/` are static exports and were not regenerated after the move.

## Outputs (`data/processed/`)

| File | Contents |
|---|---|
| `ord_flights.parquet` | One row per leg with ORD as origin or destination (386k), all carriers. Has `season`, `direction` (dep/arr), `status` (operated/cancelled/diverted) and the cleaning flags. **Base table.** |
| `ord_chains.parquet` | Full aircraft chains for every tail that touches ORD in that season, including its legs at other airports (2.5M). Use for delay propagation downstream of ORD. `touches_ord` marks the ORD legs. |
| `ord_only_chains.parquet` | Chains rebuilt from **only** the legs touching ORD (383k). `ord_turn` marks an arrival at ORD followed by a departure from ORD on the same aircraft the same day. |
| `ord_weather_hourly.parquet` | One row per ORD clock hour per season: weather flags, `wx_regime_hour`, `wx_regime_day`. |
| `ord_flights_wx.parquet` | `ord_flights` plus weather at the hour of each movement. **Model from this.** |
| `ord_only_chains_wx.parquet` | `ord_only_chains` plus the same weather columns. **Model from this.** |
| `ord_data_quality.csv` | Data-quality table by season: legs, cancelled (by cause code), diverted, missing tails, legs excluded from chains, chain continuity, usable turnarounds, legs with no weather. |
| `ord_regime_table.csv` | Days per weather regime by season, with mean departure delay, worst day, cancel rate and share of days. |

### Modeling inputs (written by the notebooks)

| File | Contents |
|---|---|
| `day_index.csv` | One row per day (182): `FlightDate`, `season`, `regime`, `split` (train/test). Fixed 25% holdout stratified by season x regime, seed 0 (134 train, 48 test). Every file below depends on it. |
| `scenarios/{season}_{regime}.parquet` | Nine files, **training days only**. One row per flight touching ORD: flight and chain ids, leg order, tail, carrier, direction, scheduled ORD minute and hour, delays, taxi-out, cancelled/diverted flags, previous leg's arrival delay, scheduled turn. Built from `ord_only_chains_wx`, so legs at other airports are not included. |
| `scenario_weights.csv` | Default scenario weight per season x regime (share of that season's training days), `n_train_days` and a `thin` flag. The regime-weight sensitivity varies these. |
| `capacity_by_hourly_regime.csv` | Capacity proxy per season x **hourly** weather condition, from training days only: p95 of realized hourly movements (06:00–21:59) with a bootstrap CI over days, p90, p99, departure and arrival p95, mean throughput, hour count and a `pooled` flag. Use the `cap_*_used` columns. `cap_multiplier` (1.0) is the hook for the capacity-drop sensitivity. |
| `capacity_profiles.parquet` | Capacity for every day (train and test) and hour 06–21, from that hour's observed weather: `cap_total`, `cap_dep`, `cap_arr`, `wx_regime_hour`, `split`. Values come from training-day estimates only. |
| `ord_min_turnaround.csv` | Minimum turnaround per airport (334): turn count, p1/p2.5/p5, bootstrap CI, scheduled-turn floor, `min_turn_used` (minutes) and a `fallback` flag. |
| `ord_min_turnaround_carrier.csv` | Same per airport x operating carrier (1,615 cells), shrunk toward the airport value. Use when the model has carrier on each flight. |

## Key definitions

**Cleaning: flag, don't drop.** Every ORD leg stays in `ord_flights`. These columns say what is wrong with a row: `status`, `missing_tail`, `bad_tail`, `missing_elapsed`, `missing_delay`, `in_chain` and `chain_drop_reason`. Cancelled and diverted flights are kept because storm days are where the real assignments matter most. Filter on the flags when you need a clean subset (e.g. `status == "operated"`).

**Aircraft chains.** An aircraft's flights are ordered by scheduled departure, within a season. Scheduled arrival is rebuilt as `CRSDepTime + CRSElapsedTime`, with the time-zone offset resolved to whole hours. Key columns:
- `sched_turn`: scheduled ground time since the previous leg, in minutes.
- `valid_turn`: same airport, same day, 0–240 min. Longer gaps are treated as layovers.
- `leg_idx` and `legs_after`: position within the aircraft's day.
- `chain_id`: one id per aircraft-day.

A leg enters a chain only if it has a real tail number and a scheduled elapsed time. In practice the only legs dropped are cancelled flights, which have no tail.

**Weather join.** `wx_hour` is the scheduled ORD-local hour of the movement. Departures use scheduled departure and arrivals use scheduled arrival. Weather is pulled in America/Chicago time, the same clock as BTS. Rows with no weather observation get `wx_missing = True`. This is rare, e.g. the hour skipped at the March 8 clock change.

**Thunderstorm flag.** `tstorm` is true if any thunderstorm code appears in that hour's reports. That includes thunderstorms reported only "in the vicinity". `ts_overhead` excludes vicinity-only reports. `tstorm_prev_hr` carries the flag one hour forward.

**Weather regimes.** The first rule that matches wins:

| Regime | Rule |
|---|---|
| thunderstorm | thunderstorm code in the hour (day: at least 1 hour, 06–22 local) |
| snow / freezing | snow, ice pellets or freezing precipitation (day: at least 3 hours) |
| low vis / ceiling | visibility under 3 mi or ceiling under 1,000 ft, i.e. IFR (day: at least 3 hours) |
| high wind | wind or gust of 25 kt or more (day: peak) |
| calm | none of the above |

`wx_regime_hour` applies the rule to each hour. `wx_regime_day` applies the day rule to each calendar day. The day rule is the same as in `eda.ipynb`, so the day counts match the notebooks (winter 39/18/7/18/8 and summer 60/10/6/0/16 for calm / wind / low vis / snow / thunderstorm).

**Train/test split.** Days are split within each season, stratified by day regime (`ceil(25%)` of each cell held out, at least one test day per cell). Scenarios and capacity use training days only. `scenarios_capacity.ipynb` ends with a check that no test day appears in any scenario or capacity input.

**Capacity proxy.** Runway capacity is not observed. It is estimated as the p95 of realized hourly movements (departures plus arrivals, operated flights, actual times, 06:00–21:59 ORD local, zeros included) per season and **hourly** weather condition. It is estimated per hour, not per day, because a day-level regime dilutes the weather effect: a thunderstorm day is stormy for only a few hours. Cells with fewer than 40 hours use the value pooled across both seasons for that condition. Result: thunderstorm hours lose about 18% of p95 capacity (about 149 to 122) and winter snow hours about 11% (145 to 129); low-vis and wind hours barely change.

**Minimum turnaround.** Actual turn is `sched_turn + DepDelay - prev_arr_delay` on `valid_turn` rows (cancelled and diverted legs excluded, turns trimmed to 5–360 min). The minimum is the 2.5th percentile per airport, with a bootstrap CI and shrinkage toward the pooled value (`n / (n + 100)`) for thin airports, clamped to 15–60 min. Median across airports is 27 min (range 19–49). Carrier matters: the median gap between fastest and slowest carrier at an airport is 13 min.

## Limitations

- **ORD weather only.** Weather at the other end of a flight, or upstream, is not captured. Convective storms near ORD but outside the airport's reports are missed.
- **Realized weather, not forecasts.** Fine for defining scenarios and strata, but it flatters any model that treats it as known in advance.
- **Regime thresholds** were set for winter and reused for summer unchanged, so the two seasons are comparable. They were not tuned for convective weather.
- **Small samples in some cells.** Summer has 6 low-visibility days and winter has 7 and 8 low-visibility and thunderstorm days, so those regime averages are indicative only.
- **Tail swaps.** BTS records the aircraft that actually flew. Where aircraft were swapped during disruption, chains reflect recovery decisions, not the original plan, and some turnarounds come out zero or negative (excluded by `valid_turn`).
- **Scheduled arrival times are reconstructed**, not given by BTS.
- **Capacity is a proxy.** It comes from realized throughput, so storm and snow hours also reflect fewer scheduled flights and cancellations, not only reduced runway capacity. Storm estimates are imprecise (35 summer and 12 winter thunderstorm hours, pooled; CIs roughly 100–140). Summer low-vis has only 4 training days and is flagged thin.
- **Minimum turnaround is an empirical lower tail**, not a guaranteed feasible minimum. BTS has no gate, crew or servicing data. The choice of quantile matters (the mean estimate across the 40 busiest airports is 30 min at p1, 34 at p2.5, 38 at p5), and winter and summer estimates correlate only moderately (0.75).
- **Scenario files cover ORD legs only.** Delay passed along an aircraft's legs at other airports is in `ord_chains.parquet`, not in the scenario files.
- **Assumptions not re-measured:** the 240 min layover cutoff. The 25 min minimum turnaround is still used in `eda.ipynb` and `eda_summer.ipynb` for arc counting; the model should use the estimated values instead.

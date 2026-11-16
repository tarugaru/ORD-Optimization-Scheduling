# Delay-Robust Scheduling at O'Hare (ORD): data pipeline

Builds O'Hare analysis datasets from BTS On-Time Performance flight files and hourly KORD weather, for two seasons: **winter** (Jan–Mar 2026) and **summer** (Jun–Aug 2026).

## Quick start

```bash
python src/build_ord_data.py        # 1. flights -> ORD files, cleaning flags, aircraft chains, data-quality table
python src/build_weather_join.py    # 2. weather flags, regimes, join, regime table
```

Run in this order; step 2 reads step 1's output. Needs `pandas` and `pyarrow` (the Anaconda Python has both). Run from anywhere; paths are resolved from the project root. Everything in `data/processed/` is generated and can be deleted and rebuilt (about 30 s).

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
│   └── eda_summer.ipynb                summer vs winter comparison and verdict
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

## Limitations

- **ORD weather only.** Weather at the other end of a flight, or upstream, is not captured. Convective storms near ORD but outside the airport's reports are missed.
- **Realized weather, not forecasts.** Fine for defining scenarios and strata, but it flatters any model that treats it as known in advance.
- **Regime thresholds** were set for winter and reused for summer unchanged, so the two seasons are comparable. They were not tuned for convective weather.
- **Small samples in some cells.** Summer has 6 low-visibility days and winter has 7 and 8 low-visibility and thunderstorm days, so those regime averages are indicative only.
- **Tail swaps.** BTS records the aircraft that actually flew. Where aircraft were swapped during disruption, chains reflect recovery decisions, not the original plan, and some turnarounds come out zero or negative (excluded by `valid_turn`).
- **Scheduled arrival times are reconstructed**, not given by BTS.
- **Assumptions not re-measured:** the 25 min minimum turnaround (`eda.ipynb` only) and the 240 min layover cutoff.

# Delay-Robust Scheduling at O'Hare (ORD)

O'Hare ranks near the bottom of large US airports on departure delay, and delay is passed along each aircraft's day. An airport cannot add runways or hours, but scheduled departure times can be shifted a few minutes. This project asks how much delay a small, planned retiming of O'Hare departures can remove, and what it costs in planned minutes (the "price of slack").

**Approach.** A two-stage stochastic linear program (solved with HiGHS through `scipy.optimize.linprog`). Historical days from the training split are the scenarios, grouped by weather regime. Each plan day is planned from training days only, then scored on that day's real delays and compared with the actual schedule and an even-slack rule. **Data:** BTS On-Time Performance (all carriers) for flights touching ORD plus hourly KORD weather, for **winter** (Jan–Mar 2026) and **summer** (Jun–Aug 2026).

The results are **model-based** (delays under a new schedule are never observed) and an **upper bound on coordination gains**. See [Limitations](#limitations).

## Results at a glance

All numbers are held-out, on **46 test days** (the plan for each day uses training days only). `lam` is the cost of a planned minute relative to an unplanned one: at `lam = 1.0` they cost the same, at `lam = 0.5` a planned minute costs half. Budget is average planned minutes per ORD departure. Source: `reports/experiment_results_*.csv`, summarized in `notebooks/ord_sensitivity_final.ipynb`.

**Price of slack** (no fairness cap):

| Budget | Planned min / flight | Delay saved | Weighted gain, lam 0.5 | Weighted gain, lam 1.0 |
|---|---|---|---|---|
| 1 | 0.85 | 2.17% | 1.25% | 0.33% |
| 2 | 1.74 | 4.26% | 2.37% (95% CI 2.16–2.56) | 0.47% |
| 3 | 2.66 | 6.30% | 3.41% | 0.52% |
| 5 | 4.31 | 9.51% | 4.79% | 0.21% |

- **Headline setting** (lam 0.5, budget 2): 4.26% of delay saved for 1.74 planned minutes per flight; the gain is positive on 46 of 46 days.
- **The cost of slack matters.** At lam 1.0 the gains are small, and at budget 5 the gain is positive on only 34 of 46 days.
- **Optimized plan versus even slack** (same planned minutes, budget 2, with fairness cap): +2.36% against +0.23% at lam 0.5, and +0.47% against −1.67% at lam 1.0. The optimized plan is better on all 46 days at both values.
- **By weather regime** (lam 0.5, budget 2): calm 2.65%, high wind 2.22%, snow / freezing 2.19%, low vis / ceiling 2.07%, thunderstorm 1.56%. Thunderstorm days benefit least. Regimes other than calm have only 4 to 8 test days, so treat them as indicative.
- **Capacity assumption** (lam 0.5, budget 5): if the plan assumes normal capacity and real capacity is 10% lower, the gain is 5.17%, against 5.25% for a plan that assumed the lower capacity. Higher real capacity gives smaller gains.
- **Regime-aware planning** (knowing the regime in advance) does not help: 4.76% against 4.79%.
- **Carrier fairness cap** (rho 1.5) costs almost nothing: 2.36% against 2.37% (budget 2).
- **Validation:** an independent simulator reproduces the held-out numbers to within 1e-11 (`notebooks/ord_simulator_check_final.ipynb`), and no plan breaks a minimum-turnaround rule.

Weather and delay (from the EDA notebooks): thunderstorm days average about 50 min of departure delay against 16 to 19 min on calm days, in both seasons. Weather explains somewhat less hourly delay in summer (R² 0.14) than in winter (0.18), but still more than hour of day (0.08).

## Requirements

- **Python 3.13** (the Anaconda base was used) with `pandas`, `numpy`, `scipy` (1.6 or later, for HiGHS), `pyarrow`, `matplotlib` and `jupyter`. Versions used: pandas 2.2.3, numpy 2.1.3, scipy 1.15.3, matplotlib 3.10.0.
- **`pyarrow` 26 or later.** The files in `reports/plans/` were written with pyarrow 26.0.1; older versions (19.0.0 was tested) fail to read them with `OSError: Repetition level histogram size mismatch`. Upgrade with `python -m pip install -U pyarrow`.
- **Git LFS** for the raw flight CSVs and `ord_chains.parquet`: run `git lfs install` before cloning, and `git lfs pull` if the files arrive as small text pointers.
- `pip install -r requirements.txt` installs the Python packages (it pins the pyarrow minimum).

## Quick start

Run from the repo root. Each step reads the previous steps' outputs. Everything in `data/processed/` and `reports/` (except the EDA exports) is generated and can be deleted and rebuilt.

```bash
python src/build_ord_data.py        # 1. flights -> ORD files, cleaning flags, aircraft chains, data-quality table
python src/build_weather_join.py    # 2. weather flags, regimes, join, regime table  (steps 1-2: about 30 s)
```

Then run these notebooks with Run All (a minute or two each). They write the modeling inputs:

```
notebooks/scenarios_capacity.ipynb  # 3. train/test split, scenario files, weights, hourly capacity
notebooks/min_turnaround.ipynb      # 4. minimum turnaround by airport and by airport x carrier
```

Step 4 only needs `ord_chains.parquet` from step 1. Then run the model:

```bash
python tests/test_ord_model.py                                # sanity tests on small cases (expect 4 lines starting "ok")
python src/run_experiment.py --all --budgets 1 2 3 5 --lams 0.5 1.0 --export-plans
                                                              # 5. held-out experiment (default setting)
python src/run_experiment.py --all --budgets 2 --lams 0.5 --rho 1.5 --export-plans
                                                              #    the carrier-fairness variant
python src/make_even_slack.py --plan reports/plans/plans_unconditional_lam0.5_B2_rho1.5.parquet
                                                              # 6. even-slack comparison plan (optional: --eligible prev_turn)
```

Each run writes `reports/experiment_results_<mode><tag>.csv` and, with `--export-plans`, the plan files in `reports/plans/`. **A rerun overwrites the committed result files of the same name**, so work on a copy of the repo or back them up first. See `python src/run_experiment.py --help` for the other settings (`--cap-mult`, `--cap-mult-eval` for the capacity sensitivity, `--regime-aware`, `--k`).

The committed result files were produced by Sola with a range of such settings, and the exact commands used for each are not recorded. The commands above are reconstructed from the script's options and file naming, and have **not been re-run** as part of this README update. A 46-day run takes roughly 5 to 8 minutes.

Finally, the evaluation notebooks read the results and check them:

```
notebooks/ord_simulator_check_final.ipynb    # independent simulator reproduces the held-out numbers
notebooks/ord_even_slack_check_final.ipynb   # even-slack baseline versus the optimized plan
notebooks/ord_sensitivity_final.ipynb        # price-of-slack curve and sensitivities
```

The raw flight CSVs and `ord_chains.parquet` are stored with Git LFS (see Requirements).

## Layout

```
├── README.md
├── README_model.md                     short file guide for the model code (Sola)
├── docs/
│   ├── S1_formulation_spec.md          LP formulation spec (v0.3, matches the code)
│   └── MODEL_RULES_for_simulator.md    the rules as implemented, units and settings, plan-file format
├── src/
│   ├── build_ord_data.py               step 1: data build
│   ├── build_weather_join.py           step 2: weather join and regimes
│   ├── ord_model.py                    the retiming LP (scipy + HiGHS), no data loading
│   ├── run_experiment.py               held-out experiment runner; writes reports/experiment_results_*.csv and plans
│   ├── make_even_slack.py              builds and scores the even-slack comparison plan
│   └── gate_test.py                    legacy early in-sample test; superseded by run_experiment.py
├── tests/
│   ├── test_ord_model.py               four sanity tests on small hand-made cases
│   └── make_synthetic.py               fake data with the README schema, to test the plumbing only
├── data/
│   ├── raw/                            inputs, never modified
│   │   ├── flights/On_Time_Marketing_Carrier_On_Time_Performance_2026_{1,2,3,6,7,8}.csv   raw BTS flights
│   │   └── weather/ord_asos_2026q1.csv, ord_asos_2026_jun_aug.csv                         KORD hourly weather
│   └── processed/                      generated outputs (below)
├── notebooks/
│   ├── eda.ipynb                       winter EDA: Southwest chains, ORD deep dive, weather feasibility
│   ├── eda_summer.ipynb                summer vs winter comparison and verdict
│   ├── scenarios_capacity.ipynb        train/test split, scenario files, weights, hourly capacity proxy
│   ├── min_turnaround.ipynb            minimum turnaround by airport and carrier (replaces the guessed 25 min)
│   ├── ord_simulator_check_final.ipynb independent simulator check of the model's held-out numbers
│   ├── ord_even_slack_check_final.ipynb  even-slack baseline versus the optimized plan
│   ├── ord_sensitivity_final.ipynb     price-of-slack curve and sensitivities (main results notebook)
│   └── ord_evaluation_sensitivity.ipynb  superseded draft of the evaluation harness (placeholder runner, no real results; has a banner saying so)
└── reports/
    ├── experiment_results_*.csv        model results per setting (see Model results below)
    ├── even_slack_comparison_*.csv     optimized versus even slack
    ├── plans/                          plan files (shift per ORD departure) and example_plan_one_day.csv
    ├── baseline_by_regime.png          do-nothing delay by regime
    ├── eda.html, eda_ORD.html, eda_summer.html   static exports of the EDA notebooks (early November); not regenerated
    └── readme.html                     the BTS TranStats documentation for the flight files (record layout); not ours
```

The notebooks find the data from the project root whether you start Jupyter in the root or in `notebooks/`. The EDA exports in `reports/` do not reflect the work after early November.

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
| `ord_min_turnaround_carrier.csv` | Same per airport x operating carrier (1,615 cells), shrunk toward the airport value. **Not used by the model yet**: it uses the airport-level file only. |

**Which of these the model reads.** `run_experiment.py` reads `ord_chains.parquet`, `day_index.csv`, `scenario_weights.csv`, `capacity_profiles.parquet` (its `cap_dep` column) and `ord_min_turnaround.csv`. It does **not** read the `scenarios/` files (it builds its own scenarios from `ord_chains.parquet`), `capacity_by_hourly_regime.csv` (an input to the profiles, kept for reference) or the carrier turnaround file.

## Model

Full specification: `docs/S1_formulation_spec.md` (formulation) and `docs/MODEL_RULES_for_simulator.md` (the rules as implemented). In short:

- **Decision:** for one plan day, push each ORD departure later by 0, 5, ..., 30 minutes. Early shifts are off. A shifted departure also moves its scheduled arrival.
- **Objective:** minimize expected unplanned delay (delay passed along aircraft chains plus an ORD departure queue) over the scenarios, plus `lam` times the planned minutes.
- **Constraints:** a total shift budget (average planned minutes per ORD departure), a minimum turnaround at each airport (`ord_min_turnaround.csv`, 25 min if an airport is missing), hourly departure capacity from `capacity_profiles.parquet`, and an optional carrier fairness cap (`--rho`).
- **Scenarios:** training days of the same season only, with 3 days sampled per regime (15 in winter, 12 in summer), each weighted by the regime weight in `scenario_weights.csv` divided by 3. Plan days are the held-out test days.
- **Solver:** an LP solved by HiGHS through `scipy.optimize.linprog`, about 1 second per solve.
- **Scoring:** each plan is scored on the plan day's realized delays. Gain is `100 * [(D_base - D_plan) - lam * P] / D_base`, where `D` is unplanned delay and `P` is planned minutes.
- **Why `lam` matters:** moving a flight later converts unplanned delay into planned delay roughly minute for minute, so the spec expects no gain at `lam = 1`, and the held-out gains there are small (0.2% to 0.5%). Large gains need a planned minute to be cheaper than an unplanned one. That is an assumption, not a finding, so report results for several `lam` values.

**Spec status.** `S1_formulation_spec.md` is v0.3 and matches the implementation. Its open **[decide]** items (the `lam` range, scenario matching, capacity definition, defaults for `k`, `W`, `QW` and the budget grid) are still listed as open, each with a note on what the code currently does.

### Model results (`reports/`)

| File | What it holds |
|---|---|
| `experiment_results_unconditional.csv` | Budgets 1, 2, 3, 5 at lam 0.5 and 1.0, one row per test day and setting. Columns starting `ho_` are the held-out scores. |
| `experiment_results_regime-aware.csv` | Scenarios only from training days with the same regime as the plan day (a perfect-forecast upper bound). |
| `experiment_results_unconditional_cap{X}_eval{Y}.csv` | The plan assumes capacity x X but is scored at x Y (for example `cap1_eval0.9` is a plan for normal capacity scored when real capacity is 10% lower). |
| `experiment_results_unconditional_rho1.5.csv` | The carrier fairness cap. |
| `even_slack_comparison_*.csv` | Optimized plan against an even-slack plan with the same planned minutes. |
| `plans/plans_<mode>_lam<lam>_B<budget>[...].parquet` | One row per ORD departure per plan day: `plan_day, flight_id, chain_id, leg_idx, tail, carrier, flightnum, origin, dest, sched_dep_min, shift_min, shift_lp`. Use `shift_min` (rounded to 5 min). |
| `plans/even_slack_*.parquet`, `plans/example_plan_one_day.csv` | The even-slack plans and one day of the first setting. |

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
- **The `scenarios/` files cover ORD legs only** and are not read by the model. The model uses `ord_chains.parquet`, which includes each aircraft's legs at other airports, so delay passed along downstream of ORD is captured there.

### Model and evaluation

- **Model-based, upper bound.** Delays under a new schedule are never observed, and a coordinator or the airlines acting jointly is the best case. The gains are an upper bound on what coordination could achieve.
- **The model understates real delay.** Its zero-shift delay is on average 7.5% below the real delay on the test days (range −20.9% to +9.1%), and 16.5% below on snow days. It counts the larger of a flight's own and inherited delay, not their sum. Gains are percentages of the model's own baseline.
- **Test-day coverage.** The split holds out 48 days, but the results cover 46. 2026-01-25 (snow) and 2026-03-15 (thunderstorm) have no results for any setting, and both are among the worst days in the data. The reason is not recorded (`run_experiment.py` skips a day with no ORD departures or a failed baseline solve, and prints which). The held-out numbers therefore leave out two of the hardest days.
- **Thin regimes.** Test days per regime are calm 25, high wind 8, thunderstorm 5, low vis / ceiling 4 and snow / freezing 4. Results outside calm are indicative only. Summer has no snow regime, and summer low-vis has just 4 training days.
- **Only a sample of training days is used as scenarios:** 3 per regime and season, not every training day.
- **Departures-only queue.** Arrivals into ORD are fixed and do not use runway capacity in the queue. The model uses `cap_dep`, the departure p95, which can understate or overstate what is available depending on arrival load (the separate departure and arrival p95s are reached in different hours).
- **Capacity sensitivity is partial.** The capacity cases were run mostly at a single setting (lam 0.5, budget 5). Only the case of a plan at normal capacity scored at 1.2x covers other budgets (1, 2, 3 and 5, at lam 0.5).
- **Not tested:** the shift limit `k` is fixed at 30 minutes in every run, and the regime-weight sensitivity has not been run. The regime-aware runs are a different experiment (perfect knowledge of the regime), not a weights sensitivity.
- **Gains depend on `lam`.** State which `lam` each number uses; at `lam = 1.0` the gains are small.
- **Draft notebook.** `ord_evaluation_sensitivity.ipynb` is an earlier draft with a placeholder runner and an optional fake-data self-test. Do not quote it; use the `_final` notebooks.
- **Assumptions not re-measured:** the 240 min layover cutoff. The 25 min minimum turnaround is still used in `eda.ipynb` and `eda_summer.ipynb` for arc counting; the model should use the estimated values instead.

# Delay-Robust Scheduling at O'Hare (ORD)

O'Hare ranks near the bottom of large US airports on departure delay, and delay is passed along each aircraft's day. An airport cannot add runways or hours, but scheduled departure times can be shifted a few minutes. This project asks how much delay a small, planned retiming of O'Hare departures can remove, and what it costs in planned minutes (the "price of slack").

**Approach.** A two-stage stochastic linear program (solved with HiGHS through `scipy.optimize.linprog`). Historical days from the training split are the scenarios, grouped by weather regime. Each plan day is planned from training days only, then scored on that day's real delays and compared with the actual schedule and an even-slack rule. **Data:** BTS On-Time Performance (all carriers) for flights touching ORD plus hourly KORD weather, for **winter** (Jan–Mar 2026) and **summer** (Jun–Aug 2026).

The results are **model-based** (delays under a new schedule are never observed) and an **upper bound on coordination gains**. See [Limitations](#limitations).

## Results at a glance

All numbers are held-out: the plan for each day uses training days only and is scored on that day's realized delays. The main results use **46 of the 48 test days**; two storm days are skipped by a rule in the runner (see "Dropped days" below), and results on all 48 are given alongside. `lam` is the cost of a planned minute relative to an unplanned one: at `lam = 1.0` they cost the same, at `lam = 0.5` a planned minute costs half. Budget is average planned minutes per ORD departure. Source: `reports/experiment_results_*.csv`, summarized in `notebooks/ord_sensitivity_final.ipynb` and `notebooks/decision_support.ipynb`.

**Price of slack** (shift limit k = 30 min, no fairness cap, 46 days):

| Budget | Planned min / flight | Delay saved | Gain, lam 0.5 | Same plans, equal-cost view | Plan optimized for lam 1.0 |
|---|---|---|---|---|---|
| 1 | 0.85 | 2.17% | 1.25% | 0.33% | 0.33% |
| 2 | 1.74 | 4.26% | 2.37% (95% CI 2.16–2.56) | 0.47% | 0.47% |
| 3 | 2.66 | 6.30% | 3.41% | 0.51% | 0.52% |
| 5 | 4.31 | 9.51% | 4.79% | 0.06% | 0.21% |

- **Two different "equal-cost" numbers.** *Equal-cost view* (the "strict" columns in the result files) scores the plan built for lam 0.5 with a lam 1.0 penalty. *Optimized for lam 1.0* builds the plan for lam 1.0. They are different plans and give different answers at budget 5.
- **How the percentages are aggregated.** "Delay saved" and "planned min / flight" are means of the daily values. Pooled over all minutes, the budget-2 plan saves 3.6% of delay for 1.74 planned minutes per flight.
- **Headline setting** (lam 0.5, budget 2): 4.26% of delay saved for 1.74 planned minutes per flight, and the gain is positive on 46 of 46 days.
- **The cost of slack matters.** At the equal-cost view the gain is positive on 43 of 46 days at budget 2 and on only 28 at budget 5. Optimized for lam 1.0 at budget 5, it is positive on 34 of 46. The case for retiming rests on a planned minute being cheaper than an unplanned one, which is assumed, not measured.
- **Dropped days.** The runner skips a plan day with fewer operated ORD departures than 70% of the median day (751 of 1,072). That removes 2026-01-25 (snow, 595 departures) and 2026-03-15 (thunderstorm, 549), the two worst-disrupted test days. The next-lowest test day has 763, only 12 above the cutoff. With all 48 days (`--min-share 0`, file `experiment_results_unconditional_ms0.csv`) the headline falls from 2.37% to 2.31%, because the two days gain only 0.96% and 0.52%. Report 48 days as the primary figure where possible.
- **Optimized plan versus even slack** (same planned minutes, budget 2, with fairness cap): +2.36% against +0.23% at lam 0.5, and +0.47% against −1.67% in the equal-cost view. The optimized plan is better on all 46 days at both values.
- **By weather regime** (lam 0.5, budget 2): calm 2.65%, high wind 2.22%, snow / freezing 2.19%, low vis / ceiling 2.07%, thunderstorm 1.56%. Thunderstorm days benefit least. Regimes other than calm have only 4 to 8 test days, so treat them as indicative.
- **Shift limit k** (lam 0.5, 46 days): a 10-minute cap is as good as 30. Gain at budget 2 is 2.37% (k = 30), 2.38% (20), 2.41% (15) and 2.45% (10), with overlapping intervals (k = 10: 2.22–2.66). At budget 5, k = 10 can only plan 3.94 minutes per flight (4.33 for k = 30), so that comparison is not at equal planned minutes; the equal-cost view there is +0.60% for k = 10 against +0.06% for k = 30.
- **Capacity stress, k = 10** (lam 0.5, budget 2): if real capacity is 10% below the estimate, the gain is 2.49% and the equal-cost view is +0.72%, positive on all 46 days. If real capacity is 20% above it, the gain is 0.96% but the equal-cost view is −1.13%, and a 10-minute cap does not change that (k = 30: −1.07%). At budget 5 and k = 30, a plan assuming normal capacity scored 10% lower gains 5.17%, against 5.25% for a plan that assumed the lower capacity.
- **Regime weights** (lam 0.5, budget 2): team weights 2.37%, equal weights 2.38%, storm-heavy weights (thunderstorm and snow x3) 2.37%. The result is flat, which may mean the weights matter little or that the 3-day-per-regime scenario sample dominates.
- **Leave-one-day-out on training days** (lam 0.5, budget 2, 129 days): 2.36% overall, with calm 2.46% (74 days), high wind 2.38% (20), low vis 2.83% (9), snow 2.26% (10) and thunderstorm 1.61% (16). This has more days per thin regime but is not a pure held-out test (capacity profiles use all training days), and the same 70% rule removes 5 training days, including two of the worst delay days. Report it separately.
- **Forward in time** (chronological backtest; lam 0.5, budget 2, k = 30, 62 test days): train on January and February, test on March; train on June and July, test on August. Scenario weights, capacity profiles and minimum turnarounds are re-estimated from the training months only. The net gain is **2.20%** (95% interval 2.00–2.40%), positive on **62 of 62** days, against 2.31% for the random split. Across budgets 1, 2, 3 and 5 it is 1.19%, 2.20%, 3.13% and 4.71%; the equal-cost view at budget 2 is 0.58% and the break-even cost 1.25. Winter thunderstorm days (planned from only 2 training storm days) gain 1.30%. The test months are the harder ones (about 76,000 unplanned aircraft-minutes a day against 60,000 for the random test days), and this is one split of one year, so treat it as supporting evidence, not proof. Files: `backtest/chrono/`.
- **Forecasting a future day** (`src/forecast_calibration.py`, all 62 forward-in-time test days, budget 2, plans for lam 0.5): the planner sees only a day's schedule and the earlier months, plans, then scores the plan under every unseen earlier day's delay and weather pattern to forecast the outcome. The real net gain fell inside the forecast's 80% band on **71%** of days (73% if the day's weather regime was known in advance), so the band is slightly too narrow. It is well calibrated on calm days (82% inside, 34 days) and weak on thunderstorm days (33% inside, 12 days; the typical forecast is 0.8 points too high without weather information). On average the typical forecast is 0.15 points above the real outcome. At equal cost (lam 1.0) it is clearly optimistic: 37% inside the band, 0.23 points too high. Knowing the regime helps only modestly (mean gap 0.63 against 0.67 points), partly because there are few earlier storm days. Files: `backtest/chrono/reports/forecast_calibration.csv`.
- **Regime-aware planning** (knowing the regime in advance) does not help: 4.76% against 4.79% (budget 5).
- **Carrier fairness cap** (rho 1.5) costs almost nothing: 2.36% against 2.37% (budget 2).
- **Validation:** an independent simulator reproduces the held-out numbers to within 1e-11 (`notebooks/ord_simulator_check_final.ipynb`), and no plan breaks a minimum-turnaround rule.

Weather and delay (from the EDA notebooks): thunderstorm days average about 50 min of departure delay against 16 to 19 min on calm days, in both seasons. Weather explains somewhat less hourly delay in summer (R² 0.14) than in winter (0.18), but still more than hour of day (0.08).

## What the results mean for scheduling

Retiming helps a little, mostly by moving a minority of morning flights later so the runway queue is shorter, and only if a planned minute is cheaper than a surprise one. The figures below describe the headline plan (budget 2, lam 0.5, k = 30, no fairness cap, 46 test days). They were computed from `reports/plans/plans_unconditional_lam0.5_B2.parquet` and `reports/experiment_results_unconditional.csv`; there is no notebook for this breakdown yet.

**What the plan does.**
- It moves **181 of about 1,040 ORD departures per day (17%)** later, by 10 minutes on average among those moved. 54% of the moved flights shift only 5 minutes, and 5% shift the full 30.
- Moves concentrate in the morning bank: 25% to 32% of flights scheduled 08:00 to 10:59 are moved, against 10% to 15% in the evening.
- The share moved is 17% to 18% in every weather regime, so it is a standing schedule adjustment, not a storm response. This fits regime-aware planning not helping.
- Without the fairness cap the shifts fall unevenly across carriers: GoJet (G7) is 7% of departures but takes 14% of the minutes, SkyWest (OO) 20% and 26%, and American 16% and 8%. The cap (rho 1.5) costs almost nothing, so use it.

**How big the benefit is.**
- It saves about **2,100 minutes of unplanned delay per day** (roughly 35 aircraft-hours) out of a baseline of about 58,600, for about 1,816 planned minutes per day. The baseline counts every leg of the aircraft chains that touch ORD plus the model's ORD departure queue.
- **Where the saving comes from.** Averaged over the 46 test days at this setting (seed 0, `src/run_experiment.py` model rules), **83% of the saving is a shorter ORD departure queue**, about 10% is the ORD departures' own delay and about 7% is delay on the aircraft's later legs. So the benefit is mostly flights being spread out of crowded 5-minute windows at the runway, and little of it is slack absorbing delay passed along aircraft chains or landing at other airports. (The queue is about 10% of the baseline, 5,900 of 58,600 aircraft-minutes a day, and the plan removes roughly 30% of it.)
- **That makes the capacity estimate the weak link.** The queue is a *modeled* quantity: it is built from the capacity estimate (the departure p95), not observed. BTS taxi-out is subtracted out so queue wait is not counted twice. If the capacity estimate is wrong, most of the benefit moves with it, which is why the capacity stress runs hit the results hard.
- **Exchange rate:** each planned minute saves about 1.2 minutes of unplanned delay at budget 1, 1.16 at budget 2 and 1.03 at budget 5. The extra minutes between budgets 3 and 5 return 0.89. Retiming is close to a one-for-one swap.
- So the value rests on the cost ratio `lam`, which the data cannot measure (BTS has no passenger, crew or gate data): 2.4% net at lam 0.5, about 0.5% at lam 1.0.

**Practical reading.**
1. **It is a modest tool.** About 4% less unplanned delay will not change O'Hare's ranking; weather, air traffic control and propagation still dominate.
2. **Targeting is the point.** Spreading the same planned minutes evenly gives +0.23% at lam 0.5 and −1.67% at equal cost, against +2.36% and +0.47% for the targeted plan. Blanket padding does not work.
3. **A 10-minute cap is an easy policy.** It is as good as 30 in these results.
4. **About 2 to 3 planned minutes per flight is the useful range.** At equal cost the gain peaks near 3 and falls by 5.
5. **Storm days benefit least** (1.56% against 2.65% on calm days). Retiming cannot recover capacity that weather removed; it helps on ordinary congested days.
6. **Capacity risk.** If real capacity is 20% above the estimate, the equal-cost view turns negative (−1.1%): the plan moves flights out of congestion that does not appear. The capacity estimate (the departure p95) can understate real capacity, so this exposure is real. Because most of the benefit is the modeled queue, a better capacity estimate is the most useful next improvement.

**What not to claim.** Dollars or passenger minutes (the unit is aircraft delay minutes); that airlines would hit a retimed schedule (gates, crews and demand responses are not modeled); precise regime results (regimes other than calm have 4 to 8 test days); or the 46-day figure as the final word (all 48 days gives 2.31%). The results are an upper bound on coordination gains, and the model understates real delay by about 7.5%.

## Requirements

- **Python 3.13** (the Anaconda base was used) with `pandas`, `numpy`, `scipy` (1.6 or later, for HiGHS), `pyarrow`, `matplotlib` and `jupyter`; the dashboard also needs `streamlit` and `plotly`. Versions used: pandas 2.2.3, numpy 2.1.3, scipy 1.15.3, matplotlib 3.10.0, streamlit 1.45.1, plotly 5.24.1.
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

Sensitivity runs use the same script with extra options (each writes its own file, tagged in the name):

```bash
python src/run_experiment.py --all --lams 0.5 --budgets 1 2 3 5 --k 10                    # shift limit (k = 10, 15, 20; default 30)
python src/run_experiment.py --all --lams 0.5 --budgets 2 --regime-weights uniform        # scenario mix: default | uniform | stormy
python src/run_experiment.py --all --lams 0.5 1.0 --budgets 1 2 3 5 --min-share 0         # keep every day (default skips days under 70% of the median)
python src/run_experiment.py --all --lams 0.5 --budgets 1 2 3 5 --plan-split train        # leave-one-day-out on training days
```

The chronological (forward-in-time) backtest builds its own inputs and writes to `backtest/chrono/`, so nothing in `reports/` is touched:

```bash
python src/build_chrono_split.py                          # split Jan-Feb / Mar and Jun-Jul / Aug; rebuild weights, capacity, turnarounds from the training months
python src/run_experiment.py --root backtest/chrono --all --budgets 1 2 3 5 --lams 0.5 1.0 --min-share 0
python src/forecast_calibration.py                        # optional: how reliable is the "plan a future day" forecast (a few minutes)
```

Each run writes `reports/experiment_results_<mode><tag>.csv` and, with `--export-plans`, the plan files in `reports/plans/`. **A rerun overwrites the committed result files of the same name**, so work on a copy of the repo or back them up first. See `python src/run_experiment.py --help` for the other settings (`--cap-mult`, `--cap-mult-eval` for the capacity sensitivity, `--regime-aware`, `--k`).

The committed result files were produced by Sola with a range of such settings, and the exact commands used for each are not recorded. The commands above are reconstructed from the script's options and file naming, and have **not been re-run** as part of this README update. A 46-day run takes roughly 5 to 8 minutes.

Finally, the evaluation notebooks read the results and check them:

```
notebooks/ord_simulator_check_final.ipynb    # independent simulator reproduces the held-out numbers
notebooks/ord_even_slack_check_final.ipynb   # even-slack baseline versus the optimized plan
notebooks/ord_sensitivity_final.ipynb        # price-of-slack curve and sensitivities
notebooks/decision_support.ipynb             # findings, a one-day rerun with your own settings, and the policy recommendation
```

The raw flight CSVs and `ord_chains.parquet` are stored with Git LFS (see Requirements).

### Dashboard

A local Streamlit app for a schedule coordinator. It is not hosted; run it from the repo root:

```bash
streamlit run app/dashboard.py
```

Three controls sit at the top (the cost of a planned minute, the amount of schedule change, and later the day), and everything else is under **Advanced settings** in the sidebar. Four screens, one question each:

1. **The answer** (reads `reports/`, no solving). A plain-language verdict, a waterfall of an average day (unplanned delay avoided, minus the cost of the planned minutes, equals the net), a break-even chart (net gain against the cost of a planned minute, one line per budget, with a green "the plan pays" zone and a red zone), and a heatmap of when the model adds slack across all test days, grouped by weather regime.
2. **One day, step by step.** Pick a held-out test day. Step 1 shows the published schedule against the capacity estimate in 15-minute windows (red where scheduled above it). Step 2 is the recommendation: how many flights move and by how much, a lane chart with one arrow per moved flight grouped by carrier, the biggest moves, and a **download of the retimed schedule for the day (CSV)**. Step 3 replays the plan against what actually happened: the modeled runway wait with and without the plan, and where the saving lands. Steps 1 and 3 solve the day live (about a second per solve once the flight data is loaded, which takes a few seconds) and need `data/processed/ord_chains.parquet` (Git LFS) and pyarrow 26 or later. Without them the screen says so and shows the saved plans and the download only.
3. **What could go wrong.** One dot per test day (all 48, including the two skipped storm days) showing the plan helps most on ordinary days, and a chart of the break-even cost if real capacity is 0.9x, 1.0x or 1.2x the estimate (plans limited to 10-minute moves), plus a list of what the analysis does not cover.
4. **Plan a future day.** Pretend it is the evening before. Pick a day in March or August; the planner sees only that day's published schedule and the earlier months (January and February; June and July), builds the plan, and shows the plan (lane chart and the same CSV download), then simulates it under every unseen earlier day's delay and weather pattern. The result is a forecast, not one number: a typical net gain, a likely range (10% to 90%), the chance the plan loses money, a histogram, and the same outcomes by weather regime. An optional weather outlook narrows the simulation to earlier days with that weather. A checkbox then **reveals what actually happened** and where it landed in the forecast, and a reliability panel shows the forecast against the real outcome for all 62 test days. It needs `backtest/chrono/` (see Quick start) and the flight data; the plan is built when you press the button, which takes a few seconds.

Sidebar **Advanced settings** (collapsed by default) hold the analyst controls: include the two skipped days, the longest allowed move, which cost the plans were built for, and, for the live day only, the capacity the plan assumes versus reality, the fairness cap, same-regime scenarios and the scenario draw. The earlier all-controls version is kept as `app/analyst_dashboard.py` (`streamlit run app/analyst_dashboard.py`).

Notes for the live day: the per-leg delays behind the charts come from a forward pass written from `docs/MODEL_RULES_for_simulator.md`; the app checks it against the model's own scorer on every solve and reports the result (it matched exactly in testing). Plans use 3 sampled training days per regime, so a single day's numbers move a little with the scenario draw (for example 2026-01-01's net gain ranged from 2.07% to 2.32% over ten draws). Seed 0 reproduces the committed result for the first day of a run; other days in `reports/` used one shared random stream and can differ slightly. The 15-minute chart is a presentation choice: the model itself works in 5-minute windows (about 51 a day are over capacity at that scale, 16 in 15-minute windows, and under 2 hours at hourly scale). Loading the flight data peaks near 4 GB of memory (the chains file has 2.5 million rows). The app was tested with Streamlit's test harness, not in a browser.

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
│   ├── build_chrono_split.py           builds the inputs for the chronological (forward-in-time) backtest
│   ├── forecast_calibration.py         scores the "plan a future day" forecast on all 62 forward-in-time test days
│   └── gate_test.py                    legacy early in-sample test; superseded by run_experiment.py
├── tests/
│   ├── test_ord_model.py               four sanity tests on small hand-made cases
│   └── make_synthetic.py               fake data with the README schema, to test the plumbing only
├── app/
│   ├── dashboard.py                    coordinator dashboard (3 screens, plan download)
│   ├── analyst_dashboard.py            the first, all-controls version of the dashboard
│   ├── common.py                       data helpers for the dashboard (reads reports/)
│   ├── charts.py                       the dashboard's Plotly figures
│   ├── forecast.py                     plan a future day from earlier months only and forecast the outcome (screen 4)
│   └── day_viewer.py                   live solver and scorer for one test day (used by both dashboards)
├── requirements.txt                    Python packages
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
│   ├── decision_support.ipynb          for a coordinator: findings from saved results, rerun one day with your own settings, recommendation
│   └── ord_evaluation_sensitivity.ipynb  superseded draft of the evaluation harness (placeholder runner, no real results; has a banner saying so)
├── backtest/chrono/                    forward-in-time backtest: inputs (data/processed/), results (reports/), split summary, run log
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
| `experiment_results_unconditional_k{10,15,20}.csv` | Shift-limit sensitivity at lam 0.5 (budgets 1, 2, 3, 5); the default k = 30 is in `experiment_results_unconditional.csv`. |
| `experiment_results_unconditional_cap1_eval{0.9,1.2}_k10.csv` | The capacity stress runs with a 10-minute shift limit. |
| `experiment_results_unconditional_w{uniform,stormy}.csv` | Regime-weight sensitivity at budget 2 and lam 0.5 (equal weights per regime; thunderstorm and snow x3). |
| `experiment_results_unconditional_ms0.csv` | Every test day kept (`--min-share 0`): 48 days, including the two skipped storm days. |
| `experiment_results_unconditional_loo-train.csv` | Leave-one-day-out on training days (129 days). Not a pure held-out test; report separately. |
| `even_slack_comparison_*.csv` | Optimized plan against an even-slack plan with the same planned minutes. |
| `../backtest/chrono/reports/experiment_results_unconditional_ms0.csv` | The chronological backtest: 62 test days (March and August), plans built from the earlier months only. Companion files in `backtest/chrono/`: `split_summary.csv` (days per regime and split), `capacity_cells_training_only.csv` and `data/processed/` (the re-estimated inputs). |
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
- **Test-day coverage.** The split holds out 48 days, but the main results cover 46. `run_experiment.py` skips a plan day with fewer operated ORD departures than 70% of the median day, which removes 2026-01-25 (snow) and 2026-03-15 (thunderstorm), the two worst-disrupted test days (the next-lowest day is only 12 departures above the cutoff). The rule uses realized cancellations, so it leaves out the hardest days and flatters the headline slightly: 2.37% on 46 days against 2.31% on all 48 (`--min-share 0`). Report 48 days as primary where possible.
- **Thin regimes.** Test days per regime are calm 25, high wind 8, thunderstorm 5, low vis / ceiling 4 and snow / freezing 4. Results outside calm are indicative only. Summer has no snow regime, and summer low-vis has just 4 training days.
- **Only a sample of training days is used as scenarios:** 3 per regime and season, not every training day.
- **Most of the benefit is a modeled queue.** At the headline setting 83% of the saving is a shorter modeled ORD departure queue (about 10% is the ORD departures' own delay and 7% later legs). The queue is built from the capacity estimate, so the results depend heavily on it (see "What the results mean for scheduling").
- **Departures-only queue.** Arrivals into ORD are fixed and do not use runway capacity in the queue. The model uses `cap_dep`, the departure p95, which can understate or overstate what is available depending on arrival load (the separate departure and arrival p95s are reached in different hours).
- **Capacity sensitivity covers few settings.** The k = 30 capacity cases were run mostly at a single setting (lam 0.5, budget 5); only a plan at normal capacity scored at 1.2x covers budgets 1, 2, 3 and 5. The k = 10 runs cover budgets 1, 2, 3 and 5 for real capacity 0.9x and 1.2x. If real capacity is well above the estimate, the equal-cost view turns negative.
- **The future-day forecast is a little optimistic and overconfident.** Its 80% band contains the real outcome on 71% of days, it is weak on thunderstorm days (33%), and at equal cost it is too high by about 0.2 points. The day's schedule and aircraft rotations come from the day itself, and other days' delays are mapped onto it by carrier, flight number and origin, so it is a simulation, not a prediction from a real future schedule.
- **The forward-in-time test is one split of one year.** It supports the headline (2.20% against 2.31%) but is not independent proof: there are two seasons, the test months are the harder ones, and some regimes have very few training days (winter thunderstorm has 2). It still computes two small things on all days: the median ORD taxi-out used to separate queue wait from taxi-out, and the regime labels (a fixed rule on observed weather). It uses `--min-share 0`, so no day is skipped.
- **Not varied.** The number of scenario days per regime (fixed at 3), `lam` (0.5 and 1.0 only), the queue weight and the 5-minute step. The shift limit and regime weights have now been run (see Results); the regime-weight result is flat, which may reflect the small scenario sample. The regime-aware runs are a different experiment (perfect knowledge of the regime), not a weights sensitivity.
- **Gains depend on `lam`.** State which `lam` each number uses; at `lam = 1.0` the gains are small. Also state whether a number is the equal-cost view of a lam 0.5 plan or a plan optimized for lam 1.0 (they differ, see Results).
- **Leave-one-day-out is not a pure held-out test.** Capacity profiles and regime weights are estimated on all training days, including the plan day, and the 70% rule skips 5 training days (two of the worst delay days). Report it separately from the held-out results.
- **Draft notebook.** `ord_evaluation_sensitivity.ipynb` is an earlier draft with a placeholder runner and an optional fake-data self-test. Do not quote it; use the `_final` notebooks.
- **Assumptions not re-measured:** the 240 min layover cutoff. The 25 min minimum turnaround is still used in `eda.ipynb` and `eda_summer.ipynb` for arc counting; the model should use the estimated values instead.

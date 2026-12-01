# Retiming model (Sola): files

A short guide to the model code. For the project overview, results and how to run the whole pipeline, see `README.md`.

| File | What it does |
|---|---|
| `src/ord_model.py` | Core LP (scipy + HiGHS). No data loading. |
| `src/run_experiment.py` | The held-out experiment runner. For each plan day (default: the test days) it builds scenarios from **training** days of the same season only, solves the LP, scores the plan on the day's realized delays, and writes `reports/experiment_results_<mode><tag>.csv`. With `--export-plans` it also writes the plan files to `reports/plans/`. |
| `src/make_even_slack.py` | Builds the even-slack comparison plan (same total planned minutes as an optimized plan, spread evenly) and scores both with the same rules. |
| `src/gate_test.py` | **Legacy.** The early S2 in-sample gate test, superseded by `run_experiment.py`. Kept for reference; it writes `reports/gate_test_results.csv`, which is not in the repo. |
| `tests/test_ord_model.py` | Four sanity tests on small hand-made cases. |
| `tests/make_synthetic.py` | Builds fake data with the README schema, to test the plumbing. Numbers from it mean nothing. |
| `docs/S1_formulation_spec.md` | Formulation spec v0.3, updated to match the code (5-minute queue bins, hourly capacity profile, by-airport minimum turnaround, scenario selection). |
| `docs/MODEL_RULES_for_simulator.md` | The rules as implemented, with units, settings and the plan-file format. Treat this as authoritative. |

## Run (from the repo root)

    python tests/test_ord_model.py                    # expect 4 lines starting with "ok"
    python src/run_experiment.py --all --budgets 1 2 3 5 --lams 0.5 1.0 --export-plans
    python src/run_experiment.py --all --budgets 2 --lams 0.5 --rho 1.5 --export-plans
    python src/make_even_slack.py --plan reports/plans/plans_unconditional_lam0.5_B2_rho1.5.parquet

Run `python src/run_experiment.py --help` for the other options (`--cap-mult`, `--cap-mult-eval`, `--regime-aware`, `--k`, `--scen-per-regime`). A rerun overwrites the committed result files of the same name, so work on a copy or back them up first.

## Inputs the model reads (`data/processed/`)

`ord_chains.parquet`, `day_index.csv`, `scenario_weights.csv`, `capacity_profiles.parquet` (its `cap_dep` column) and `ord_min_turnaround.csv`. If a column name differs, `run_experiment.py` prints the missing names and the columns it found; edit the column-name dict near the top of the file. If `capacity_profiles.parquet` or `ord_min_turnaround.csv` is missing, it falls back to a realized-throughput proxy or a constant minimum turnaround and prints a warning.

Needs: numpy, pandas, scipy (>= 1.6), pyarrow (26 or later to read the committed plan files).

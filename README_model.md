# Retiming model (Sola): files

| File | What it does |
|---|---|
| `src/ord_model.py` | Core LP (scipy + HiGHS). No data loading. |
| `src/gate_test.py` | S2 gate test: loads `data/processed/ord_chains.parquet` and `ord_flights_wx.parquet`, builds scenarios from training days, solves, prints and saves a results table to `reports/gate_test_results.csv`. |
| `tests/test_ord_model.py` | Four sanity tests on small hand-made cases. |
| `tests/make_synthetic.py` | Builds fake data with the README schema, to test the plumbing. Numbers from it mean nothing. |
| `docs/S1_formulation_spec.md` | Formulation spec v0.2. |

Run (from the repo root):

    python tests/test_ord_model.py     # expect 4 lines starting with "ok"
    python src/gate_test.py            # real data, auto-picks one plan day per weather regime

If a column name differs, `gate_test.py` prints the missing names and the columns it found. Edit the `COL` dict at the top of the file.
Needs: numpy, pandas, scipy (>= 1.6), pyarrow.

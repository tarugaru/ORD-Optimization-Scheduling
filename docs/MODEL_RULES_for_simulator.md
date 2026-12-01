# Model rules for the simulator (A2) and settings (S3/S4/S5)

Written for Sadaf. If your simulator follows these rules, it should reproduce the `ho_base_delay_min` column of `reports/experiment_results_unconditional.csv` for each test day (unchanged schedule), and the `ho_delay_saved_min` of a plan when you score the plan files.

## 1. Objects

- **Legs:** all legs of every aircraft-day chain that touches ORD that day (`ord_chains.parquet`, operated or diverted), including legs at other airports. Legs are ordered by `leg_idx` within `chain_id`.
- **Previous leg:** leg `p` precedes leg `l` only if `valid_turn` is True (same airport, same day, 0-240 min). Otherwise `l` has no predecessor.
- **Planned shift `s`:** minutes a **ORD departure** is pushed later (0, 5, ..., 30). Every other leg has `s = 0`. A shifted departure moves its scheduled arrival by the same `s`.

## 2. Inputs per leg (from the day being scored)

- `turn_l` = `sched_turn` (scheduled ground time before `l`, minutes).
- `m_l` = minimum turnaround at the leg's origin airport: `min_turn_used` from `ord_min_turnaround.csv` (25 if the airport is missing).
- Own delay `e_l` = `max(0, DepDelay_l - max(0, ArrDelay_p - (turn_l - m_l)))` for operated legs with a predecessor; `max(0, DepDelay_l)` for legs without one; 0 for non-operated legs.
- En-route delta `g_l` = `ArrDelay_l - DepDelay_l`. For ORD departures subtract the excess taxi-out: `max(0, TaxiOut_l - nominal)`, where `nominal` is the median `TaxiOut` of all operated ORD departures in `ord_chains`. 0 for non-operated legs.

## 3. Delay passing from one flight to the next (the propagation rule)

For a leg `l` with predecessor `p`:

    slack_l = (turn_l + s_l - s_p) - m_l
    d_l     = max( e_l , d_p + g_p + W_p - slack_l )

For a leg without predecessor: `d_l = e_l`. `d_l` is the **unplanned departure delay** against the (shifted) schedule. `W_p` is the ORD queue wait of `p` (section 4) if `p` is an ORD departure, else 0.

Worked example: `turn = 40`, `m = 25`, `d_p = 20`, `g_p = 0`, `W_p = 0`, `e_l = 0`.
- No shift: `slack = 15`, so `d_l = max(0, 20 - 15) = 5`.
- `s_l = 10`: `slack = 25`, so `d_l = max(0, 20 - 25) = 0`.

## 4. Queue at ORD (departures only)

- Time bins of **5 minutes** (`b = floor(minute_of_day / 5)`).
- ORD departure `j` with scheduled minute `t_j` and shift `s_j` falls in bin `floor((t_j + s_j) / 5)`. `n_b` = number of ORD departures in bin `b`.
- Capacity per bin: `cap_b = max(cap_dep(hour of b) * 5 / 60, 1)`, with `cap_dep` from `capacity_profiles.parquet` (flights per hour; hours outside 06-21 use the day's median; multiplied by the capacity multiplier).
- Queue: `q_b = max(0, q_(b-1) + n_b - cap_b)`, `q = 0` before bin 0.
- Wait of ORD departure `p`: `W_p = 5 * q_(b0) / cap_(b0)` minutes, where `b0 = floor(t_p / 5)` is its **original** (unshifted) bin. This is an approximation; an exact flight-level queue is a good second check.

## 5. What is scored

- **Unplanned delay minutes** `D = sum over legs of d_l + 5 * sum over bins of q_b` (this is `delay_min`).
- **Planned minutes** `P = sum of s_j` (this is `shift_total_min`).
- **Gain** (% of baseline): `100 * [(D_base - D_plan) - lam * P] / D_base`. `lam = 1` is the strict version (`ho_wgain_pct_strict`).

## 6. Settings and units

| Setting | Value / unit |
|---|---|
| Budget `B` | average planned minutes per ORD departure (total budget = `B` x number of ORD departures that day); tested 1, 2, 3, 5 (also 10, 20) |
| Shift limit `k` | 30 minutes, later only (`allow_early = False`); shift step 5 min |
| `lam` | no unit: cost of 1 planned minute relative to 1 unplanned minute; tested 0.5 and 1.0 |
| Queue weight `mu` | 1.0; queue bin 5 min |
| Capacity multiplier | no unit, multiplies `cap_dep`; tested 0.9, 1.0, 1.2 (plan and scoring, or scoring only) |
| Regime weights | `scenario_weights.csv`; 3 training days per regime and season (15 winter, 12 summer scenarios), each day weighted by regime weight / 3; seed 0 |
| Fairness cap `rho` (add-on J) | each carrier's average shift <= `rho` x overall average; tested 1.5 |
| Shift limit `k` (sensitivity) | 10, 15, 20, 30 minutes (default 30); file names get `_k<k>` |
| Regime weights (sensitivity) | `default` (team file), `uniform` (equal per regime), `stormy` (thunderstorm and snow x3); file names get `_w<name>` |
| Minimum day size | days with fewer ORD departures than 70% of the median day are skipped (`--min-share 0` keeps every day); the skipped days are printed |
| Leave-one-day-out | `--plan-split train`: plan days are training days and the plan day is removed from its own scenario pool. More days per thin regime, but capacity profiles use all training days (small leak), so report these separately from the held-out test results; file names get `_loo-train` |
| Solve time | about 1 second per solve; 5–12 seconds per plan day when a run covers 8 settings, so a 46-day run takes roughly 5–8 minutes. Dozens of sensitivity runs are feasible. |

## 7. Plan files

`reports/plans/plans_<mode>_lam<lam>_B<budget>[_cap<m>_eval<m>][_rho<r>].parquet`, one row per ORD departure per plan day (zeros included):
`plan_day, flight_id, chain_id, leg_idx, tail, carrier, flightnum, origin, dest, sched_dep_min, shift_min, shift_lp`.

- `shift_min` is the plan that was scored (rounded to 5 minutes). Use this one. `shift_lp` is the raw LP value.
- Join on `(plan_day, chain_id, leg_idx)`. `flight_id` is built as `YYYYMMDD_<carrier><flightnum>_<origin>_<dest>_<CRSDepTime>`.
- Plans for a test day use training-day scenarios only. `example_plan_one_day.csv` is one day of the first setting, for the end-to-end check.
- Headline setting proposal: `mode = unconditional`, `lam = 0.5`, `B = 2`, no fairness cap. Files with `_rho1.5` are the S6 variant.

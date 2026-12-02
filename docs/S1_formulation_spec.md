# S1: Formulation spec, schedule retiming at O'Hare (v0.3)

Owner: Sola. Status: draft for team review. Items marked **[decide]** need a team decision.
v0.2 replaced v0.1: the shift penalty `lam` is the key parameter, not a tie-breaker (see section 5).
**v0.3 updates the text to match the implemented code** (`src/ord_model.py`, `src/run_experiment.py`; the rules as implemented are in `MODEL_RULES_for_simulator.md`). Changes from v0.2: queue bins are 5 minutes (not 15); capacity is an hourly profile from `capacity_profiles.parquet` (not a day-regime p90); the minimum turnaround is the by-airport table; scenario selection is described (section 2). The open **[decide]** items in section 6 are unchanged except for notes on what the code currently does. Sensitivity options added since: `--k` (shift limit), `--regime-weights` (`default`, `uniform` equal per regime, `stormy` thunderstorm and snow x3), `--min-share` (minimum day size, default 0.7) and leave-one-day-out (`--plan-split train`).

## 1. What we are solving

For one plan day, push the scheduled departure of each O'Hare (ORD) departure later by a few minutes to reduce expected unplanned delay over historical-day scenarios. The decision moves slack between turnarounds and moves departures between 5-minute queue bins at a shared runway.

## 2. Notation

- Aircraft chains: ordered legs `l` per aircraft-day. `t_l` scheduled departure (minutes after midnight, ORD local). `turn_l` scheduled turnaround before leg `l`. `m_l` minimum turnaround before the leg: `min_turn_used` for the leg's origin airport from `data/processed/ord_min_turnaround.csv` (airport level; 25 min if the airport is missing).
- `J` = ORD departures (the decision set).
- Scenarios `w` = training days of the plan day's season, weight `p_w`.
  - Selection as implemented: for each weather regime, `n` training days are sampled at random (`--scen-per-regime`, default 3, seed 0), and each gets weight (regime weight from `data/processed/scenario_weights.csv`) / `n`, normalised to sum to 1. A plan day never uses a test day.
  - Matching: each plan-day flight takes `e, g` from one training day `w` as follows: the same carrier, flight number and origin on day `w`; else the mean for the same carrier, origin and scheduled hour; else the mean for the same origin and hour; else 0.
  - `e_l(w) >= 0` own departure delay: `max(0, DepDelay - max(0, previous ArrDelay - (turn - m)))`.
  - `g_l(w)` en-route delta: `ArrDelay - DepDelay`, minus excess taxi-out (above the median ORD taxi-out) for ORD departures, so queue wait is not counted twice.
  - `cap(w)` ORD departures per hour, one value per clock hour (a 24-hour profile) for scenario day `w`, from `data/processed/capacity_profiles.parquet` (column `cap_dep`). Each hour's value is the 95th percentile of realized hourly departures for that hour's own weather condition (season x hourly regime), estimated on training days only over hours 06-21; thin cells (under 40 hours) use the value pooled across seasons. Hours outside 06-21 use the day's median. A proxy, not observed capacity. If the file is missing, the code falls back to a day-regime p95 of realized hourly departures with a floor of 20.
- Shift options: `delta` in `{0, W, 2W, ..., k}` minutes (defaults `W = 5`, `k = 30`). `QW = 5` minute queue bins. Keep `QW = W`: with a wider queue bin, a shift across a bin edge is credited a full bin of queue relief, which inflated gains in an earlier run.

## 3. Variables

- `x[j,delta]` in `[0,1]`: share of departure `j` placed at shift `delta`. LP = continuous (fluid relaxation); MIP = binary.
- `s_j = sum x[j,delta] * delta`, `a_j >= s_j` (planned shift minutes).
- Per scenario: `d_l(w) >= e_l(w)` unplanned departure delay against the shifted schedule; `q_t(w) >= 0` queue at ORD at the end of bin `t`.

## 4. Model

**Objective:** `min  sum_w p_w * [ sum_l d_l(w) + mu * QW * sum_t q_t(w) ]  +  lam * sum_j a_j`

**Constraints**
1. `sum_delta x[j,delta] = 1` for each ORD departure.
2. Budget: `sum_j a_j <= B`.
3. Turn feasibility, each turn `(p -> l)`: `s_l - s_p >= min(m_l - turn_l, 0)` (never make a turn worse than the minimum). A shifted departure also shifts its scheduled arrival, so the next turn loses slack.
4. Queue: `q_t(w) >= q_{t-1}(w) + n_t - cap_bin(w)`, where `n_t` = departures placed in bin `t` and `cap_bin = max(cap(hour of t) * QW / 60, 1)` (at least one departure per bin).
5. Propagation, each turn `(p -> l)`: `d_l(w) >= d_p(w) + g_p(w) + wait_p(w) - (turn_l - m_l) - s_l + s_p`, with `wait_p(w) = QW * q_t(w) / cap_bin(w)` for an ORD departure `p` (bin of its original time; an approximation that keeps the model linear).
6. Add-on J: for each carrier, average `a_j` at most `rho * B / |J|` (default `rho = 1.5`).

All constraints are linear and `d`, `q` are minimized with positive weights, so no binaries are needed. HiGHS solves it as an LP.

## 5. Why `lam` is the key parameter (found while testing)

Moving a flight later by `s` minutes converts some unplanned delay into planned delay, roughly minute for minute (for a queue, a flight must move past the end of the queue to avoid it, which costs about the wait it avoids). So with `lam = 1` the model finds no gain at all; the tests in `tests/test_ord_model.py` check this. Gains exist only if a planned minute is cheaper than an unplanned one (`lam < 1`), for example because passengers, crews and gates can plan around a published change.

Consequences for the project:
- The deliverable is a tradeoff curve: unplanned delay minutes saved vs. planned shift minutes spent, for several `lam` and `B`. That is the "price of slack" curve.
- **[decide]** The range of `lam` we present (proposal: 0.25 to 0.5) and the reason we give for it. We should say plainly that it is an assumption.
- The evaluator (Sadaf) reports both: unplanned delay on the held-out day, and total minutes against the original schedule (`lam = 1`).
- Early shifts are off by default (`allow_early = False`). With early shifts, the model can "gain" by relabeling flights earlier; keep them off unless the team decides otherwise.

## 6. Decisions the team needs to make

Status as of v0.3: these are still open for the team. The notes say what the code currently does.

1. **[decide]** `lam` range and its justification (section 5). *Code: the committed runs use `lam` = 0.5 and 1.0 (the v0.2 proposal of 0.25 to 0.5 was not used). Report whether a number is the equal-cost (`lam = 1`) view of a lam 0.5 plan or a plan optimized for `lam = 1`; they are different.*
2. **[decide]** Scenario matching: one training day `w` for all flights (keeps day-level correlation); each plan-day flight takes `e, g` from the same flight number and origin on day `w`, else same carrier, origin and scheduled hour, else same origin and hour. *Code: implemented as proposed, with a final fallback to the same origin and hour, then 0 (section 2).*
3. **[decide]** Capacity definition. *Code: the hourly p95 profile described in section 2, not the v0.2 day-regime p90 with a floor of 20.*
4. **[decide]** Defaults `k`, `W`, `QW`, and the budget grid for the sensitivity analysis. *Code: default `k = 30`, `W = 5`, `QW = 5`; budgets 1, 2, 3 and 5 minutes per ORD departure in the committed results (the rules file also mentions 10 and 20, which are not in them). The shift limit has been run at `k` = 10, 15, 20 and 30 (`--k`): at lam 0.5 a 10-minute cap is as good as 30, with overlapping intervals.*

## 7. Known limitations

- Queue wait is attributed by the original bin, not the shifted bin.
- Arrivals into ORD are fixed and do not use runway capacity in the queue (departures-only proxy).
- No crew, maintenance or gate constraints.
- Results are model-based: delays under a new schedule are never observed.
- Plan days with fewer operated ORD departures than 70% of the median day are skipped by default (`--min-share`). This drops the two worst-disrupted test days (2026-01-25 snow, 2026-03-15 thunderstorm) and, in leave-one-day-out, five training days. It flatters headline gains slightly (2.37% on 46 days against 2.31% on 48, lam 0.5, budget 2); use `--min-share 0` for all days.
- Leave-one-day-out removes the plan day from its own scenario pool, but capacity profiles and regime weights are still estimated on all training days, so it is not a pure held-out test.
- The LP objective is in-sample on the scenarios. The held-out evaluation scores each plan on the plan day's realized delays (`run_experiment.py`; results in `reports/`), and an independent simulator reproduces those scores.
- The model's zero-shift delay is on average 7.5% below the real delay on the test days (16.5% below on snow days), because it counts the larger of a flight's own and inherited delay, not their sum.
- Capacity uses the departure p95 (`cap_dep`) alone. Departure and arrival p95s are reached in different hours, so the departure value can understate or overstate what is available depending on arrival load.

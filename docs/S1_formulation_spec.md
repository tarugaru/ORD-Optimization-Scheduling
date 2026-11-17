# S1: Formulation spec, schedule retiming at O'Hare (v0.2)

Owner: Sola. Status: draft for team review. Items marked **[decide]** need a team decision.
v0.2 replaces v0.1. What changed: the shift penalty `lam` is now the key parameter, not a tie-breaker (see section 5).

## 1. What we are solving

For one plan day, push the scheduled departure of each O'Hare (ORD) departure later by a few minutes to reduce expected unplanned delay over historical-day scenarios. The decision moves slack between turnarounds and moves departures between 15-minute queue bins at a shared runway.

## 2. Notation

- Aircraft chains: ordered legs `l` per aircraft-day. `t_l` scheduled departure (minutes after midnight, ORD local). `turn_l` scheduled turnaround before leg `l`. `m_l` minimum turnaround (default 25 min; replace with the by-airport table from add-on B).
- `J` = ORD departures (the decision set).
- Scenarios `w` = training days, weight `p_w`.
  - `e_l(w) >= 0` own departure delay: `max(0, DepDelay - max(0, previous ArrDelay - (turn - m)))`.
  - `g_l(w)` en-route delta: `ArrDelay - DepDelay`, minus excess taxi-out (above the median ORD taxi-out) for ORD departures, so queue wait is not counted twice.
  - `cap(w)` ORD departures per hour for that day's weather regime: 90th percentile of realized hourly departures (hours 7-21), floor 20. A proxy, not observed capacity.
- Shift options: `delta` in `{0, W, 2W, ..., k}` minutes (defaults `W = 5`, `k = 30`). `QW = 15` minute queue bins.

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
4. Queue: `q_t(w) >= q_{t-1}(w) + n_t - cap_bin(w)`, where `n_t` = departures placed in bin `t` and `cap_bin = cap * QW / 60`.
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

1. **[decide]** `lam` range and its justification (section 5).
2. **[decide]** Scenario matching: one training day `w` for all flights (keeps day-level correlation); each plan-day flight takes `e, g` from the same flight number and origin on day `w`, else same carrier, origin and scheduled hour, else same origin and hour.
3. **[decide]** Capacity definition (90th percentile by regime) and floor.
4. **[decide]** Defaults `k`, `W`, `QW`, and the budget grid for the sensitivity analysis.

## 7. Known limitations

- Queue wait is attributed by the original bin, not the shifted bin.
- Arrivals into ORD are fixed and do not use runway capacity in the queue (departures-only proxy).
- No crew, maintenance or gate constraints.
- Results are model-based: delays under a new schedule are never observed.
- The gate test is in-sample on training days; held-out evaluation comes later.

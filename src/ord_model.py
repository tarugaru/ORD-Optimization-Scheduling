"""ORD schedule retiming: core LP (spec v0.2).

No data loading in this file. Build an `Instance` (one plan day) and a `Scenarios`
object (training-day delays), then call `solve`.

Model in one paragraph
----------------------
Each ORD departure j can be pushed later by s_j minutes (0 <= s_j <= k; allow_early=True
also allows earlier). d_l is the unplanned departure delay of leg l against the shifted
schedule. A fluid queue at ORD (bins of QW minutes) adds queue minutes and passes a wait
on to the aircraft's later legs. Objective = expected unplanned delay (d plus queue
minutes) + lam * (planned shift minutes).

IMPORTANT: lam is not a tie-breaker, it is THE key parameter. It says how much one planned
minute of schedule change costs relative to one minute of unplanned delay. With lam = 1
there is no gain at all (delay is only converted into a planned shift, minute for minute).
Gains exist only if planned minutes are cheaper than unplanned ones (lam < 1). Report the
tradeoff curve (delay minutes saved vs shift minutes spent), not a single number.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


@dataclass
class Instance:
    """One plan day. Legs are all legs of aircraft-day chains that touch ORD."""
    t: np.ndarray            # (L,) scheduled departure, minutes after midnight (used for ORD departures)
    prev: np.ndarray         # (L,) previous leg in the chain if it is a valid turn, else -1
    turn: np.ndarray         # (L,) scheduled turnaround before the leg, minutes (nan if prev < 0)
    m: np.ndarray            # (L,) minimum turnaround before the leg, minutes
    is_ord_dep: np.ndarray   # (L,) bool
    carrier: np.ndarray = field(default=None)   # (L,) optional, used by the fairness cap


@dataclass
class Scenarios:
    p: np.ndarray            # (S,) weights, sum to 1
    e: np.ndarray            # (S, L) own departure delay >= 0, minutes
    g: np.ndarray            # (S, L) en-route delta (actual minus scheduled block), minutes
    cap_hr: np.ndarray       # (S,) or (S, 24): ORD departures per hour that can leave (constant, or one value per clock hour)


def solve(inst, scen, k=30, W=5, QW=5, B=None, lam=0.25, mu=1.0, rho=None,
          allow_early=False, fix_baseline=False, fix_shifts=None, time_limit=300):
    """Solve the LP. Returns a dict with status, objective and components.

    k   shift window (minutes), W shift step, QW queue bin width (minutes).
    Keep QW == W: with a wider queue bin, a tiny shift across a bin edge is credited a full
    bin of queue relief (a binning artifact that inflated gains in an earlier run).
    B   total planned-shift budget in minutes (None = unlimited)
    lam cost of one planned minute relative to one unplanned minute (key parameter)
    mu  weight of queue minutes in the objective
    rho fairness cap: each carrier's average |shift| <= rho * B / (#ORD departures)
    fix_baseline: force s = 0 (original schedule) to get the baseline
    fix_shifts: array (one shift in minutes per ORD departure, in order of np.flatnonzero(is_ord_dep));
                evaluates a given plan (shifts are snapped to the nearest option)
    """
    L = len(inst.t)
    S = len(scen.p)
    J = np.flatnonzero(inst.is_ord_dep)
    nJ = len(J)
    jidx = -np.ones(L, dtype=int)
    jidx[J] = np.arange(nJ)

    lo = -k if allow_early else 0
    deltas = np.arange(lo, k + 1, W, dtype=float)
    if 0 not in deltas:
        deltas = np.sort(np.append(deltas, 0.0))
    nb = len(deltas)
    b0 = int(np.flatnonzero(deltas == 0)[0])

    tmax = (np.nanmax(inst.t[J]) if nJ else 0) + k + 1
    T = int(np.ceil(tmax / QW)) + 1                      # number of queue bins
    cap_hr = np.asarray(scen.cap_hr, dtype=float)
    if cap_hr.ndim == 1:
        cap_hr = np.repeat(cap_hr[:, None], 24, axis=1)
    hour_of_bin = np.minimum((np.arange(T) * QW) // 60, 23).astype(int)
    cap_bin = np.maximum(cap_hr[:, hour_of_bin] * QW / 60.0, 1.0)      # (S, T) departures per queue bin

    # variable layout: x (assignment), a (|shift|), d (delay per scenario and leg), q (queue)
    X0 = 0
    A0 = X0 + nJ * nb
    D0 = A0 + nJ
    Q0 = D0 + S * L
    N = Q0 + S * T
    xi = lambda jj, b: X0 + jj * nb + b
    di = lambda s, l: D0 + s * L + l
    qi = lambda s, tt: Q0 + s * T + tt

    tbin = np.zeros((nJ, nb), dtype=int)                 # queue bin of each (j, shift option)
    for jj, l in enumerate(J):
        tbin[jj] = np.clip(np.floor((inst.t[l] + deltas) / QW).astype(int), 0, T - 1)
    h0 = np.clip(np.floor(np.nan_to_num(inst.t) / QW).astype(int), 0, T - 1)   # original bin of each leg

    def shift_terms(leg, sign):
        jj = jidx[leg]
        if jj < 0:
            return [], []
        return [xi(jj, b) for b in range(nb)], [float(sign * dl) for dl in deltas]

    # objective
    c = np.zeros(N)
    c[A0:A0 + nJ] = lam
    for s in range(S):
        c[D0 + s * L: D0 + (s + 1) * L] = scen.p[s]
        c[Q0 + s * T: Q0 + (s + 1) * T] = scen.p[s] * mu * QW

    # bounds
    lb = np.zeros(N)
    ub = np.full(N, np.inf)
    ub[X0:A0] = 1.0
    for s in range(S):
        lb[D0 + s * L: D0 + (s + 1) * L] = np.maximum(scen.e[s], 0.0)
    if fix_baseline:
        lb[X0:A0] = 0.0
        ub[X0:A0] = 0.0
        for jj in range(nJ):
            lb[xi(jj, b0)] = ub[xi(jj, b0)] = 1.0

    if fix_shifts is not None:
        fs = np.asarray(fix_shifts, dtype=float)
        lb[X0:A0] = 0.0
        ub[X0:A0] = 0.0
        for jj in range(nJ):
            bb = int(np.argmin(np.abs(deltas - fs[jj])))
            lb[xi(jj, bb)] = ub[xi(jj, bb)] = 1.0

    # equality: each ORD departure is assigned to exactly one shift option
    er, ec, ev, eb = [], [], [], []
    for jj in range(nJ):
        for b in range(nb):
            er.append(jj); ec.append(xi(jj, b)); ev.append(1.0)
        eb.append(1.0)

    ur, uc, uv, ub_rhs = [], [], [], []
    row = [0]

    def add(cols, vals, rhs):
        r = row[0]
        ur.extend([r] * len(cols)); uc.extend(cols); uv.extend(vals); ub_rhs.append(rhs)
        row[0] += 1

    # |s_j| <= a_j
    for jj, l in enumerate(J):
        cx, vx = shift_terms(l, 1.0)
        add([A0 + jj] + cx, [-1.0] + vx, 0.0)
        if allow_early:
            add([A0 + jj] + cx, [-1.0] + [-v for v in vx], 0.0)
    # total planned-shift budget
    if B is not None and nJ:
        add(list(range(A0, A0 + nJ)), [1.0] * nJ, float(B))
    # fairness cap by carrier
    if rho is not None and B is not None and inst.carrier is not None and nJ:
        for car in np.unique(inst.carrier[J]):
            members = [jj for jj, l in enumerate(J) if inst.carrier[l] == car]
            add([A0 + jj for jj in members], [1.0] * len(members), float(rho * B / nJ * len(members)))
    # scheduled-turn feasibility (never make an existing turn worse than the minimum)
    for l in range(L):
        p = inst.prev[l]
        if p < 0 or not (jidx[l] >= 0 or jidx[p] >= 0):
            continue
        r_ = min(inst.m[l] - inst.turn[l], 0.0)
        c1, v1 = shift_terms(l, -1.0)
        c2, v2 = shift_terms(p, 1.0)
        add(c1 + c2, v1 + v2, -r_)
    # fluid queue at ORD
    for s in range(S):
        for tt in range(T):
            cols = [qi(s, tt)]; vals = [-1.0]
            if tt > 0:
                cols.append(qi(s, tt - 1)); vals.append(1.0)
            for jj, b in np.argwhere(tbin == tt):
                cols.append(xi(jj, b)); vals.append(1.0)
            add(cols, vals, float(cap_bin[s, tt]))
    # propagation: d_l >= d_p + g_p + wait_p - (turn - m) - s_l + s_p
    for s in range(S):
        for l in range(L):
            p = inst.prev[l]
            if p < 0:
                continue
            cols = [di(s, l), di(s, p)]; vals = [-1.0, 1.0]
            if inst.is_ord_dep[p]:
                bp = h0[p]
                cols.append(qi(s, bp)); vals.append(QW / cap_bin[s, bp])   # wait (min) = QW * q / cap_bin
            c1, v1 = shift_terms(l, -1.0)
            c2, v2 = shift_terms(p, 1.0)
            add(cols + c1 + c2, vals + v1 + v2, -scen.g[s, p] + (inst.turn[l] - inst.m[l]))

    A_ub = sparse.coo_matrix((uv, (ur, uc)), shape=(row[0], N)).tocsr()
    A_eq = sparse.coo_matrix((ev, (er, ec)), shape=(nJ, N)).tocsr()
    res = linprog(c, A_ub=A_ub, b_ub=np.array(ub_rhs), A_eq=A_eq, b_eq=np.array(eb),
                  bounds=np.column_stack([lb, ub]), method="highs", options={"time_limit": time_limit})
    out = {"status": res.status, "message": res.message, "success": res.success}
    if not res.success:
        return out
    z = res.x
    x = z[X0:A0].reshape(nJ, nb) if nJ else np.zeros((0, nb))
    s_j = x @ deltas if nJ else np.zeros(0)
    late = 0.0
    qmin = 0.0
    for s in range(S):
        late += scen.p[s] * z[D0 + s * L: D0 + (s + 1) * L].sum()
        qmin += scen.p[s] * QW * z[Q0 + s * T: Q0 + (s + 1) * T].sum()
    out.update(
        obj=res.fun, late_min=late, queue_min=mu * qmin, delay_min=late + mu * qmin,
        shift_total=float(np.abs(s_j).sum()),
        shift_mean=float(np.abs(s_j).mean()) if nJ else 0.0,
        share_shifted=float((np.abs(s_j) > 1e-6).mean()) if nJ else 0.0,
        s=s_j, J=J, n_vars=N, n_rows=row[0],
    )
    return out

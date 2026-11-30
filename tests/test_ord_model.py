"""Sanity tests for src/ord_model.py. Run: python tests/test_ord_model.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ord_model import Instance, Scenarios, solve


def queue_instance(n=30, t0=600):
    L = n
    return Instance(t=np.full(L, float(t0)), prev=-np.ones(L, dtype=int), turn=np.full(L, np.nan),
                    m=np.full(L, 25.0), is_ord_dep=np.ones(L, dtype=bool), carrier=np.array(["UA"] * L))


def scen(L, cap_hr, S=1, e=0.0, g=0.0):
    return Scenarios(p=np.full(S, 1.0 / S), e=np.full((S, L), e), g=np.full((S, L), g), cap_hr=np.full(S, float(cap_hr)))


def weighted(r, lam):
    return r["delay_min"] + lam * r["shift_total"]


def test_no_pressure_no_gain():
    inst = queue_instance(10); sc = scen(10, cap_hr=400)
    base = solve(inst, sc, fix_baseline=True, lam=0.2); opt = solve(inst, sc, B=1000, lam=0.2)
    assert abs(weighted(base, .2) - weighted(opt, .2)) < 1e-6 and opt["shift_total"] < 1e-6


def test_queue_relief_depends_on_lambda():
    inst = queue_instance(30); sc = scen(30, cap_hr=60)       # demand 30 in one 15-min bin, capacity 15
    base = solve(inst, sc, fix_baseline=True, lam=0.2)
    cheap = solve(inst, sc, k=30, B=10_000, lam=0.2)
    one = solve(inst, sc, k=30, B=10_000, lam=1.0)
    tight = solve(inst, sc, k=30, B=0, lam=0.2)
    assert base["queue_min"] > 0
    assert cheap["delay_min"] < base["delay_min"] - 1.0                      # unplanned delay falls
    assert weighted(cheap, .2) < weighted(base, .2) - 1.0                    # and the weighted objective improves
    assert weighted(one, 1.0) >= weighted(base, 1.0) - 1e-6                  # lam = 1: no gain
    assert abs(tight["delay_min"] - base["delay_min"]) < 1e-6                # zero budget: no change
    assert cheap["s"].min() >= -1e-9 and cheap["shift_total"] <= 10_000 + 1e-6


def test_padding_gain_exists_only_if_planned_minutes_are_cheaper():
    # legs: 0 inbound arrival into ORD (late), 1 ORD departure (tight turn), 2 next leg (lots of slack)
    inst = Instance(t=np.array([np.nan, 600.0, np.nan]), prev=np.array([-1, 0, 1]),
                    turn=np.array([np.nan, 30.0, 90.0]), m=np.array([25.0, 25.0, 25.0]),
                    is_ord_dep=np.array([False, True, False]), carrier=np.array(["UA"] * 3))
    sc = Scenarios(p=np.array([1.0]), e=np.array([[40.0, 0.0, 0.0]]), g=np.zeros((1, 3)), cap_hr=np.array([400.0]))
    base = solve(inst, sc, fix_baseline=True, lam=0.2)
    cheap = solve(inst, sc, B=1000, lam=0.2)
    one = solve(inst, sc, B=1000, lam=1.0)
    assert weighted(cheap, .2) < weighted(base, .2) - 1.0
    assert weighted(one, 1.0) >= weighted(base, 1.0) - 1e-6                  # lam = 1: nothing gained


def test_downstream_slack_limits_the_shift():
    # same chain but downstream turn has only 5 min of slack above the minimum: shift cannot exceed it
    inst = Instance(t=np.array([np.nan, 600.0, np.nan]), prev=np.array([-1, 0, 1]),
                    turn=np.array([np.nan, 30.0, 30.0]), m=np.array([25.0, 25.0, 25.0]),
                    is_ord_dep=np.array([False, True, False]), carrier=np.array(["UA"] * 3))
    sc = Scenarios(p=np.array([1.0]), e=np.array([[40.0, 0.0, 0.0]]), g=np.zeros((1, 3)), cap_hr=np.array([400.0]))
    opt = solve(inst, sc, B=1000, lam=0.01, k=30)
    assert opt["s"][0] <= 5.0 + 1e-6, opt["s"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)

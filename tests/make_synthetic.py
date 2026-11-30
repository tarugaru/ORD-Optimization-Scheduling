"""Builds a small synthetic data/processed folder with the README schema, to test the pipeline end to end."""
import os, sys
import numpy as np, pandas as pd

def build(root, n_days=20, n_chains=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    days = pd.date_range("2026-01-01", periods=n_days)
    regimes = rng.choice(["calm", "high wind", "snow / freezing", "thunderstorm"], size=n_days, p=[.5, .2, .2, .1])
    others = ["DEN", "LAX", "ATL", "DFW", "BOS", "MSP", "LGA", "SEA"]
    cid = 0
    for di, day in enumerate(days):
        mult = {"calm": 1.0, "high wind": 1.8, "snow / freezing": 2.5, "thunderstorm": 3.0}[regimes[di]]
        for a in range(n_chains):
            cid += 1
            tail = f"N{a:04d}"
            car = rng.choice(["UA", "AA", "OO"])
            start = int(rng.integers(5 * 60, 12 * 60))
            x = rng.choice(others); y = rng.choice(others); z = rng.choice(others)
            legs = [(x, "ORD"), ("ORD", y), (y, z), (z, "ORD")]
            t = start; prev_arr = None; prev_delay = 0.0
            for li, (o, d) in enumerate(legs):
                turn = 0 if li == 0 else int(rng.integers(30, 90))
                t = t + turn if li else t
                block = int(rng.integers(70, 180))
                e = rng.exponential(8 * mult)
                dep_delay = max(-5.0, e + max(0.0, prev_delay - max(0, turn - 25)) - rng.uniform(0, 5))
                taxi = (25 + (rng.exponential(6 * mult) if o == "ORD" else 8))
                arr_delay = dep_delay + rng.normal(0, 6) + (taxi - 25 if o == "ORD" else 0)
                hh = (t // 60) % 24; mm = t % 60
                rows.append(dict(FlightDate=day, Tail_Number=tail, Carrier=car, FlightNum=int(rng.integers(100, 9000)),
                                 Origin=o, Dest=d, CRSDepTime=hh * 100 + mm, DepTime=hh * 100 + mm, DepDelay=dep_delay,
                                 ArrDelay=arr_delay, TaxiOut=taxi, chain_id=cid, leg_idx=li,
                                 touches_ord=(o == "ORD" or d == "ORD"), sched_turn=float(turn) if li else np.nan,
                                 valid_turn=bool(li > 0), status="operated", season="winter"))
                t += block; prev_delay = max(0.0, arr_delay)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(root, "data", "processed"), exist_ok=True)
    df.to_parquet(os.path.join(root, "data", "processed", "ord_chains.parquet"))
    wx = pd.DataFrame({"FlightDate": days, "wx_regime_day": regimes})
    wxf = df[["FlightDate"]].drop_duplicates().merge(wx, on="FlightDate")
    wxf.to_parquet(os.path.join(root, "data", "processed", "ord_flights_wx.parquet"))

if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ord_synth")

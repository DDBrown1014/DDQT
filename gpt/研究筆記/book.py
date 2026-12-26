"""Static BBO size diagnostic on two teaching examples, no simulated orders."""

import argparse
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd

from sources import STOCKS, checked, data_dir, manifest, stock_name

NAMES = ["day", "sec", "bid", "bid_qty", "ask", "ask_qty"]


def cents(a):
    rounded = np.rint(a * 100)
    if not np.allclose(rounded, a * 100, rtol=0, atol=1e-7):
        raise ValueError("Non-cent quote")
    return rounded.astype(np.int64)


def describe(quotes):
    if list(quotes) != NAMES or not np.isfinite(quotes.to_numpy()).all():
        raise ValueError("Unexpected schema")
    if not (quotes.day.diff().fillna(0) >= 0).all():
        raise ValueError("Days out of order")
    if (quotes[["day", "sec"]] % 1 != 0).any().any():
        raise ValueError("Expected integer seconds and days")
    raw = len(quotes)
    q = quotes.loc[(quotes.sec >= 34200) & (quotes.sec < 57600)]
    session = len(q)
    q = q.drop_duplicates(["day", "sec"], keep="last").sort_values(["day", "sec"])
    unique = len(q)
    q = q.loc[(q.ask > q.bid) & (q.bid > 0) & (q.ask_qty > 0) & (q.bid_qty > 0)]
    day, sec = q.day.to_numpy(), q.sec.to_numpy()
    # Sorted distinct integer seconds. Difference 2 implies both steps were 1 s.
    idx = np.flatnonzero((day[2:] == day[:-2]) & (sec[2:] == sec[:-2] + 2))
    side = np.sign(q.bid_qty.to_numpy() - q.ask_qty.to_numpy())
    valid = idx[side[idx] != 0]
    bid, ask = cents(q.bid.to_numpy()), cents(q.ask.to_numpy())
    mid2, spread = ask + bid, ask - bid
    iso = [(date(1899, 12, 30) + timedelta(days=int(d))).isoformat() for d in np.unique(day)]
    result = {
        "raw": raw, "out_of_session": raw - session, "duplicate_seconds": session - unique,
        "invalid": unique - len(q), "dates": iso, "triplets": len(idx),
        "equal_size": len(idx) - len(valid), "used": len(valid),
    }
    for lag in (0, 1):
        start = valid + lag
        move = side[valid] * (mid2[start + 1] - mid2[start]) / 2
        cost = (spread[start] + spread[start + 1]) / 2
        changed = int(np.count_nonzero(move))
        same_side = int((move > 0).sum())
        result[f"lag_{lag}"] = {
            "unchanged": len(move) - changed, "changed": changed, "same_direction": same_side,
            "conditional_accuracy": same_side / changed if changed else None,
            "mean_signed_cents": float(move.mean()) if len(move) else None,
            "mean_half_spreads_cents": float(cost.mean()) if len(move) else None,
        }
    return result


def analyze(root):
    expected = manifest()
    return {sym: describe(pd.read_csv(checked(root, stock_name(sym), expected),
                                      header=None, names=NAMES)) for sym in STOCKS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    args = parser.parse_args()
    print(json.dumps(analyze(data_dir(args.folder)), indent=2))

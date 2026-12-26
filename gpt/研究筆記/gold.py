"""Descriptive quote and ordering diagnostics. No signals, fills or P&L."""

import argparse
from collections import Counter
from datetime import date, timedelta
import json
import sys

import numpy as np
import pandas as pd

from sources import GOLD, checked, data_dir, gold_name, manifest

WIDTHS_BP = (20, 50, 100)
HORIZONS = (1, 5, 30)
COLS = ["timestamp", "ask", "bid", "ask_volume", "bid_volume"]
DAY = 86_400_000
BAR = 900_000
MINUTE = 60_000


def milliprices(prices):
    scaled = np.asarray(prices) * 1000
    nearest = np.rint(scaled)
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled - nearest) > 1e-6):
        raise ValueError("Expected finite prices in 0.001 USD")
    if np.any(nearest <= 0) or np.any(nearest > 100_000_000):
        raise ValueError("Price out of range")
    return nearest.astype(np.int64)


def price_quantiles(histogram):
    """Nearest ranks (ceil(p*n)), combining all weeks before taking quantiles."""
    levels = sorted(histogram)
    cdf = np.cumsum([histogram[level] for level in levels])
    return {
        f"p{p}": int(levels[np.searchsorted(cdf, (p * cdf[-1] + 99) // 100)]) / 1000
        for p in (50, 90, 99)
    }


def histogram(a):
    counts = np.bincount(a)
    return {int(i): int(counts[i]) for i in np.flatnonzero(counts)}


def last_per_second(ms):
    return np.r_[np.flatnonzero(np.diff(ms // 1000)), len(ms) - 1]


def crossing(sec, mid2, spread, horizon):
    """mid2 is twice the midpoint. Prices and spreads are in 0.001 USD."""
    j = np.searchsorted(sec, sec + horizon)
    i = np.flatnonzero(j < len(sec))
    j = j[i]
    mask = (sec[j] == sec[i] + horizon) & (sec[i] // 86400 == sec[j] // 86400)
    i, j = i[mask], j[mask]
    # Twice the better of exit_bid-entry_ask and entry_bid-exit_ask.
    best2 = np.abs(mid2[j] - mid2[i]) - (spread[i] + spread[j])
    # Additional stress, 1bp of midpoint notionals at each end.
    extra2_bp = mid2[i] + mid2[j]
    return {
        "pairs": len(i),
        "strict": int((best2 > 0).sum()),
        "equal": int((best2 == 0).sum()),
        "strict_plus_1bp_each": int((best2 * 10_000 > extra2_bp).sum()),
    }


def order_counts():
    return {
        k: Counter(up=0, up_mismatch=0, down=0, down_mismatch=0, time_tie=0)
        for k in ("extrema", *(f"{w}bp" for w in WIDTHS_BP))
    }


def record(counts, direction, first_low, first_high):
    if first_low == first_high:
        counts["time_tie"] += 1
        return
    counts[direction] += 1
    if (first_low < first_high) != (direction == "up"):
        counts[direction + "_mismatch"] += 1


def paths(ms, mid2, bars, orders):
    """Record first visits to extrema or to both sides of the opening quote."""
    edges = np.r_[0, np.flatnonzero(np.diff(ms // BAR)) + 1, len(ms)]
    for left, right in zip(edges[:-1], edges[1:]):
        bars["any"] += 1
        if ms[left] % BAR >= MINUTE or ms[right - 1] % BAR < BAR - MINUTE:
            bars["missing_edge"] += 1
            continue
        values = mid2[left:right]
        opening, close = values[0], values[-1]
        if opening == close:
            bars["flat"] += 1
            continue
        direction = "up" if close > opening else "down"
        low, high = int(values.argmin()), int(values.argmax())
        record(orders["extrema"], direction, ms[left + low], ms[left + high])
        min_move = min(opening - values[low], values[high] - opening)
        for width in WIDTHS_BP:
            if min_move * 10_000 < opening * width:
                break
            move = (values - opening) * 10_000
            first_low = int(np.argmax(move <= -opening * width))
            first_high = int(np.argmax(move >= opening * width))
            record(orders[f"{width}bp"], direction, ms[left + first_low], ms[left + first_high])


def analyze(root, year, expected):
    revision, total = GOLD[year]
    day0 = date(year, 1, 1)
    epoch_day = (day0 - date(1970, 1, 1)).days
    days = (date(year + 1, 1, 1) - day0).days
    coverage = np.zeros(days, dtype=np.int64)
    counts = Counter(rows=0, seconds=0, same_ms=0, zero_spread=0, nonpositive_size=0)
    all_hist, sec_hist = Counter(), Counter()
    windows = {h: Counter() for h in HORIZONS}
    bars = Counter(any=0, missing_edge=0, flat=0)
    orders = order_counts()
    empty = []
    for week in range(1, 54):
        source = checked(root, gold_name(year, week), expected)
        df = pd.read_csv(source)
        if list(df) != COLS or df.isna().any().any():
            raise ValueError(f"Bad schema or missing fields in {source.name}")
        if df.empty:
            empty.append(week)
            continue
        ts = pd.to_datetime(df.timestamp, format="%Y-%m-%d %H:%M:%S.%f")
        ms = ts.to_numpy(dtype="datetime64[ms]").astype(np.int64)
        days_in_file = ms // DAY - epoch_day
        if (np.any(np.diff(ms) < 0) or days_in_file[0] < 0 or days_in_file[-1] >= days
                or np.any(days_in_file // 7 != week - 1)):
            raise ValueError(f"Time ordering or week boundary in {source.name}")
        coverage += np.bincount(days_in_file, minlength=days)
        ask = milliprices(df.ask)
        bid = milliprices(df.bid)
        mid2, spread = ask + bid, ask - bid
        if np.any(spread < 0):
            raise ValueError(f"Crossed market in {source.name}")
        sizes = df[["ask_volume", "bid_volume"]].to_numpy()
        if not np.isfinite(sizes).all():
            raise ValueError(f"Non-finite volume in {source.name}")
        ix = last_per_second(ms)
        counts.update(
            rows=len(ms), seconds=len(ix), same_ms=int(np.count_nonzero(np.diff(ms) == 0)),
            zero_spread=int((spread == 0).sum()),
            nonpositive_size=int((sizes <= 0).any(axis=1).sum()),
        )
        all_hist.update(histogram(spread))
        sec_hist.update(histogram(spread[ix]))
        for horizon in windows:
            windows[horizon].update(crossing(ms[ix] // 1000, mid2[ix], spread[ix], horizon))
        paths(ms, mid2, bars, orders)
        if week % 10 == 0:
            print(year, week, counts["rows"], file=sys.stderr, flush=True)
    if counts["rows"] != total or sum(all_hist.values()) != total or sum(coverage) != total:
        raise ValueError(f"Coverage mismatch for {year}")
    if sum(sec_hist.values()) != counts["seconds"]:
        raise ValueError("Seconds histogram mismatch")
    missing = [day0 + timedelta(days=i) for i, n in enumerate(coverage) if n == 0]
    return {
        "year": year, "revision": revision, "files": 53, "empty_weeks": empty,
        "quality": {**counts, "reversed": 0, "invalid_prices": 0, "crossed": 0},
        "dates_with_quotes": days - len(missing),
        "missing_weekdays": [d.isoformat() for d in missing if d.weekday() < 5],
        "missing_weekend_days": sum(d.weekday() >= 5 for d in missing),
        "min_rows_on_active_day": int(coverage[coverage > 0].min()),
        "max_rows_on_active_day": int(coverage.max()),
        "all_usd": price_quantiles(all_hist), "second_usd": price_quantiles(sec_hist),
        "seconds_apart": windows, "bars": bars, "ordering": orders,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("year", type=int, choices=GOLD)
    args = parser.parse_args()
    print(json.dumps(analyze(data_dir(args.folder), args.year, manifest()), indent=2))

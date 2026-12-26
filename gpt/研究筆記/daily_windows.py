"""Count nonoverlapping quote windows, with perfect hindsight. No trading signals."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys

from numba import njit
import numpy as np
import pandas as pd

from gold import COLS, DAY, HORIZONS, last_per_second, milliprices
from sources import GOLD, checked, data_dir, gold_name, manifest

MODES = ("seconds", "ticks")
MEASURES = ("positive", "can_share", "disjoint")
SCENARIOS = ("quotes", "plus_1bp_each")
LATE_MS = 250
HERE = Path(__file__).resolve().parent


@njit
def count_windows(times, ask, bid, horizon, tolerance):
    """One UTC date. Input times increase strictly, in seconds or ms.

    Starts are ordered. The earliest quote at or after a fixed delay never
    moves backwards, so the resulting intervals are already in finish order.
    Return counts for all pairs, then for the two scenarios in SCENARIOS.
    """
    counts = np.zeros(7, dtype=np.int64)
    last_shared = np.full(2, -1, dtype=np.int64)
    last_strict = np.full(2, -1, dtype=np.int64)
    j = 0
    for i in range(len(times)):
        target = times[i] + horizon
        while j < len(times) and times[j] < target:
            j += 1
        if j == len(times):
            break
        if times[j] > target + tolerance:
            continue
        counts[0] += 1
        best = max(bid[j] - ask[i], bid[i] - ask[j])
        if best <= 0:
            continue
        for case in range(2):
            # Prices are integers in 0.001 USD. Compare twice the spread-
            # adjusted change with 1bp of twice the midpoint at each end.
            if case and best * 20_000 <= ask[i] + bid[i] + ask[j] + bid[j]:
                continue
            offset = 1 + 3 * case
            counts[offset] += 1
            if i >= last_shared[case]:
                counts[offset + 1] += 1
                last_shared[case] = j
            if i > last_strict[case]:
                counts[offset + 2] += 1
                last_strict[case] = j
    return counts


def daily_stats(items):
    ordered = sorted(map(int, items))
    n = len(ordered)
    if n == 0:
        raise ValueError("Empty day set")
    return {
        "total": sum(ordered),
        "mean": round(sum(ordered) / n, 3),
        **{f"p{p}": ordered[(p * n - 1) // 100] for p in (10, 50, 90)},
        "zero": ordered.count(0),
        **{f"ge{t}": sum(x >= t for x in ordered) for t in (100, 200, 300)},
    }


def read_days(root, year, expected):
    epoch = date(1970, 1, 1)
    day0 = date(year, 1, 1)
    previous = day0 - timedelta(days=1)
    for week in range(1, 54):
        path = checked(root, gold_name(year, week), expected)
        df = pd.read_csv(path)
        if df.empty:
            continue
        if list(df) != COLS or df.isna().any().any():
            raise ValueError(f"Bad input {path.name}")
        ms = pd.to_datetime(df.timestamp, format="%Y-%m-%d %H:%M:%S.%f")
        ms = ms.to_numpy(dtype="datetime64[ms]").astype(np.int64)
        ask, bid = milliprices(df.ask), milliprices(df.bid)
        if np.any(np.diff(ms) <= 0) or np.any(ask <= bid):
            raise ValueError(f"Duplicate, unsorted or locked/crossed quote in {path.name}")
        edges = np.r_[0, np.flatnonzero(np.diff(ms // DAY)) + 1, len(ms)]
        for left, right in zip(edges, edges[1:]):
            stamp = epoch + timedelta(days=int(ms[left] // DAY))
            if stamp <= previous or stamp.year != year or (stamp - day0).days // 7 != week - 1:
                raise ValueError(f"Split or out-of-order day {stamp}")
            previous = stamp
            yield stamp, ms[left:right], ask[left:right], bid[left:right]


def summarize(day_records):
    summary = {"days": len(day_records)}
    for mode in MODES:
        by_length = {}
        for h in HORIZONS:
            rows = [daily[mode, h] for daily in day_records]
            starts = sum(n for n, _ in rows)
            counts = np.stack([counts for _, counts in rows])
            pairs = int(counts[:, 0].sum())
            window = {"starts": int(starts), "pairs": pairs, "excluded": int(starts) - pairs}
            for i, scenario in enumerate(SCENARIOS):
                window[scenario] = {
                    metric: daily_stats(counts[:, 1 + 3 * i + j])
                    for j, metric in enumerate(MEASURES)
                }
            by_length[str(h)] = window
        summary[mode] = by_length
    return summary


def audit(year, all_days):
    earlier = json.loads((HERE / f"gold{year}.json").read_text(encoding="utf-8"))
    if (earlier["dates_with_quotes"] != all_days["days"]
            or earlier["revision"] != GOLD[year][0]):
        raise ValueError("Different sample from the previous diagnostic")
    for h, prev in earlier["seconds_apart"].items():
        row = all_days["seconds"][h]
        if (row["starts"] != earlier["quality"]["seconds"]
                or all_days["ticks"][h]["starts"] != GOLD[year][1]
                or row["pairs"] != prev["pairs"]
                or row["quotes"]["positive"]["total"] != prev["strict"]
                or row["plus_1bp_each"]["positive"]["total"] != prev["strict_plus_1bp_each"]):
            raise ValueError(f"Different count for {year}, {h}s")


def analyze(root, year):
    records = {}
    for stamp, ms, ask, bid in read_days(root, year, manifest()):
        last = last_per_second(ms)
        seconds = ms[last] // 1000
        sec_ask, sec_bid = ask[last], bid[last]
        rows = records[stamp] = {}
        for h in HORIZONS:
            rows["seconds", h] = len(last), count_windows(seconds, sec_ask, sec_bid, h, 0)
            rows["ticks", h] = len(ms), count_windows(ms, ask, bid, h * 1000, LATE_MS)
        if len(records) % 100 == 0:
            print(year, len(records), "dates", file=sys.stderr, flush=True)
    all_days = summarize(list(records.values()))
    audit(year, all_days)
    return {
        "year": year, "tick_delay_tolerance_ms": LATE_MS, "all": all_days,
        "weekdays": summarize([y for x, y in records.items() if x.weekday() < 5]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("year", type=int, choices=GOLD)
    args = parser.parse_args()
    print(json.dumps(analyze(data_dir(args.folder), args.year), indent=2))

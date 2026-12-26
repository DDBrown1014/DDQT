"""Audit published three-window summary statistics. No underlying return series."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean, median
import urllib.request

REV = "6226ac61e2da9933f9a55c3218ad807886dca45a"
URL = f"https://raw.githubusercontent.com/tugsuz/alpha-decay/{REV}/output/result1_windows.csv"
SHA = "8d3e2d3fc2a27d6e6a34a45224964e2de9ab47087ade38cdf9e5fee0fcab83e9"


def describe(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Check the version of result1_windows.csv")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    if len(rows) != len({row["signal"] for row in rows}) or len(rows) != 189:
        raise ValueError("Unexpected signals")
    names = ["in_sample", "post_sample", "post_pub"]
    a, b, c = [[float(r[k]) for r in rows] for k in names]
    if not all(math.isfinite(x) for x in a + b + c):
        raise ValueError("Missing summary")
    return {
        "n": len(rows),
        "means_pct_per_month": dict(zip(names, map(mean, (a, b, c)))),
        "medians_pct_per_month": dict(zip(names, map(median, (a, b, c)))),
        "change_of_mean_fraction": mean(c) / mean(a) - 1,
        "lower_than_initial": sum(z < x for x, z in zip(a, c)),
        "positive_from_publication_year": sum(z > 0 for z in c),
        "positive_but_smaller": sum(0 < z < x for x, z in zip(a, c)),
        "positive_before_nonpositive_after": sum(z <= 0 < x for x, z in zip(a, c)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Optional local published summary table")
    args = parser.parse_args()
    if args.csv:
        raw = args.csv.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=30) as source:
            raw = source.read(100_000)
    print(json.dumps(describe(raw), indent=2))

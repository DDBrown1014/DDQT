"""Arithmetic checks for G4 notes. No trades or time series are simulated.

With --examples, verify the printed rows in two static notebooks. Only the
outputs are parsed. No third-party code is imported or evaluated.
"""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from decimal import Decimal as D
from itertools import permutations, product
from pathlib import Path
from xml.etree import ElementTree

FILES = {
    "High-Frequency Grid Trading.ipynb":
        "014f583ffdfc3d0487c5bf01e1e5bca2de2e4ef4aae68c5e9e8bfa7fe3741872",
    "GLFT Market Making Model and Grid Trading.ipynb":
        "2e59f9d36ec6b1757a46b8b06057a915e309589ac2dfe1249673a2b96c1e15a4",
}


def pairs(scores):
    """A..F already in strictly descending basis order. One unit per leg."""
    selected = [0] * len(scores)
    for left in range(3):
        right = 5 - left
        if scores[left] > 0 > scores[right]:
            selected[left], selected[right] = 1, -1
    k = selected.count(1)

    def top_bottom(order):
        positions = [0] * len(scores)
        for i in range(k):
            positions[order[i]] = 1
            positions[order[-i - 1]] = -1
        return positions

    basis = top_bottom(range(6))
    trend = top_bottom(sorted(range(6), key=scores.__getitem__, reverse=True))
    half = [(a + b) / 2 for a, b in zip(basis, trend)]
    return selected, basis, trend, half


def directions():
    # ±1 at a single timestamp. A zero can break the equality.
    for a, b in product([-1, 0, 1], repeat=2):
        same = (a if a == b else 0) == (a + b) / 2
        if same != ((a == 0) == (b == 0)):
            raise AssertionError((a, b))

    # All strict rankings of six fixed, distinct, nonzero momentum scores.
    counts = Counter()
    for scores in permutations((-3, -2, -1, 1, 2, 3)):
        selected, basis, trend, half = pairs(scores)
        k = selected.count(1)
        for w in (selected, basis, trend):
            if sum(w) or sum(map(abs, w)) != 2 * k:
                raise AssertionError((scores, w))
        if not k:
            counts["flat"] += 1
        elif selected == half:
            counts["same"] += 1
        else:
            counts["different"] += 1
    return dict(counts)


def fee_change(return_fraction, daily_turnover, seconds):
    """Assume unchanged fills. Original fee is a 0.5 bp maker rebate."""
    volume = D(daily_turnover) * D(seconds) / D(86400)
    gross = D(return_fraction) - volume * D("0.00005")
    return {
        "original_pct": D(return_fraction) * 100,
        "zero_fee_pct": gross * 100,
        "two_bp_pct": (gross - volume * D("0.0002")) * 100,
        "break_even_fee_bp": gross / volume * 10000,
    }


def notebook_rows(directory):
    for name, digest in FILES.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Use the pinned example instead of {name}")
        for idx, cell in enumerate(json.loads(raw)["cells"]):
            for out in cell.get("outputs", []):
                html = "".join(out.get("data", {}).get("text/html", []))
                if "DailyTurnover" not in html:
                    continue
                table = ElementTree.fromstring(html[html.index("<table"):html.index("</table>") + 8])
                names = [node.text for node in table.findall("thead/tr[1]/th")]
                for tr in table.findall("tbody/tr"):
                    row = dict(zip(names, (node.text for node in tr.findall("td")), strict=True))
                    if (row["start"], row["end"]) != ("2022-10-03 00:00:00", "2022-10-07 23:59:50"):
                        continue
                    delta = datetime.fromisoformat(row["end"]) - datetime.fromisoformat(row["start"])
                    scenario = fee_change(row["Return"], row["DailyTurnover"], int(delta.total_seconds()))
                    yield name, idx, {k: str(v.quantize(D("0.0001"))) for k, v in scenario.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, help="Local HftBacktest examples directory")
    args = parser.parse_args()
    results = {
        "pair_orderings": directions(),
        "example": pairs([1, 6, 3, -2, 2, -1]),
    }
    if args.examples:
        results["fee_sensitivity"] = list(notebook_rows(args.examples))
        if len(results["fee_sensitivity"]) != 5:
            raise ValueError("Expected five stored rows")
    print(json.dumps(results, indent=2))

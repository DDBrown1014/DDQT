import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import book
import gold
import sources


class QuoteChecks(unittest.TestCase):
    def test_last_quote_is_the_actual_last_update(self):
        ix = gold.last_per_second(np.array([1000, 1000, 1020, 4080, 5010]))
        self.assertEqual(ix.tolist(), [2, 3, 4])

    def test_time_is_not_row_count(self):
        sec = np.array([0, 1, 6, 86399, 86400])
        for h in [1, 5]:
            result = gold.crossing(sec, np.arange(5), np.zeros(5), h)
            self.assertEqual(result["pairs"], 1)

    def test_both_directions_and_exact_touches(self):
        # One long opportunity, one short, one touch and one narrow opportunity.
        sec = np.arange(5)
        ask = np.array([10100, 10300, 10000, 10100, 10201])
        bid = ask - 100
        result = gold.crossing(sec, ask + bid, ask - bid, 1)
        self.assertEqual(result, {"pairs": 4, "strict": 3, "equal": 1, "strict_plus_1bp_each": 2})

    def test_compare_to_direct_bid_ask_arithmetic(self):
        rng = np.random.default_rng(1014)
        sec = np.unique(rng.integers(85400, 87400, size=2500))
        bid = rng.integers(1_998_000, 2_002_000, size=len(sec))
        ask = bid + rng.integers(50, 900, size=len(sec))
        quotes = dict(zip(sec, zip(ask, bid)))
        for h in gold.HORIZONS:
            direct = []
            for t, (a, b) in quotes.items():
                if t + h in quotes and t // 86400 == (t + h) // 86400:
                    c, d = quotes[t + h]
                    best = max(d - a, b - c)
                    direct.append([1, best > 0, best == 0, best * 20000 > a + b + c + d])
            result = gold.crossing(sec, ask + bid, ask - bid, h)
            self.assertEqual(list(result.values()), np.sum(direct, axis=0).tolist())

    def test_first_visit_can_differ_from_first_extreme(self):
        # Close up, first +20bp before -20bp, then deeper low before final high.
        orders, bars = gold.order_counts(), gold.Counter()
        gold.paths(np.array([0, 1, 2, 3, 4, 899999]),
                   np.array([10000, 10020, 9980, 9900, 10100, 10001]), bars, orders)
        self.assertEqual(orders["extrema"]["up_mismatch"], 0)
        self.assertEqual(orders["20bp"]["up_mismatch"], 1)
        self.assertEqual(orders["50bp"]["up_mismatch"], 0)
        self.assertEqual(orders["100bp"]["up"], 1)

    def test_flat_incomplete_and_tie(self):
        orders, bars = gold.order_counts(), gold.Counter()
        gold.paths(np.array([0, 899999, 999998, 1800001, 1800001, 2690000]),
                   np.array([1000, 1000, 1001, 1000, 990, 995]), bars, orders)
        self.assertEqual(bars, {"any": 3, "flat": 1, "missing_edge": 1})
        self.assertEqual(orders["extrema"]["time_tie"], 1)

    def test_quantile_rank_and_scale(self):
        q = gold.price_quantiles({500: 1, 1: 50, 4: 49})
        self.assertEqual(q, {"p50": 0.001, "p90": 0.004, "p99": 0.004})
        self.assertEqual(gold.milliprices([2065.46, 2.001]).tolist(), [2065460, 2001])
        for value in [0, -1, 1.0004, np.nan]:
            with self.assertRaises(ValueError):
                gold.milliprices([value])

    def test_lag_does_not_recompute_the_signal(self):
        rows = [
            [40603, 34200, 1, 2, 1.02, 3],
            [40603, 34200, 1, 4, 1.02, 3],
            [40603, 34201, 1.03, 1, 1.05, 2],
            [40603, 34202, 1.02, 1, 1.04, 3],
            [40603, 34204, 1.00, 1, 1.04, 1],
            [40604, 34205, 1.00, 1, 1.04, 1],
            [40604, 34206, 1.00, 1, 1.04, 1],
            [40604, 34207, 1.00, 1, 1.04, 1],
        ]
        b = book.describe(pd.DataFrame(rows, columns=book.NAMES))
        self.assertEqual((b["duplicate_seconds"], b["used"], b["equal_size"]), (1, 1, 1))
        self.assertEqual(b["lag_0"]["mean_signed_cents"], 3)
        self.assertEqual(b["lag_1"]["mean_signed_cents"], -1)
        self.assertEqual(b["lag_1"]["mean_half_spreads_cents"], 2)

    def test_fixed_inputs_only(self):
        self.assertEqual(len(sources.manifest()), 108)
        for y in [2010, 2020, 2025, 2026]:
            with self.assertRaises(ValueError):
                sources.gold_name(y, 1)
        with self.assertRaises(ValueError):
            sources.data_dir(Path(__file__).parent)


if __name__ == "__main__":
    unittest.main()

"""Compare the window counts with exhaustive search on small synthetic quotes."""

from itertools import combinations
import unittest

import numpy as np

from daily_windows import count_windows, daily_stats
from idea_checks import directions, fee_change, pairs


def brute_force(times, ask, bid, h, allowance):
    viable = [[], []]
    pairs_found = 0
    for i, t in enumerate(times):
        candidates = [j for j, x in enumerate(times) if t + h <= x <= t + h + allowance]
        if not candidates:
            continue
        j = candidates[0]
        pairs_found += 1
        for k in range(2):
            cost = k * (ask[i] + bid[i] + ask[j] + bid[j])
            if any(20_000 * change > cost for change in (bid[j] - ask[i], bid[i] - ask[j])):
                viable[k].append((i, j))

    def maximum(windows, separation):
        for size in range(len(windows), -1, -1):
            for group in combinations(windows, size):
                if all(x[1] + separation <= y[0] for x, y in zip(group, group[1:])):
                    return size

    out = [pairs_found]
    for windows in viable:
        out.extend([len(windows), maximum(windows, 0), maximum(windows, 1)])
    return out


class SelectionTests(unittest.TestCase):
    def test_shared_or_separate(self):
        ms = np.arange(4, dtype=np.int64)
        bid = np.array([100, 150, 120, 160])
        self.assertEqual(count_windows(ms, bid + 1, bid, 1, 0).tolist(), [3, 3, 3, 2, 3, 3, 2])

    def test_no_next_or_too_late(self):
        ms = np.array([0, 1250, 2501])
        bid = np.array([10_000, 10_100, 10_200])
        self.assertEqual(count_windows(ms, bid + 1, bid, 1000, 250).tolist(), [1] * 7)

    def test_equal_is_not_positive(self):
        ms = np.array([0, 1])
        bid = np.array([100, 101])
        self.assertEqual(count_windows(ms, bid + 1, bid, 1, 0).tolist(), [1] + [0] * 6)
        # Strictly positive after quotes, exactly zero after extra 1bp each.
        bid = np.array([99998, 100001])
        self.assertEqual(count_windows(ms, bid + 1, bid, 1, 0).tolist(), [1, 1, 1, 1, 0, 0, 0])

    def test_exhaustive(self):
        rng = np.random.default_rng(507)
        for n in range(1, 12):
            for _ in range(32):
                t = rng.integers(1, 5, n).cumsum()
                bid = rng.integers(99_950, 100_050, n)
                ask = bid + rng.integers(1, 15, n)
                for h, tolerance in ((2, 0), (3, 1), (7, 5)):
                    expect = brute_force(t.tolist(), ask.tolist(), bid.tolist(), h, tolerance)
                    self.assertEqual(count_windows(t, ask, bid, h, tolerance).tolist(), expect)

    def test_distribution(self):
        stats = daily_stats([0, 1, 2, 100, 200, 300, 400, 0, 0, 250])
        self.assertEqual([stats[k] for k in ("p10", "p50", "p90", "ge100", "ge200", "ge300", "zero")],
                         [0, 2, 300, 5, 4, 2, 3])


class ArithmeticTests(unittest.TestCase):
    def test_fee_change(self):
        result = fee_change("0.055856", "262.524795", 431990)
        self.assertAlmostEqual(float(result["zero_fee_pct"]), -0.9774, places=4)
        self.assertAlmostEqual(float(result["two_bp_pct"]), -27.2292, places=4)

    def test_mixed_signals(self):
        self.assertEqual(directions(), {"flat": 252, "same": 52, "different": 416})
        selected, _, _, blend = pairs([1, 6, 3, -2, 2, -1])
        self.assertEqual(selected, [1, 0, 1, -1, 0, -1])
        self.assertEqual(blend, [0.5, 1, 0.5, -0.5, -0.5, -1])


if __name__ == "__main__":
    unittest.main()

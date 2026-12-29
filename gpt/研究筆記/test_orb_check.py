"""公開淨值的配對統計。所有測試只用合成數字。"""
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import orb_check as orb


HEADER = "date,replication,slippage,nq_filter,placebo_qqq925,buy_hold\n"
FIRST = "2016-01-04,1,2,3,4,5\n"
SECOND = "2016-01-05,2,3,4,5,6\n"


class SourceChecks(unittest.TestCase):
    def test_labels_dates_and_positive_values(self):
        dates, v = orb.parse((HEADER + FIRST + SECOND).encode())
        self.assertEqual(dates, [date(2016, 1, 4), date(2016, 1, 5)])
        np.testing.assert_array_equal(v, [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
        for bad in (HEADER.replace("slippage", "slip") + FIRST + SECOND,
                    HEADER + FIRST, HEADER + SECOND + FIRST, HEADER + FIRST * 2,
                    HEADER + FIRST.replace("2016-01-04", "2015-12-31") + SECOND,
                    HEADER + FIRST + SECOND.replace("2016-01-05", "2023-02-18"),
                    HEADER + FIRST + SECOND.replace("2016-01-05", "20160105"),
                    HEADER + FIRST + SECOND.replace(",5,", ",")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                orb.parse(bad.encode())
        for bad in ("", "inf", "NaN", "-3", "0"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                orb.parse((HEADER + FIRST + SECOND.replace(",5,", f",{bad},")).encode())

    def test_valid_format_does_not_bypass_digest(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "other.csv"
            p.write_text(HEADER + FIRST + SECOND, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "版本"):
                orb.read_frozen(p)


class PairedChecks(unittest.TestCase):
    def test_wrapping_and_truncated_tail(self):
        r = np.random.default_rng(53).normal(size=(13, 5))
        for block in (1, 4, 7, 13):
            size = (len(r) + block - 1) // block
            starts = np.random.default_rng(8).integers(0, len(r), size=(9, size))
            starts[:, -1] = len(r) - 1
            means, sd = orb.block_moments(r, starts, block)
            for i, row in enumerate(starts):
                indices = [(start + k) % len(r) for start in row for k in range(block)]
                sample = r[indices[:len(r)]]
                np.testing.assert_allclose(means[i], sample.mean(axis=0), atol=1e-14)
                np.testing.assert_allclose(sd[i], sample.std(axis=0, ddof=1), atol=1e-14)

    def test_invalid_blocks(self):
        r = np.arange(10).reshape(5, 2)
        for starts, block in [([[0]], 0), ([[0]], 3), ([[0]], 6), ([[0, -1]], 3),
                              ([[5]], 5), ([[1.5]], 5), ([1], 5)]:
            with self.subTest(starts=starts, block=block), self.assertRaises(ValueError):
                orb.block_moments(r, np.array(starts), block)

    def test_hac_matches_bartlett_matrix(self):
        x = np.array([1.5, 0, -4, -1, 0.5, 1, 2, 3, -5, 4, 2])
        dist = np.abs(np.subtract.outer(np.arange(x.size), np.arange(x.size)))
        u = x - x.mean()
        for lag in (0, 2, 5):
            kernel = np.maximum(0, 1 - dist / (lag + 1))
            se = np.sqrt(u @ kernel @ u) / x.size
            self.assertAlmostEqual(orb.hac_t(x, lag), x.mean() / se)
        for bad in (np.ones(12), x[:5]):
            with self.assertRaises(ValueError):
                orb.hac_t(bad)

    def test_full_bootstrap_against_direct_indexing(self):
        # 23 天重建時第二塊只取 3 天。五欄必須取相同索引。
        r = np.random.default_rng(45).normal(size=(23, 5))
        out = orb.paired_intervals(r)
        starts = np.random.default_rng(20261226).integers(0, 23, (9999, 2))
        idx = ((starts[:, :, None] + np.arange(20)) % 23).reshape(9999, 40)[:, :23]
        sampled = r[idx]
        mean = sampled.mean(axis=1)
        sr = 252 ** 0.5 * mean / sampled.std(axis=1, ddof=1)
        self.assertEqual(len(out), 4)
        for i, j in [(2, 3), (2, 4), (2, 1), (1, 0)]:
            item = out[f"{orb.COLUMNS[i]} minus {orb.COLUMNS[j]}"]
            self.assertAlmostEqual(item["annual_mean_difference"], (r[:, i] - r[:, j]).mean() * 252)
            actual = orb.sharpe(r)
            self.assertAlmostEqual(item["sharpe_difference"], actual[i] - actual[j])
            for label, sample in [("sharpe", sr), ("mean", mean * 252)]:
                q = np.percentile(sample[:, i] - sample[:, j], [0.625, 2.5, 97.5, 99.375])
                np.testing.assert_allclose(item[label + "_percentiles"], q, atol=1e-11)

    def test_first_loss_and_year_boundary(self):
        dates = [date(2019, 12, 21) + timedelta(days=i) for i in range(24)]
        v = np.random.default_rng(97).uniform(21500, 22000, size=(24, 5))
        v[0] = 20_000
        series = orb.report(dates, v)["series"]
        for i, column in enumerate(orb.COLUMNS):
            item = series[column]
            self.assertEqual(item["first_change"], -5000)
            self.assertAlmostEqual(item["initial_included_drawdown"], -0.2)
            self.assertGreater(item["max_drawdown"], -0.03)
            self.assertAlmostEqual(item["yearly_pnl"][2019], v[10, i] - 25_000)
            self.assertAlmostEqual(item["yearly_pnl"][2020], v[-1, i] - v[10, i])
            self.assertAlmostEqual(sum(item["yearly_pnl"].values()), item["net_change"])
            x = np.r_[25_000, v[:, i]]
            r = np.diff(x) / x[:-1]
            self.assertAlmostEqual(item["initial_included_sharpe"], orb.sharpe(r))
            self.assertAlmostEqual(item["sharpe"], orb.sharpe(r[1:]))


if __name__ == "__main__":
    unittest.main()

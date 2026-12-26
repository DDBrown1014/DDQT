"""獨立檢查迴歸、選擇偏差和午夜時間戳，只使用人工資料。"""
import unittest

import numpy as np
import pandas as pd

import factors
import funding_check


class RegressionTests(unittest.TestCase):
    def test_bartlett_matrix(self):
        dates = pd.date_range("2023-01-01", periods=90)
        rng = np.random.default_rng(88)
        market = pd.Series(rng.normal(size=len(dates)) / 100, index=dates)
        y = 0.001 + market * 0.57 + rng.normal(size=len(dates)) / 200
        result = factors.fit(y, market, 365)
        design = np.column_stack([np.ones(len(y)), market])
        pinv = np.linalg.pinv(design)
        alpha, beta = pinv @ y.values
        residual = y.values - (alpha + beta * market.values)
        distance = np.abs(np.subtract.outer(np.arange(len(y)), np.arange(len(y))))
        covariance = np.outer(residual, residual) * np.maximum(1 - distance / 6, 0)
        std_error = np.sqrt((pinv @ covariance @ pinv.T)[0, 0])
        self.assertAlmostEqual(result["alpha"], alpha * 365)
        self.assertAlmostEqual(result["beta"], beta)
        self.assertAlmostEqual(result["t_HAC"], alpha / std_error)

    def test_selection_penalty(self):
        r = pd.Series([0.01, -0.01] * 150, index=pd.date_range("2023-01-01", periods=300))
        neutral = factors.deflated_sharpe(r, 365, np.zeros(20))
        self.assertAlmostEqual(neutral["DSR"], 0.5)
        with_dispersion = factors.deflated_sharpe(r, 365, [-1, 1] * 10)
        self.assertLess(with_dispersion["DSR"], 0.5)
        self.assertGreater(with_dispersion["SR_threshold"], 0)
        with self.assertRaisesRegex(ValueError, "不足"):
            factors.deflated_sharpe(r, 365, [1, np.nan])

    def test_midnight_timestamp(self):
        expected = pd.date_range("2020-01-01", "2024-12-31 16:00", freq="8h", tz="UTC")
        stamps = expected.to_series()
        stamps.iloc[3] += pd.Timedelta(milliseconds=1)
        rates = pd.Series(0.0001, index=stamps)
        result = funding_check.diagnose(rates)
        self.assertEqual(result["different_date"], 1)
        self.assertEqual(result["different_daily_total"], 2)
        self.assertEqual(result["days_by_settlement_count"], {2: 1, 3: 1824, 4: 1})
        self.assertAlmostEqual(result["max_abs_bp"], 1)


if __name__ == "__main__":
    unittest.main()

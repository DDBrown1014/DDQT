"""獨立檢查迴歸、選擇偏差和午夜時間戳，只使用人工資料。"""
from statistics import NormalDist
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import factors
import funding_check


class RegressionTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2023-01-01", periods=90)
        rng = np.random.default_rng(88)
        self.market = pd.Series(rng.normal(size=len(dates)) / 100, index=dates)
        self.strategy = 0.001 + self.market * 0.57 + rng.normal(size=len(dates)) / 200

    def test_bartlett_matrix(self):
        market, y = self.market, self.strategy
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
        self.assertEqual((result["strategy_only"], result["market_only"]), (0, 0))

    def test_unmatched_entry_dates_and_common_dsr_sample(self):
        dates = self.market.index
        strategy = self.strategy.drop(dates[3]).sort_index(ascending=False)
        market = self.market.drop(dates[5])
        market.loc["2022-12-31"] = 0.5
        sample, strategy_only, market_only = factors.align_returns(strategy, market)
        self.assertEqual(list(strategy_only), [dates[5]])
        self.assertEqual(list(market_only), [dates[3]])
        self.assertTrue(sample.index.equals(dates.delete([3, 5])))
        expected = factors.fit(sample.strategy, sample.market, 252)
        actual = factors.fit(strategy, market, 252)
        self.assertEqual((actual["strategy_only"], actual["market_only"]), (1, 1))
        for key in ["n", "alpha", "beta", "t_HAC", "r2"]:
            self.assertAlmostEqual(actual[key], expected[key])

        trials = pd.DataFrame({"name": ["甲", "乙", "對照"], "check_sr": [-1, 1, 99]})
        groups = {"台股": {"甲": strategy}}
        with (
            patch.object(factors, "daily_trials", return_value=trials),
            patch.object(factors, "member_lists", return_value={"台股": {"甲": []}}),
        ):
            row = factors.evaluate(groups, {"台股": market}).iloc[0]
        self.assertEqual((row.n, row.strategy_only, row.market_only), (88, 1, 1))
        dsr = factors.deflated_sharpe(sample.strategy, 252, [-1, 1])
        self.assertAlmostEqual(row.DSR, dsr["DSR"])
        self.assertAlmostEqual(row.SR_threshold, dsr["SR_threshold"])

    def test_same_entry_date_does_not_establish_same_exit_date(self):
        dates = pd.bdate_range("2024-12-27", periods=3)
        prices = pd.Series([100.0, 110.0, 121.0], index=dates)
        full = factors.price_returns(prices)
        gap = factors.price_returns(prices.drop(dates[1]))
        sample, strategy_only, market_only = factors.align_returns(full, gap)
        self.assertEqual(list(strategy_only), [dates[1]])
        self.assertTrue(market_only.empty)
        self.assertEqual(list(sample.index), [dates[0]])
        self.assertAlmostEqual(sample.strategy.iloc[0], 0.10)
        self.assertAlmostEqual(sample.market.iloc[0], 0.21)

    def test_invalid_series_before_intersection(self):
        market = self.market.iloc[1:]
        for bad in (np.nan, np.inf, -np.inf):
            # 無共同報酬的起日也不能藉由取交集藏起錯誤。
            wrong = self.strategy.copy()
            wrong.iloc[0] = bad
            with self.subTest(value=bad):
                for left, right in [(wrong, market), (market, wrong)]:
                    with self.assertRaisesRegex(ValueError, "非有限值"):
                        factors.fit(left, right, 252)
                with self.assertRaisesRegex(ValueError, "非有限值"):
                    factors.deflated_sharpe(wrong, 252, [-1, 1])
                with self.assertRaisesRegex(ValueError, "非有限值"):
                    factors.price_returns(wrong.abs())

    def test_empty_short_or_malformed_daily_samples(self):
        r = self.strategy
        malformed = r.copy()
        malformed.index = r.index.where(r.index != r.index[0], pd.NaT)
        for bad in [r.iloc[:0], r.iloc[:59], r.rename(index=lambda d: d.replace(year=2022)),
                    pd.concat([r, r.iloc[:1]]), malformed, r * 0 + 0.01]:
            with self.subTest(length=len(bad)):
                with self.assertRaises(ValueError):
                    factors.fit(bad, self.market, 252)
                with self.assertRaises(ValueError):
                    factors.deflated_sharpe(bad, 252, [-1, 1])
        for bad in [r.iloc[:0], r.iloc[:1], r * 0, -r.abs()]:
            with self.assertRaises(ValueError):
                factors.price_returns(bad)
        with self.assertRaisesRegex(ValueError, "非有限值"):
            factors.price_returns(pd.Series([1e-250, 1e250], index=r.index[:2]))
        with self.assertRaisesRegex(ValueError, "共同樣本過少"):
            factors.fit(r.iloc[:60], self.market.iloc[-60:], 252)
        with self.assertRaisesRegex(ValueError, "完全線性相依"):
            factors.fit(0.001 + 0.7 * self.market, self.market, 252)

    def test_invalid_annualization_or_dsr_inputs(self):
        for ann in [0, -1, np.inf, np.nan]:
            with self.assertRaisesRegex(ValueError, "年化因子"):
                factors.fit(self.strategy, self.market, ann)
            with self.assertRaisesRegex(ValueError, "年化因子"):
                factors.deflated_sharpe(self.strategy, ann, [-1, 1])
        for trials in [[], [1], [0, np.inf], [[1, 2], [3, 4]], 1.0]:
            with self.assertRaisesRegex(ValueError, "不足"):
                factors.deflated_sharpe(self.strategy, 252, trials)
        # 樣本峰度校正後，近乎固定正收益的兩點分布會讓 DSR 分母失效。
        narrow = pd.Series([0.101, 0.099] * 45, index=self.market.index)
        with self.assertRaisesRegex(ValueError, "變異數"):
            factors.deflated_sharpe(narrow, 252, [-1, 1])

    def test_selection_penalty(self):
        r = pd.Series([0.01, -0.01] * 150, index=pd.date_range("2023-01-01", periods=300))
        neutral = factors.deflated_sharpe(r, 365, np.zeros(20))
        self.assertAlmostEqual(neutral["DSR"], 0.5)
        with_dispersion = factors.deflated_sharpe(r, 365, [-1, 1] * 10)
        self.assertLess(with_dispersion["DSR"], 0.5)
        self.assertGreater(with_dispersion["SR_threshold"], 0)
        with self.assertRaisesRegex(ValueError, "不足"):
            factors.deflated_sharpe(r, 365, [1, np.nan])

    def test_dsr_daily_units_and_excess_kurtosis(self):
        n = len(self.market)
        r = pd.Series([0.011, -0.009] * (n // 2), index=self.market.index)
        result = factors.deflated_sharpe(r, 252, [-1, 1])
        # 對稱兩點分布的樣本偏態為零，超額峰度為 −2(n−1)/(n−3)。
        sr = 0.1 * np.sqrt((n - 1) / n)
        variance = 1 - sr ** 2 / (n - 3)
        daily_threshold = result["SR_threshold"] / np.sqrt(252)
        z = (sr - daily_threshold) * np.sqrt((n - 1) / variance)
        self.assertAlmostEqual(result["DSR"], NormalDist().cdf(z))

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

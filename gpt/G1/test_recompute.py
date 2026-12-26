"""G1 人工行情的時序、成本與算術檢查。"""
import unittest

import numpy as np
import pandas as pd

import recompute as g1


class FuturesTests(unittest.TestCase):
    def test_roll_uses_previous_volume_and_same_contract(self):
        days = pd.bdate_range("2024-01-11", "2024-01-18")
        rows = []
        for i, day in enumerate(days):
            # 1 月 17 日為第三個星期三，16 日開盤必須已換到二月。
            for contract, base, volume in [("202401", 100, 20), ("202402", 200, 10)]:
                rows.append([day, contract, "position", base + i, base + i, volume])
            rows.append([day, "202401/202402", "position", 5, 5, 1000])
            rows.append([day, "202402", "after_market", 999, 999, 1000])
        raw = pd.DataFrame(rows, columns=["date", "contract_date", "trading_session",
                                         "open", "close", "volume"])
        legs = g1.contracts(raw)
        self.assertEqual(legs.symbol.tolist(), ["202401", "202401", "202402", "202402"])
        self.assertAlmostEqual(legs.factor.iloc[2], 203 / 202)
        self.assertAlmostEqual(legs.gross.iloc[2], 204 / 203 - 1)
        raw.loc[(raw.date == days[1]) & (raw.contract_date == "202402"), "volume"] = 50
        other = g1.contracts(raw)
        self.assertEqual(other.symbol.tolist()[:2], ["202401", "202402"])
        pd.testing.assert_frame_equal(g1.contracts(raw[raw.date < days[-1]]), other.iloc[:-1])

    def test_switch_or_reverse_pays_two_sides(self):
        legs = pd.DataFrame({"symbol": list("aaabccde"), "gross": [0.01] * 8})
        positions = pd.Series([0, 1, -1, -1, 1, 0, 0, -1])
        book = g1.transactions(legs, positions)
        self.assertEqual(book.sides.tolist(), [0, 1, 2, 2, 2, 1, 0, 1])
        self.assertAlmostEqual((book.gross - book.sides * g1.FEE).sum(), -0.01 - 9 * g1.FEE)

    def test_signal_is_next_open_only(self):
        days = pd.bdate_range("2022-12-20", "2023-01-10")
        legs = pd.DataFrame({"symbol": "x", "gross": 0.0}, index=days)
        signal = pd.Series(0.0, index=days)
        signal.iloc[1] = 1
        legs.loc[days[1:4], "gross"] = [0.3, 0.2, 0.1]
        for delay, expected in [(1, 0.2), (2, 0.1)]:
            report = g1.futures_report(legs, signal, days[0], delay)
            # 兩個月，第一個月只有進場當天和隔天平倉產生成本。
            net = (1 + expected - g1.FEE) * (1 - g1.FEE) - 1
            self.assertAlmostEqual(report["base"]["monthly_mean"], net / 2)
        signal.iloc[4] = np.nan
        with self.assertRaisesRegex(ValueError, "缺 1 天訊號"):
            g1.futures_report(legs, signal, days[0])

    def test_mtx_includes_weeklies_and_excludes_spreads_and_night(self):
        days = pd.bdate_range("2023-01-02", periods=21)
        mtx = pd.DataFrame({
            "date": days.repeat(4),
            "contract_date": ["202302", "202301W1", "202301/202302", "202302"] * 21,
            "trading_session": ["position", "position", "position", "after_market"] * 21,
            "open_interest": [80, 20, 9000, 7000] * 21,
        })
        mtx.loc[81, "open_interest"] = 220
        firms = pd.DataFrame({
            "date": days.repeat(3),
            "short_open_interest_balance_volume": np.repeat(np.arange(1, 22), 3),
            "long_open_interest_balance_volume": 0,
        })
        self.assertEqual(g1.retail_signal(mtx, firms).tolist(), [-1, 1])
        firms["institutional_investors"] = ["投信", "外資", "自營商"] * 21
        with self.assertRaisesRegex(ValueError, "三大法人"):
            g1.retail_signal(mtx, firms.iloc[1:])
        with self.assertRaisesRegex(ValueError, "日盤未平倉量"):
            g1.retail_signal(mtx.assign(open_interest=np.nan), firms)


class PortfolioTests(unittest.TestCase):
    def test_calendar_zero_floor_and_lag(self):
        days = pd.date_range("2015-01-01", periods=92)
        zero = pd.Series(0.0, index=days)
        jump = zero.copy()
        jump.iloc[61] = 0.1
        groups = {"甲": [jump, zero], "乙": [zero], "丙": [zero[::2]],
                  "丁": [zero], "戊": [zero], "幣": [jump * 100]}
        ret, weights = g1.combine(groups, days[0], days[-1])
        self.assertEqual(ret.index[0], days[61])
        self.assertAlmostEqual(ret.iloc[0], 0.01)
        self.assertAlmostEqual(weights.iloc[0]["甲"], 0.2)
        a = 1 / (0.05 * np.sqrt(365 / 60))
        self.assertAlmostEqual(weights.iloc[1]["甲"], a / (a + 4 / 0.05))
        cut, early = g1.combine(groups, days[0], days[70])
        pd.testing.assert_series_equal(cut, ret.loc[:days[70]])
        pd.testing.assert_frame_equal(early, weights.loc[:days[70]])

    def test_compounding_and_initial_capital(self):
        dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-02-01"])
        r = pd.Series([-0.1, 0.2, 0.03], index=dates)
        summary = g1.score(r, 365)
        self.assertAlmostEqual(summary["monthly_mean"], (0.08 + 0.03) / 2)
        self.assertAlmostEqual(summary["drawdown"], -0.1)

    def test_open_return_not_available_over_market_holiday(self):
        days = pd.date_range("2015-01-01", periods=95)
        zero = pd.Series(0.0, index=days)
        # 甲在第 61 日開盤，下一個開盤是第 65 日。
        jump = zero.drop(days[62:65])
        jump.iloc[61] = 0.1
        groups = {"甲": [jump], "乙": [zero], "丙": [zero], "丁": [zero], "戊": [zero]}
        _, published = g1.combine(groups, days[0], days[-1])
        _, delayed = g1.combine(groups, days[0], days[-1], settled_only=True)
        self.assertLess(published.at[days[62], "甲"], 0.2)
        self.assertAlmostEqual(delayed.at[days[65], "甲"], 0.2)
        self.assertLess(delayed.at[days[66], "甲"], 0.2)
        self.assertAlmostEqual(published.at[days[62], "甲"], delayed.at[days[66], "甲"])


if __name__ == "__main__":
    unittest.main()

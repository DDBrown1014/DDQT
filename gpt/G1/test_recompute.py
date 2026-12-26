"""G1 人工行情的時序、成本與算術檢查。"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import audit_tables as tables
import recompute as g1
from public_inputs import check_tx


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
        pd.testing.assert_frame_equal(g1.contracts(raw, sessions=days), legs)
        # 漏掉結算前一日，使行情代理日曆提前換約。獨立日曆應直接拒絕。
        gap = raw.loc[raw.date.ne(pd.Timestamp("2024-01-16"))]
        self.assertEqual(g1.contracts(gap).loc["2024-01-15", "symbol"], "202402")
        with self.assertRaisesRegex(ValueError, "缺 1 日"):
            g1.contracts(gap, sessions=days)
        with self.assertRaisesRegex(ValueError, "未依日期"):
            g1.contracts(raw, sessions=days[::-1])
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

    def test_crosscheck_needs_both_directions(self):
        tx = pd.DataFrame({"date": ["2024-01-02"] * 2, "trading_session": "position",
                           "contract_date": ["202401", "202402"], "open": 100,
                           "close": 101, "volume": 10})
        ref = pd.DataFrame({"date": ["2024-01-02"], "contract": ["TX202401"],
                            "open": 100, "close": 101})
        with self.assertRaisesRegex(ValueError, "交易日或合約缺漏"):
            check_tx(tx, ref)
        ref.loc[0, "contract"] = "TX202402"
        with self.assertRaisesRegex(ValueError, "交易日或合約缺漏"):
            check_tx(tx.iloc[:1], ref)

    def test_signal_is_next_open_only(self):
        days = pd.bdate_range("2022-12-20", "2023-01-10")
        legs = pd.DataFrame({"symbol": "x", "gross": 0.0}, index=days)
        signal = pd.Series(0.0, index=days)
        signal.iloc[1] = 1
        with self.assertRaisesRegex(ValueError, "至少延後"):
            g1.futures_report(legs, signal, days[0], delay=0)
        legs.loc[days[1:4], "gross"] = [0.3, 0.2, 0.1]
        for delay, expected in [(1, 0.2), (2, 0.1)]:
            report = g1.futures_report(legs, signal, days[0], delay)
            # 兩個月，第一個月只有進場當天和隔天平倉產生成本。
            net = (1 + expected - g1.FEE) * (1 - g1.FEE) - 1
            self.assertAlmostEqual(report["base"]["monthly_mean"], net / 2)
        signal.iloc[4] = np.nan
        with self.assertRaisesRegex(ValueError, "缺 1 天訊號"):
            g1.futures_report(legs, signal, days[0])

    def test_exit_after_training_and_position_costs(self):
        days = pd.to_datetime(["2022-12-27", "2022-12-28", "2022-12-29", "2022-12-30",
                               "2023-01-03", "2023-01-04", "2023-01-05", "2023-01-06"])
        legs = pd.DataFrame({"symbol": "x", "gross": [0, 0.01, -0.01, 0.12, 0.02, 0.03, 0.04],
                             "exit_date": days[1:]}, index=days[:-1])
        hold = pd.Series(1.0, index=legs.index)
        result = g1.futures_report(legs, hold, days[1])
        boundary = result["boundary"]
        self.assertEqual(result["learn"]["days"], 3)
        self.assertEqual(boundary["learn_settled"]["days"], 2)
        # 兩天毛報酬相消，第一天仍應付進場費。
        net = [0.01 - g1.FEE, -0.01]
        expected = np.mean(net) * np.sqrt(252) / np.std(net, ddof=1)
        self.assertAlmostEqual(boundary["learn_settled"]["sharpe"], expected)
        self.assertEqual(boundary["crossed"], [["2022-12-30", "2023-01-03", 0.12]])
        self.assertEqual(boundary["flat_to_flat_sides"], 2)
        self.assertEqual(result["sides"], 1)
        self.assertEqual(boundary["prior_position"], 0)
        # 多一筆期前訊號，期間開始時已有持倉。原計分不含重新買進費。
        legs.loc[pd.Timestamp("2022-12-26")] = ["x", 0, days[0]]
        legs = legs.sort_index()
        carry = g1.futures_report(legs, pd.Series(1.0, index=legs.index), days[1])
        self.assertEqual(carry["sides"], 0)
        self.assertEqual(carry["boundary"]["prior_position"], 1)
        self.assertEqual(carry["boundary"]["flat_to_flat_sides"], 2)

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
            "institutional_investors": ["投信", "外資", "自營商"] * 21,
        })
        self.assertEqual(g1.retail_signal(mtx, firms).tolist(), [-1, 1])
        self.assertEqual(g1.retail_signal(mtx.drop(index=81), firms).tolist(), [-1, -1])
        with self.assertRaisesRegex(ValueError, "三大法人類別"):
            g1.retail_signal(mtx, firms.drop(columns="institutional_investors"))
        with self.assertRaisesRegex(ValueError, "日期不一致"):
            g1.retail_signal(mtx, firms.loc[firms.date.ne(days[5])])
        with self.assertRaisesRegex(ValueError, "三大法人"):
            g1.retail_signal(mtx, firms.iloc[1:])
        with self.assertRaisesRegex(ValueError, "日盤未平倉量"):
            g1.retail_signal(mtx.assign(open_interest=np.nan), firms)


class PortfolioTests(unittest.TestCase):
    def test_manifest_must_match_names_not_only_counts(self):
        sample = {"台股": {"動能": ["X", ["a"]]}, "幣": {"趨勢": ["Y", ["b"]]}}
        with patch.object(tables, "member_lists", return_value=sample):
            data = {"台股": {"動能": pd.Series(dtype=float)}}
            tables.check_members(data, portfolio=True)
            with self.assertRaisesRegex(ValueError, "市場與凍結名單"):
                tables.check_members(data)
            with self.assertRaisesRegex(ValueError, "組別與凍結名單"):
                tables.check_members({"台股": {"反轉": None}}, portfolio=True)

    def test_portfolio_accepts_tables_and_series_by_name(self):
        days = pd.date_range("2015-01-01", "2024-12-31")
        s = pd.Series(np.sin(np.arange(len(days))) / 100, index=days)
        groups = {m: {"趨勢": s, "持有": s * 0.5} for m in "甲乙丙丁戊"}
        groups["戊"] = pd.DataFrame(groups["戊"])
        summary = g1.portfolio_report(groups, days[0])
        self.assertEqual(summary["five_markets"]["days"], len(days) - 61)
        self.assertEqual(summary["members"], {m: 2 for m in "甲乙丙丁戊"})
        self.assertEqual(summary["coverage"]["戊"]["partial_dates"], 0)
        with self.assertRaisesRegex(ValueError, "必須在 2015"):
            g1.portfolio_report(groups, "2016-01-01")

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
        sessions = {name: members[0].index for name, members in groups.items()}
        groups["甲"] = [jump.reindex(days, fill_value=0)]
        _, guessed = g1.combine(groups, days[0], days[-1], settled_only=True)
        self.assertLess(guessed.at[days[63], "甲"], 0.2)
        _, checked = g1.combine(groups, days[0], days[-1], settled_only=True,
                                session_dates=sessions)
        pd.testing.assert_frame_equal(delayed, checked)
        groups["甲"][0].iloc[62] = 0.01
        with self.assertRaisesRegex(ValueError, "與交易日曆不符"):
            g1.combine(groups, days[0], days[-1], settled_only=True, session_dates=sessions)

    def test_missing_entire_constituent_is_not_zero(self):
        days = pd.date_range("2015-01-01", periods=95)
        zero = pd.Series(0.0, index=days)
        groups = {m: [zero] for m in "甲乙丙丁戊"}
        groups["丙"].append(pd.Series(0.01, index=days.shift(365)))
        with self.assertRaisesRegex(ValueError, "整段沒有資料"):
            g1.combine(groups, days[0], days[-1])


if __name__ == "__main__":
    unittest.main()

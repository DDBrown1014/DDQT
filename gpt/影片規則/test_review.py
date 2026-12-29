"""核對 G2 交件和 441baa8 的行為。快照測試記錄舊實作，並非修正後應照抄的規則。"""
import itertools
import unittest

import check_delivery as delivery
import check_examples as cases


class Delivery(unittest.TestCase):
    def test_documents(self):
        a = delivery.audit()
        self.assertEqual(a["summaries"], 33)
        self.assertEqual(a["classes"], {delivery.FULL: 31, "部分": 2})
        self.assertEqual(a["seconds"], {delivery.FULL: 116265, "部分": 8188})
        self.assertEqual(a["affected_window_seconds"], 314)
        self.assertEqual(a["timed_rule_rows"], 279)
        self.assertEqual(a["unreported_rule_rows"], 1)
        self.assertEqual(a["range_pairs"], 1333)
        self.assertEqual(a["time_references"], 3082)
        self.assertEqual(a["jump_links"], {"00-影片總表.md": 7, "研究對照與更新建議.md": 21,
                                          "逐課研究索引.md": 33})

    def test_time_format(self):
        self.assertEqual(delivery.seconds("1:30:37"), 5437)
        for bad in ("2:60", "60:02", "1:60:10", "1:01:60"):
            with self.assertRaises(ValueError):
                delivery.seconds(bad)


class Evidence(unittest.TestCase):
    def test_numbers(self):
        a = cases.arithmetic()
        self.assertEqual(a["01_quoted_and_chart"], ["2.166413", "2.197234"])
        self.assertEqual(a["03_ascending_and_pullback"],
                         ["1174.22284", "1136.13716", "38.08568", "1155.18"])
        self.assertEqual(a["12_pullback"], "16599.362")
        self.assertEqual(a["06_chart_buffer_alternative"], ["1.478723", "1.142857", "32.0000"])
        self.assertEqual(a["18_distance"], "1.658120")
        self.assertEqual(a["19_distance"], ["9.444444", "5.017921"])

    def test_plan_and_margin(self):
        a = cases.arithmetic()
        self.assertEqual(a["05_budget"], {"margin": 50, "two_attempts": 25, "cap": 20,
                                          "remaining_if_cap": 7.5})
        self.assertEqual(a["29_31_exposure"], [2, 2])
        self.assertEqual(a["33_eth"], "226.46")
        self.assertEqual(a["33_btc_percent_if_1000"], "-0.0248")
        self.assertEqual(a["33_btc_vs_lower_bound"], [6069, -7665.2])
        self.assertEqual(a["33_hypothetical_step_pct"], ["0.536193", "1.142857", .765052])

    def test_gap_changes_entry_set(self):
        self.assertEqual(cases.arithmetic()["32_fixed_multiple"], [
            {"stop": 109, "target": 127, "gap_122": True},
            {"stop": 112, "target": 121, "gap_122": False}])

    def test_only_closed_bars(self):
        for future in (-1000, 120, 5000):
            series = [(480, 100), (720, future)]
            self.assertIsNone(cases.known_at(479, series))
            self.assertEqual(cases.known_at(705, series), 100)
            self.assertEqual(cases.known_at(720, series), future)

    def test_no_unfinished_squeeze(self):
        self.assertEqual(cases.last_two([0, 1, 1]), [])
        self.assertEqual(cases.last_two([0, 1, 1, 0]), [(3, [1, 2])])
        self.assertEqual(cases.last_two([0, 1, 1, 1, 0]), [(4, [2, 3])])
        self.assertEqual(cases.last_two([1, 0]), [(1, [0])])
        for flags in itertools.product([0, 1], repeat=8):
            for i in range(len(flags) + 1):
                self.assertEqual(cases.last_two(flags[:i]),
                                 [p for p in cases.last_two(flags) if p[0] < i])


class LegacyBehavior(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = cases.run()

    def test_pivots_needing_confirmation(self):
        d = self.data["pivots"]
        self.assertEqual(d["four"]["latest_first"], [112, 120, 100, 110, None, None])
        self.assertIsNone(d["five"]["latest_first"][-1])
        for n, k in enumerate(("four", "five", "six")):
            self.assertEqual(d[k]["confirmed_at"], 18 + n * 4)
            self.assertFalse(d[k]["third_before"])
            self.assertTrue(d[k]["third"])
        self.assertFalse(d["five"]["second"])
        self.assertFalse(d["at_edge"]["third"])

    def test_expiry_boundary(self):
        d = self.data["expiry"]
        self.assertEqual(d["both"]["exit_price"], 98)
        for k in ("second_low", "second_high"):
            self.assertEqual(d[k], {"entry_index": 1, "exit_index": 2, "exit_price": 101})
        self.assertEqual(d["second_low_hold_two"]["exit_price"], 98)
        self.assertEqual(d["gap"]["exit_price"], 96)

    def test_96_held_bars(self):
        d = self.data["hold96"]
        self.assertEqual(self.data["hold96_quiet_extra"]["bars_to_close"], 97)
        for s in (1, -1):
            self.assertEqual(d[f"96_{s}"]["bars_to_close"], 96)
            self.assertEqual(d[f"97_{s}"], {"bars_to_close": 97, "gross_R": .5,
                                              "exit_price": 100 + s})

    def test_round_trip_cost_on_flat(self):
        self.assertEqual(self.data["cost"]["flat"], {"net_bp": -2, "risk": None, "net_R": None,
                                                     "by_entry_and_stop_R": -.01})
        self.assertEqual(self.data["cost"]["gain"], {"net_bp": 98, "risk": .02, "net_R": .49,
                                                     "by_entry_and_stop_R": .49})

    def test_period_aggregation(self):
        self.assertEqual(self.data["boundary"], {"learning_count": 2, "validation_count": 0,
                                                 "learning_mean_bp": -10, "daily_sums_bp": [10, 0]})

    def test_grid_accounting(self):
        d = self.data["grid"]
        self.assertEqual(d["flat"]["equity"], 1)
        for n, k in enumerate(("flat", "open", "round_trip")):
            self.assertEqual(d[k]["fills"], n)
            self.assertEqual(d[k]["completed_round_trips"], n // 2)
        self.assertEqual(d["open"]["won"], d["round_trip"]["won"])
        self.assertGreater(d["open"]["won"], 0)
        self.assertLess(d["open"]["quantity"], 0)
        self.assertLess(d["open"]["equity"], 1)
        self.assertGreater(d["round_trip"]["equity"], 1)

    def test_grid_reset_level(self):
        self.assertEqual(self.data["grid"]["below_edge"]["resets"], 0)
        self.assertEqual(self.data["grid"]["one_step_past"]["resets"], 1)


if __name__ == "__main__":
    unittest.main()

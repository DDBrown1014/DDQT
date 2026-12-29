"""G2 合成案例，對應 7b897c4 和 a9e395b。只讀本庫程式，不讀行情，不執行研究主程式。"""
import json
from math import log
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ddqt import intraday
from ddqt.grid import grid, target
from research import t9_m15


def synthetic_pivots(points):
    """相鄰端點相隔 4 根，每根都只有一個價格，排除包含和同價。"""
    x = np.arange(len(points)) * 4
    price = np.interp(np.arange(x[-1] + 1), x, points)
    times = pd.date_range("2022-06-01", periods=len(price), freq="15min")
    p, i, side, new = intraday.pivots(price, price, 2, 4)
    signal = intraday.signals(price, price, price, price, times)
    t = x[-2] + 2
    if not (side[t] == -1 and new[t] and i[t, 0] == x[-2]):
        raise AssertionError("人工末端低點和右兩棒不符")
    return {
        "confirmed_at": int(t),
        "latest_first": [float(v) if np.isfinite(v) else None for v in p[t]],
        "second": bool(signal["纏論 第二類買點"][0][t]),
        "third": bool(signal["纏論 第三類買點"][0][t]),
        "third_before": bool(signal["纏論 第三類買點"][0][t-1]),
    }


def expiry(second=(100, 101, 97, 101), hold=1, first=(100, 101, 99, 100)):
    """第 0 根收盤有訊號，第 1 根開盤進，保留足夠後續棒。"""
    quiet = (100, 100, 100, 100)
    o, h, l, c = np.array([quiet, first, second, quiet, quiet], dtype=float).T.copy()
    e, x, g, _ = intraday.trades(o, h, l, c, np.arange(5) == 0,
                              np.full(5, 98.), np.full(5, 104.), hold)
    return {"entry_index": int(e[0]), "exit_index": int(x[0]),
            "exit_price": round(float(o[e[0]] * (1 + g[0])), 8)}


def segment_boundary():
    """兩筆虛構的淨變動，直接查彙總輸入，不經 load、book 或報表輸出。"""
    trades = pd.DataFrame({
        "t": pd.to_datetime(["2022-12-27", "2022-12-30"]),
        "x": pd.to_datetime(["2022-12-28", "2023-01-03"]),
        "net": [.001, -.003], "g": [.0012, -.0028],
        "R": [.12, -.28], "Rn": [.1, -.3], "rr": [1, 1]
    })
    periods = {"學習": ("2021", "2022"), "驗證": ("2023", "2024")}
    daily = []
    old_sharpe = t9_m15.stats.sharpe

    def inspect_input(r):
        daily.append(round(float(r.sum()) * 1e4, 6))
        return old_sharpe(r)

    with patch.object(t9_m15, "SEG", periods), patch.object(
            t9_m15.stats, "sharpe", side_effect=inspect_input):
        row = t9_m15.line("合成", "跨年", trades)
    return {"learning_count": row["學習筆數"], "validation_count": row["驗證筆數"],
            "learning_mean_bp": float(row["學習淨bp"]),
            "daily_sums_bp": daily}


def grid_case(last, mode=0, stop=0):
    """以第一筆成交的開倉成本核對權益，另列一趟來回的對照。"""
    p, distance, factor, leverage, maker = 100., .2, 1.01, 3., .0002
    count = round(log((1 + distance) / (1 - distance)) / log(factor))
    initial = round(log(1 / (1 - distance)) / log(factor))
    q = leverage / (count * p)
    a, b = [p * (1 - distance) * factor**i for i in (initial, initial + 1)]
    c = np.array(last, dtype=float)
    o = np.r_[p, c[:-1]]
    eq, dead, won, fills, resets = grid(
        o, np.maximum(o, c), np.minimum(o, c), c, np.zeros(len(c)),
        np.arange(len(c)), distance, .01, leverage, mode, stop,
        maker, .0008, 0., 0.)
    row = {"fills": int(fills), "resets": int(resets), "dead": int(dead),
           "won": round(float(won), 12), "equity": round(float(eq[-1]), 12)}
    if mode == 0:
        # 僅用於下列 0、1、2 筆的三條明定路徑。按現金與末價獨立核對。
        inventory = [0., -q, 0.][fills]
        cash = [1., 1 + q*b*(1-maker), 1 + q*(b-a) - q*(b+a)*maker][fills]
        np.testing.assert_allclose(eq[-1], cash + inventory*c[-1], rtol=0, atol=1e-11)
        np.testing.assert_allclose(target(0, q, initial + (fills == 1), count, initial),
                                   inventory, rtol=0, atol=1e-11)
        row["completed_round_trips"] = int(fills == 2)
        row["quantity"] = round(inventory, 12)
    return row


def timed_exit(held_bars, side, cross=True):
    """第 1 至 96 根固定在 100，第 97 根可選維持原價或穿過停損再收復。"""
    if held_bars not in (96, 97) or side not in (1, -1):
        raise ValueError("人工時間與方向")
    o = np.full(held_bars + 1, 100.)
    h, l, c = o.copy(), o.copy(), o.copy()
    if held_bars == 97 and cross:
        h[-1], l[-1], c[-1] = 101, 97, 101
    # 空方實價以 100 為中心鏡射，再轉為舊版傳給 trades 的負價座標。
    shift = 0 if side == 1 else -200
    sig = np.arange(len(o)) == 0
    e, x, g, r = intraday.trades(o + shift, h + shift, l + shift, c + shift,
                                sig, o + shift - 2, o + shift + 4, 96)
    return {"bars_to_close": int(x[0] - e[0] + 1), "gross_R": float(r[0]),
            "exit_price": round(float(100 + side * 100 * g[0]), 8)}


def cost_on_exit(price):
    """book 只接收人工 K 棒與訊號，只有一個多單。真實載入函式由 mock 攔下。"""
    sample = pd.DataFrame([(100., 100., 100., 100.)] * 5, columns=list("ohlc"),
                          index=pd.date_range("2022-07-01", periods=5, freq="15min"))
    sample.iloc[2] = (100., 101., 99., price)

    def signals(o, h, l, c, times):
        return {"固定": ((np.arange(len(o)) == 0) & (o > 0),
                        np.full(len(o), 98.), np.full(len(o), 104.))}

    with patch.object(t9_m15, "load", return_value=sample), patch.object(
            t9_m15.D, "signals", side_effect=signals):
        row = t9_m15.book("黃金", "人工價格", hold=1)["固定"].iloc[0]
    return {"net_bp": round(float(row.net) * 1e4, 8),
            "risk": None if pd.isna(row.risk) else float(row.risk),
            "net_R": None if pd.isna(row.Rn) else float(row.Rn),
            "by_entry_and_stop_R": round(float(row.net) / .02, 8)}


def known_at(t, closed):
    """closed 是 (可以讀到的時間, 已完成的值) 配對，例子假設無發佈延遲。"""
    return max(((when, value) for when, value in closed if when <= t),
               default=(-1, None))[1]


def last_two(flags):
    """只辨認已結束的擠壓區塊，傳回 (確認棒, 可回查的末棒)。不定義任何指標。"""
    out, window = [], []
    for t, squeezed in enumerate(flags):
        if squeezed:
            window = (window + [t])[-2:]
        elif window:
            out.append((t, window))
            window = []
    return out


def timing():
    hours = [(8 * 60, 100), (12 * 60, 120)]
    return {"11:45": known_at(11 * 60 + 45, hours), "12:00": known_at(12 * 60, hours),
            "unfinished": last_two([0, 1, 1]), "ended": last_two([0, 1, 1, 0]),
            "continued": last_two([0, 1, 1, 1, 0]), "single": last_two([0, 1, 0])}


def arithmetic():
    """示範數字按十進位輸入，保留足夠位數再顯示。價差倍數全為未扣費的計畫值。"""
    from decimal import Decimal as D

    def ratio(a, b):
        return str(round(D(a) / D(b), 6))

    lo, hi, r = D("1074.49"), D("1235.87"), D(".618")
    a, b = lo + r * (hi - lo), hi - r * (hi - lo)
    take = D("1171.52")
    stop = D("1233.93")
    targets = {st: 115 + 2 * (115 - st) for st in (109, 112)}
    return {
        "01_quoted_and_chart": [ratio(x - take, stop - x)
                                for x in (D("1214.22"), D("1214.41"))],
        "03_ascending_and_pullback": [str(x) for x in (a, b, a - b, (lo + hi) / 2)],
        "05_budget": {"margin": 1000 / 20, "two_attempts": 12.5 * 2,
                      "cap": 1000 * .02, "remaining_if_cap": 1000 * .02 - 12.5},
        "06_chart_buffer_alternative": [ratio(29239 - 29100, 29333 - 29239),
                                        ratio(24, 16 + 5), str(5000 * D(".0064"))],
        "12_pullback": str(18386 - r * (18386 - 15495)),
        "18_distance": ratio("1.94", "1.17"),
        "19_distance": [ratio("17", "1.8"), ratio("14", "2.79")],
        "29_31_exposure": [.2 * 10, .1 * 20],
        "32_fixed_multiple": [{"stop": st, "target": tgt, "gap_122": st < 122 < tgt}
                              for st, tgt in targets.items()],
        "33_eth": str(D("661.12") - D("434.66")),
        "33_btc_percent_if_1000": str(D("-.248") * 100 / 1000),
        "33_btc_vs_lower_bound": [76069 - 70000, round(62334.8 - 70000, 1)],
        "33_hypothetical_step_pct": [ratio(800 * 100, 149200), ratio(800 * 100, 70000),
                                     round(((150000 / 70000) ** (1 / 100) - 1) * 100, 6)],
    }


def run():
    return {
        "arithmetic": arithmetic(),
        "timing": timing(),
        "hold96": {f"{n}_{s}": timed_exit(n, s) for n in (96, 97) for s in (1, -1)},
        "hold96_quiet_extra": timed_exit(97, 1, False),
        "cost": {"flat": cost_on_exit(100), "gain": cost_on_exit(101)},
        "pivots": {
            "four": synthetic_pivots([102, 110, 100, 120, 112, 118]),
            "five": synthetic_pivots([115, 103, 110, 100, 120, 112, 118]),
            "six": synthetic_pivots([100, 115, 103, 110, 100, 120, 112, 118]),
            "at_edge": synthetic_pivots([100, 115, 103, 110, 100, 120, 110, 118]),
        },
        "expiry": {
            "both": expiry(first=(100, 105, 97, 100)),
            "second_low": expiry(),
            "second_high": expiry(second=(100, 105, 99, 101)),
            "second_low_hold_two": expiry(hold=2),
            "gap": expiry(second=(96, 101, 95, 100), hold=2),
        },
        "boundary": segment_boundary(),
        "grid": {
            "flat": grid_case([100.]),
            "open": grid_case([100.574]),
            "round_trip": grid_case([100.574, 99.57]),
            "below_edge": grid_case([79.8], 1, 1),
            "one_step_past": grid_case([79.2], 1, 1),
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False))

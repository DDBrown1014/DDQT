"""依 b68ff2f 的規格核對一份已公布的 QQQ 模擬淨值表。無交易或調參。"""
import argparse
import csv
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np

SOURCE = ("https://raw.githubusercontent.com/giovannibrusco/zarattini-2023-orb-qqq/"
          "a46b4e89fb50fd0f748785c9bc1e5c45ecfb381b/assets/equity_curves.csv")
DIGEST = "369f299ccfcd5f5de8d0fec4e7958c74e33565dbb356bd685bd957daafd6f5ff"
COLUMNS = ("replication", "slippage", "nq_filter", "placebo_qqq925", "buy_hold")
PAIRS = ((2, 3), (2, 4), (2, 1), (1, 0))
CAPITAL = 25_000.0
ANNUAL = 252
QUANTILES = (0.00625, 0.025, 0.975, 0.99375)


def parse(payload):
    reader = csv.reader(StringIO(payload.decode("utf-8-sig")))
    if next(reader, None) != ["date", *COLUMNS]:
        raise ValueError("淨值欄位或順序與原始版本不同")
    dates, values = [], []
    for row in reader:
        if len(row) != len(COLUMNS) + 1:
            raise ValueError("淨值欄數不符")
        day = date.fromisoformat(row[0])
        if day.isoformat() != row[0] or not date(2016, 1, 1) <= day <= date(2023, 2, 17):
            raise ValueError("淨值日期超出原規格")
        if dates and dates[-1] >= day:
            raise ValueError("日期重複或未排序")
        dates.append(day)
        values.append(list(map(float, row[1:])))
    v = np.asarray(values, dtype=float)
    if len(dates) < 2 or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("淨值不完整或含非正值")
    return dates, v


def read_frozen(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"檔案與登記的版本不同，應取自 {SOURCE}")
    return parse(data)


def sharpe(returns):
    sd = returns.std(axis=0, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("標準差為零")
    return sqrt(ANNUAL) * returns.mean(axis=0) / sd


def drawdown(values):
    return np.min(values / np.maximum.accumulate(values, axis=0) - 1, axis=0)


def hac_t(diff, lags=5):
    """只有截距的 Newey–West t 值，Bartlett 權重，無小樣本修正。"""
    if len(diff) <= lags or lags < 0:
        raise ValueError("相對落後期數而言樣本過短")
    d = diff - diff.mean()
    var_sum = d @ d
    for k in range(1, lags + 1):
        var_sum += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k])
    if var_sum <= 0:
        raise ValueError("報酬差無法估計標準誤")
    return float(diff.sum() / sqrt(var_sum))


def block_moments(r, starts, block):
    """循環區塊的頭兩個原始動差。末區塊只取補足原樣本所需的部分。"""
    n, cols = r.shape
    if not 1 <= block <= n or starts.ndim != 2 or starts.shape[1] != ceil(n / block):
        raise ValueError("區塊長度或起點個數不符")
    if not np.issubdtype(starts.dtype, np.integer) or (starts < 0).any() or (starts >= n).any():
        raise ValueError("區塊起點超出樣本或不是整數")
    lengths = np.minimum(block, n - np.arange(0, n, block))
    extended = np.vstack([r, r[:block - 1]])

    def total(x):
        acc = np.vstack([np.zeros(cols), x.cumsum(axis=0)])
        return (acc[starts + lengths] - acc[starts]).sum(axis=1)

    sums = total(extended)
    second = total(extended ** 2)
    var = (second - sums ** 2 / n) / (n - 1)
    if (var <= 0).any():
        raise ValueError("重抽後標準差為零")
    return sums / n, np.sqrt(var)


def paired_intervals(r):
    # 五欄用同一批日索引。一次抽一個長 20 日的區塊，共重建 9,999 條序列。
    n = len(r)
    starts = np.random.default_rng(20261226).integers(0, n, (9999, ceil(n / 20)))
    means, sds = block_moments(r, starts, 20)
    sr = sqrt(ANNUAL) * means / sds
    result = {}
    observed = sharpe(r)
    for i, j in PAIRS:
        diff = r[:, i] - r[:, j]
        result[f"{COLUMNS[i]} minus {COLUMNS[j]}"] = {
            "annual_mean_difference": float(diff.mean() * ANNUAL),
            "mean_percentiles": np.quantile(ANNUAL * (means[:, i] - means[:, j]), QUANTILES).tolist(),
            "hac_t": hac_t(diff),
            "sharpe_difference": float(observed[i] - observed[j]),
            "sharpe_percentiles": np.quantile(sr[:, i] - sr[:, j], QUANTILES).tolist(),
        }
    return result


def report(dates, curves):
    r = curves[1:] / curves[:-1] - 1
    with_initial = np.vstack([np.full(len(COLUMNS), CAPITAL), curves])
    sr, dd = sharpe(r), drawdown(curves)
    adjusted_sr = sharpe(with_initial[1:] / with_initial[:-1] - 1)
    adjusted_dd = drawdown(with_initial)
    years = (dates[-1] - dates[0]).days / 365.25
    annual_ends = {d.year: curves[i] for i, d in enumerate(dates)}
    pnl_by_year = np.diff(np.vstack([with_initial[0], *annual_ends.values()]), axis=0)
    out = {
        "source": SOURCE, "observations": len(dates),
        "first": dates[0].isoformat(), "last": dates[-1].isoformat(), "series": {},
        "quantiles": QUANTILES, "paired": paired_intervals(r),
    }
    for i, name in enumerate(COLUMNS):
        out["series"][name] = {
            "first_change": float(curves[0, i] - CAPITAL),
            "terminal": float(curves[-1, i]),
            "net_change": float(curves[-1, i] - CAPITAL),
            "sharpe": float(sr[i]),
            "cagr": float((curves[-1, i] / curves[0, i]) ** (1 / years) - 1),
            "max_drawdown": float(dd[i]),
            "initial_included_sharpe": float(adjusted_sr[i]),
            "initial_included_drawdown": float(adjusted_dd[i]),
            "yearly_pnl": dict(zip(annual_ends, pnl_by_year[:, i].tolist())),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path, help="只接受已核對雜湊的原作者公開 CSV")
    args = parser.parse_args()
    print(json.dumps(report(*read_frozen(args.csv_file)), indent=2, allow_nan=False))

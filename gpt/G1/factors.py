"""驗證段的一因子市場曝險與多重測試檢查。"""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from audit_tables import check_members, daily_trials, member_lists
from public_inputs import verified
from recompute import END, FEE, contracts, load_finmind, transactions


PRICE_REPO = "maxhse/tw-stock-data/5cfb14b67c3ce575254e138e5a86b30a12432966/data/"
TAIWAN = (
    PRICE_REPO + "public/twii.csv",
    "b11fc1ab75dd99a95c1d56b909cc12ff3cce2b5dcf60fd8cc82893903687a536",
)
SP500 = (
    PRICE_REPO + "us/k/_GSPC.json",
    "51da5f59c0f3b91690a4860b6cae7cd24a518dc9c185db06f5d779c5bac9c43c",
)
BTC = (
    "riba2534/bitcoin-cycle-analysis/7ca6341c76efcf465630dee7a7a3274cd8a17aaf/data/btcusdt_1d.csv",
    "762416ade6adcc57e4545f4e6ff489d6c6697ac555d6bd391607d72336708cd1",
)


def _validation_series(series, label):
    """只查驗證段。缺交易日可比對，已有日期卻缺值則不可當作休市。"""
    if not isinstance(series, pd.Series) or series.empty:
        raise ValueError(f"{label}缺少日序列")
    dates = series.index
    if not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or dates.tz is not None:
        raise ValueError(f"{label}須使用完整的當地交易日期")
    series = series.sort_index().loc["2023":END]
    if series.empty:
        raise ValueError(f"{label}驗證段為空")
    if not series.index.is_unique or not series.index.equals(series.index.normalize()):
        raise ValueError(f"{label}交易日重複或含盤中時刻")
    values = series.to_numpy(dtype=float, na_value=np.nan)
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(f"{label}含非有限值，首日 {series.index[bad][0].date()}")
    return pd.Series(values, index=series.index, name=series.name)


def price_returns(price):
    """只用驗證段內的相鄰開盤。資料本身不能證明沒有漏掉整個交易日。"""
    price = _validation_series(price, "對照價格")
    if len(price) < 2 or (price <= 0).any():
        raise ValueError("對照開盤不足兩日或價格非正")
    with np.errstate(over="ignore"):
        result = (price.shift(-1) / price - 1).iloc[:-1]
    if not np.isfinite(result).all():
        raise ValueError("對照價格換算報酬後含非有限值")
    return result


def market_returns(cache, legs):
    def csv_open(source):
        raw = pd.read_csv(BytesIO(verified(source, cache)), parse_dates=["date"])
        return price_returns(raw.set_index("date").open)

    sp = json.loads(verified(SP500, cache))
    us = price_returns(pd.Series(sp["o"], index=pd.to_datetime(sp["t"], unit="D")))
    tw, btc = csv_open(TAIWAN), csv_open(BTC)
    passive = transactions(legs, pd.Series(1.0, index=legs.index))
    tx = (passive.gross - FEE * passive.sides).loc["2023":END]
    return {"台指期": tx, "台股": tw, "台槓桿ETF": tw, "美股": us,
            "資產輪動": us, "幣": btc, "幣套利": btc}


def align_returns(returns, market):
    """回傳共同起日樣本、僅策略有的起日、僅對照有的起日。無法核對出場日。"""
    strategy = _validation_series(returns, "策略報酬")
    benchmark = _validation_series(market, "對照報酬")
    strategy_only = strategy.index.difference(benchmark.index)
    market_only = benchmark.index.difference(strategy.index)
    sample = pd.concat({"strategy": strategy, "market": benchmark}, axis=1, join="inner")
    return sample, strategy_only, market_only


def _paired_fit(returns, market, ann):
    """迴歸與 DSR 共用同一批觀測，五個落後期按對齊後的觀測順序計。"""
    if not math.isfinite(ann) or ann <= 0:
        raise ValueError("年化因子須為正有限值")
    sample, strategy_only, market_only = align_returns(returns, market)
    if len(sample) < 60:
        raise ValueError(f"共同樣本過少，共 {len(sample)} 日，僅策略 {len(strategy_only)} 日，"
                         f"僅對照 {len(market_only)} 日")
    y = sample.strategy.to_numpy()
    x = np.column_stack([np.ones(len(y)), sample.market.to_numpy()])
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 2:
        raise ValueError("對照報酬為常數")
    if np.linalg.matrix_rank(np.column_stack([x, y])) < 3:
        raise ValueError("策略報酬為常數或與對照完全線性相依，無法估計截距標準誤")
    residual = y - x @ coef
    # 截距對各觀測值的權重取自 (X'X)^(-1) X' 第一行。
    weighted = residual * np.linalg.solve(x.T @ x, x.T)[0]
    variance = weighted @ weighted
    for lag in range(1, 6):
        variance += 2 * (1 - lag / 6) * (weighted[lag:] @ weighted[:-lag])
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("無法估計截距標準誤")
    estimates = {
        "n": len(sample),
        "beta": float(coef[1]),
        "alpha": float(coef[0] * ann),
        "t_HAC": float(coef[0] / math.sqrt(variance)),
        "r2": float(1 - residual.var() / y.var()),
        "strategy_only": len(strategy_only),
        "market_only": len(market_only),
    }
    if not all(math.isfinite(value) for value in estimates.values()):
        raise ValueError("迴歸估計含非有限值")
    return estimates, sample.strategy


def fit(returns, market, ann):
    """以 Bartlett 權數估 Newey–West 截距標準誤，固定五個落後期。"""
    estimates, _ = _paired_fit(returns, market, ann)
    return estimates


def deflated_sharpe(returns, ann, trial_sharpes):
    """以全部非對照參數列的年化驗證夏普估算，僅作敏感度分析。"""
    if not math.isfinite(ann) or ann <= 0:
        raise ValueError("年化因子須為正有限值")
    trials = np.asarray(trial_sharpes, dtype=float)
    if trials.ndim != 1 or trials.size < 2 or not np.isfinite(trials).all():
        raise ValueError("試驗夏普資料不足")
    n = trials.size
    normal = NormalDist()
    euler = 0.5772156649015329
    z = ((1 - euler) * normal.inv_cdf(1 - 1 / n)
         + euler * normal.inv_cdf(1 - 1 / (n * math.e)))
    threshold = trials.std(ddof=1) * z
    series = _validation_series(returns, "DSR 報酬")
    if len(series) < 60 or series.min() == series.max():
        raise ValueError("DSR 報酬不足或為常數")
    std = series.std(ddof=1)
    if not np.isfinite(threshold) or not np.isfinite(std) or std <= 0:
        raise ValueError("DSR 門檻或標準差無效")
    sr = series.mean() / std
    # pandas 的 kurt() 是超額峰度，原式的 Pearson 峰度減一等於此處加二。
    variance = 1 - sr * series.skew() + (series.kurt() + 2) * sr ** 2 / 4
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("DSR 變異數須為正有限值")
    adjusted = (sr - threshold / math.sqrt(ann)) * math.sqrt((len(series) - 1) / variance)
    if not np.isfinite(adjusted):
        raise ValueError("DSR 標準化結果無效")
    return {"SR_threshold": float(threshold), "DSR": normal.cdf(adjusted)}


def evaluate(groups, references):
    trials = daily_trials()
    non_control = ~trials.name.str.contains("買了放著|對照")
    distribution = trials.loc[non_control, "check_sr"]
    rows = []
    for market, members in member_lists().items():
        ann = 365 if market in {"幣", "幣套利"} else 252
        for name in members:
            estimates, r = _paired_fit(groups[market][name], references[market], ann)
            dsr = deflated_sharpe(r, ann, distribution)
            rows.append({"市場": market, "策略": name, **estimates, **dsr})
    return pd.DataFrame(rows)


def summary(estimates):
    threshold = NormalDist().inv_cdf(1 - 0.05 / (2 * 66))
    print("strategy_only、market_only 是僅策略、僅對照有的起日數。"
          "共同起日仍須假設出場日一致，雙方同時缺日無法由此發現。")
    print("DSR 僅作敏感度分析。個別參數與組合的試驗單位、日曆未必一致，"
          "跨試驗與日報酬的相依性未校正。")
    print(estimates.round(6).to_string(index=False))
    print("正截距", (estimates.alpha > 0).sum(),
          "年化中位數", estimates.alpha.median(),
          "正截距 t > 1.96", estimates.loc[estimates.t_HAC > 1.96, "策略"].tolist(),
          "66 組 Bonferroni", estimates.loc[estimates.t_HAC > threshold, "策略"].tolist(),
          "DSR > 0.95", estimates.loc[estimates.DSR > 0.95, "策略"].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    tx = contracts(load_finmind(args.data, "TaiwanFuturesDaily_data_id_TX"))
    benchmarks = market_returns(args.data / "public", tx)
    trusted = pd.read_pickle(args.data / "sleeves.pkl")
    check_members(trusted)
    summary(evaluate(trusted, benchmarks))

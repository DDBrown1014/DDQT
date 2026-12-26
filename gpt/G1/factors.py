"""驗證段的一因子市場曝險與多重測試檢查。"""
import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from audit_tables import daily_trials, member_lists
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


def market_returns(cache, legs):
    def price_returns(price):
        price = price.sort_index().loc["2023":END]
        if not price.index.is_unique or price.isna().any() or (price <= 0).any():
            raise ValueError("對照價格缺漏、非正或重複")
        return (price.shift(-1) / price - 1).iloc[:-1]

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


def fit(returns, market, ann):
    """以 Bartlett 權數估 Newey–West 截距標準誤，固定五個落後期。"""
    aligned = pd.concat({"strategy": returns, "market": market}, axis=1, join="inner")
    sample = aligned.sort_index().loc["2023":END].dropna()
    if len(sample) < 60 or not sample.index.is_unique:
        raise ValueError("共同樣本過少或交易日重複")
    y = sample.strategy.to_numpy()
    x = np.column_stack([np.ones(len(y)), sample.market.to_numpy()])
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != 2:
        raise ValueError("對照報酬為常數")
    residual = y - x @ coef
    # 截距對各觀測值的權重取自 (X'X)^(-1) X' 第一行。
    weighted = residual * np.linalg.solve(x.T @ x, x.T)[0]
    variance = weighted @ weighted
    for lag in range(1, 6):
        variance += 2 * (1 - lag / 6) * (weighted[lag:] @ weighted[:-lag])
    if variance <= 0 or y.var() == 0:
        raise ValueError("無法估計截距標準誤")
    return {
        "n": len(sample),
        "beta": float(coef[1]),
        "alpha": float(coef[0] * ann),
        "t_HAC": float(coef[0] / math.sqrt(variance)),
        "r2": float(1 - residual.var() / y.var()),
    }


def deflated_sharpe(returns, ann, trial_sharpes):
    """以全部非對照參數列的驗證夏普估算。跨策略相依使有效次數未知。"""
    trials = np.asarray(trial_sharpes, dtype=float)
    n = len(trials)
    if n < 2 or not np.isfinite(trials).all():
        raise ValueError("試驗夏普資料不足")
    normal = NormalDist()
    euler = 0.5772156649015329
    z = ((1 - euler) * normal.inv_cdf(1 - 1 / n)
         + euler * normal.inv_cdf(1 - 1 / (n * math.e)))
    threshold = trials.std(ddof=1) * z
    series = returns.sort_index().loc["2023":END].dropna()
    if len(series) < 60 or series.std() == 0:
        raise ValueError("無法計算 DSR")
    sr = series.mean() / series.std(ddof=1)
    variance = 1 - sr * series.skew() + (series.kurt() + 2) * sr ** 2 / 4
    adjusted = (sr - threshold / math.sqrt(ann)) * math.sqrt((len(series) - 1) / variance)
    return {"SR_threshold": float(threshold), "DSR": normal.cdf(adjusted)}


def evaluate(groups, references):
    trials = daily_trials()
    non_control = ~trials.name.str.contains("買了放著|對照")
    distribution = trials.loc[non_control, "check_sr"]
    rows = []
    for market, members in member_lists().items():
        ann = 365 if market in {"幣", "幣套利"} else 252
        for name in members:
            # 只使用下一個開盤仍在期限內的對照日。
            r = groups[market][name].reindex(references[market].index).dropna()
            estimates = fit(r, references[market], ann)
            dsr = deflated_sharpe(r, ann, distribution)
            rows.append({"市場": market, "策略": name, **estimates, **dsr})
    return pd.DataFrame(rows)


def summary(estimates):
    threshold = NormalDist().inv_cdf(1 - 0.05 / (2 * 66))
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
    summary(evaluate(trusted, benchmarks))

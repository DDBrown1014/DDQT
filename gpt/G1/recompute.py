"""G1 獨立重算。只讀資料，不匯入 ddqt 或 research，所有日期截至 2024 年底。"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


END = pd.Timestamp("2024-12-31")
FEE = 0.00027


def score(returns, annual_days):
    if len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError("報酬不足或含缺值")
    sd = returns.std(ddof=1)
    wealth = (1 + returns).cumprod()
    drawdown = wealth / wealth.cummax().clip(lower=1) - 1
    months = (1 + returns).resample("ME").prod() - 1
    return {
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "days": len(returns),
        "monthly_mean": float(months.mean()),
        "sharpe": float(returns.mean() * math.sqrt(annual_days) / sd) if sd else None,
        "drawdown": float(drawdown.min()),
    }


def load_finmind(path, prefix):
    files = sorted(f for f in (path / "finmind").glob(prefix + "*.json")
                   if f.stem == prefix or f.stem.startswith(prefix + "_"))
    if len(files) != 1:
        raise ValueError(f"{prefix} 需要恰好一份原始資料，找到 {len(files)} 份")
    payload = json.loads(files[0].read_text(encoding="utf-8-sig"))
    if payload.get("status", 200) != 200 or not payload.get("data"):
        raise ValueError(f"{prefix} 回應沒有資料")
    frame = pd.DataFrame(payload["data"])
    if "futures_id" in frame and not frame.futures_id.eq(prefix.rsplit("_", 1)[-1]).all():
        raise ValueError(f"{prefix} 商品代碼不符")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    return frame.loc[frame.date <= END].copy()


def third_wednesday(month):
    first = pd.Timestamp(year=int(month[:4]), month=int(month[4:]), day=1)
    return first + pd.Timedelta(days=14 + (2 - first.weekday()) % 7)


def contracts(tx):
    """以日曆及前日量決定今日交易合約，再查該合約的成交價。"""
    monthly = tx.contract_date.astype(str).str.fullmatch(r"[0-9]{6}")
    day = tx.loc[monthly & tx.trading_session.eq("position") & (tx.date <= END)].copy()
    day["contract_date"] = day.contract_date.astype(str)
    if day.duplicated(["date", "contract_date"]).any():
        raise ValueError("日盤同一合約同日有多筆，請先核對資料")
    quotes = day.set_index(["date", "contract_date"])[["open", "close", "volume"]]
    quotes = quotes.apply(pd.to_numeric, errors="coerce").unstack().sort_index()
    opens, closes, volumes = quotes["open"], quotes["close"], quotes["volume"]
    dates = quotes.index
    expiry = {symbol: third_wednesday(symbol) for symbol in volumes.columns}
    legs = []
    for previous, today, tomorrow in zip(dates, dates[1:], dates[2:]):
        volume = volumes.loc[previous].dropna()
        eligible = [k for k, v in volume.items() if v > 0 and expiry[k] > tomorrow]
        if not eligible:
            raise ValueError(f"{today.date()} 無可選的前日合約")
        chosen = min(eligible, key=lambda k: (-volume[k], k))
        entry = opens.at[today, chosen]
        exit_price = opens.at[tomorrow, chosen]
        previous_close = closes.at[previous, chosen]
        close = closes.at[today, chosen]
        prices = np.array([entry, exit_price, previous_close, close])
        if not np.isfinite(prices).all() or prices.min() <= 0:
            raise ValueError(f"{today.date()} {chosen} 報價無效，不能用明日報價回頭換標的")
        legs.append((today, chosen, close / previous_close, exit_price / entry - 1))
    frame = pd.DataFrame(legs, columns=["date", "symbol", "factor", "gross"]).set_index("date")
    if frame.empty:
        raise ValueError("大台日盤不足三個交易日")
    frame["price"] = frame.factor.cumprod()
    return frame


def retail_signal(mtx, institutions):
    """先加總未平倉量，再取比值。分母納入所有日盤非價差合約。"""
    spread = mtx.contract_date.astype(str).str.contains("/", regex=False)
    daily = mtx.loc[mtx.trading_session.eq("position") & ~spread & (mtx.date <= END)].copy()
    if daily.duplicated(["date", "contract_date"]).any():
        raise ValueError("小台日盤有重複合約")
    daily["open_interest"] = pd.to_numeric(daily["open_interest"])
    if daily.open_interest.isna().any() or daily.open_interest.lt(0).any():
        raise ValueError("小台日盤未平倉量缺漏或為負")
    denominator = daily.groupby("date").open_interest.sum(min_count=1)
    institutions = institutions.loc[institutions.date <= END].copy()
    if "institutional_investors" in institutions.columns:
        if institutions.duplicated(["date", "institutional_investors"]).any():
            raise ValueError("同日法人類別重複")
        if not institutions.groupby("date").institutional_investors.nunique().eq(3).all():
            raise ValueError("三大法人有缺漏")
    net = pd.to_numeric(institutions.short_open_interest_balance_volume) - pd.to_numeric(
        institutions.long_open_interest_balance_volume
    )
    if net.isna().any():
        raise ValueError("缺少法人的多空未平倉量")
    numerator = net.groupby(institutions.date).sum(min_count=1)
    ratio = numerator.div(denominator.where(denominator > 0)).dropna().sort_index()
    window = ratio.rolling(20, min_periods=20)
    z = (ratio - window.mean()) / window.std(ddof=1).replace(0, np.nan)
    return -np.sign(z.dropna())


def transactions(legs, position):
    """position 已是當日開盤目標。換月時舊、新兩腿各算一次。"""
    if not position.index.equals(legs.index) or position.isna().any():
        raise ValueError("每日目標部位必須完整對齊交易日")
    previous = position.shift(fill_value=0.0)
    switch = legs.symbol.ne(legs.symbol.shift())
    sides = (position - previous).abs().where(~switch, position.abs() + previous.abs())
    return pd.DataFrame({"gross": position * legs.gross, "sides": sides})


def futures_report(legs, signals, start, delay=1):
    first = signals.first_valid_index()
    if first is None:
        raise ValueError("沒有有效訊號")
    aligned = signals.reindex(legs.index)
    missing = (aligned.index >= first) & aligned.isna()
    if missing.any():
        examples = [str(d.date()) for d in aligned.index[missing][:5]]
        raise ValueError(f"缺 {int(missing.sum())} 天訊號，請核對來源，例 {examples}")
    pos = aligned.shift(delay).fillna(0.0)
    data = transactions(legs, pos).loc[start:END]
    net = data.gross - data.sides * FEE
    doubled = data.gross - data.sides * (2 * FEE)
    return {
        "base": score(net, 252),
        "double": score(doubled, 252),
        "learn": score(net.loc[:"2022"], 252),
        "check": score(net.loc["2023":"2024"], 252),
        "learn_double": score(doubled.loc[:"2022"], 252),
        "check_double": score(doubled.loc["2023":"2024"], 252),
        "sides": int(data.sides.sum()),
        "two_side_days": int(data.sides.eq(2).sum()),
        "annual_cost": float(data.sides.mean() * FEE * 252),
    }


def tx_report(legs):
    moving_average = legs.price.rolling(60).mean()
    trend = (legs.price > moving_average).astype(float)
    hold = pd.Series(1.0, index=legs.index)
    changes = legs.symbol.ne(legs.symbol.shift()).loc["1999":END]
    return {
        "rolls_per_year": changes.groupby(changes.index.year).sum().to_dict(),
        "TX_MA60": futures_report(legs, trend, "1999-01-01"),
        "TX_hold": futures_report(legs, hold, "1999-01-01"),
    }


def mtx_report(legs, mtx, institutions):
    signal = retail_signal(mtx, institutions)
    if signal.empty:
        raise ValueError("小台無有效的 20 日訊號")
    start = max(signal.index.min(), pd.Timestamp("2018-07-01"))
    return {
        "MTX_contrarian": futures_report(legs, signal, start),
        "MTX_one_more_day": futures_report(legs, signal, start, delay=2),
        "TX_hold_same_period": futures_report(legs, pd.Series(1.0, index=legs.index), start),
    }


def combine(markets, first_day, last_day=END, *, settled_only=False):
    """輸入 {市場: [通過策略的每日簡單報酬, ...]}，每天以前 60 日配置。"""
    calendar = pd.date_range(first_day, min(pd.Timestamp(last_day), END), freq="D")
    daily, trading = {}, {}
    for name, series_list in markets.items():
        if name in {"幣", "幣套利"}:
            continue
        if not series_list:
            raise ValueError(f"{name} 沒有策略")
        histories = pd.concat(series_list, axis=1)
        if not isinstance(histories.index, pd.DatetimeIndex) or not histories.index.is_unique:
            raise ValueError(f"{name} 請提供一日一筆的報酬")
        panel = histories.reindex(calendar)
        trading[name] = panel.notna().any(axis=1)
        daily[name] = panel.fillna(0.0).mean(axis=1)
    if len(daily) != 5 or len(calendar) <= 61:
        raise ValueError("需要五個市場和超過 61 個日曆日")
    matrix = pd.DataFrame(daily)
    prior = matrix.shift(1).rolling(60).std(ddof=1) * math.sqrt(365)
    if settled_only:
        # d 開盤到下一個開盤的報酬，在下一開盤前尚未知。
        # 只准使用截至昨天已成交的行情。遇休市，以最近交易日回推。
        # 這裡假設原序列只在交易日有值，已補零的日曆資料不適用。
        prior = prior.where(pd.DataFrame(trading)).ffill().shift(1)
    inverse = 1 / prior.clip(lower=0.05)
    weights = inverse.div(inverse.sum(axis=1), axis=0).iloc[61:]
    if settled_only:
        # 初期若遇假日，必須等五個市場各有一個完整窗口。
        complete = weights.notna().all(axis=1)
        if not complete.any():
            raise ValueError("資料不足以估計延遲一個交易日的權重")
        weights = weights.loc[complete.idxmax():]
    if not np.isfinite(weights).all().all() or not np.allclose(weights.sum(axis=1), 1):
        raise ValueError("缺少可用的市場權重")
    returns = (matrix.loc[weights.index] * weights).sum(axis=1)
    return returns, weights


def portfolio_report(markets, start):
    returns, weights = combine(markets, start)
    delayed, delayed_weights = combine(markets, start, settled_only=True)
    common = returns.loc[delayed.index]
    early, early_weights = combine(markets, start, "2022-12-31")
    pd.testing.assert_series_equal(early, returns.loc[:"2022"])
    pd.testing.assert_frame_equal(early_weights, weights.loc[:"2022"])
    delta = (delayed_weights - weights.loc[delayed.index]).abs()
    return {
        "five_markets": score(returns, 365),
        "members": {name: len(markets[name]) for name in weights},
        "mean_weights": weights.mean().to_dict(),
        "base_common": score(common, 365),
        "settled_only": score(delayed, 365),
        "max_weight_change": float(delta.max().max()),
        "mean_reallocation": float(delta.sum(axis=1).mean() / 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["tx", "mtx", "portfolio"])
    parser.add_argument("--data", type=Path, default=os.environ.get("DDQT_DATA"))
    parser.add_argument("--start", help="題三配置起日 YYYY-MM-DD")
    args = parser.parse_args()
    if args.data is None:
        parser.error("請指定 --data 或 DDQT_DATA")
    if args.part == "portfolio":
        if not args.start:
            parser.error("題三請明示 --start")
        # 只讀自己在本機執行 final.py 產生的可信任檔案。
        groups = pd.read_pickle(args.data / "sleeves.pkl")
        result = portfolio_report(groups, args.start)
    else:
        legs = contracts(load_finmind(args.data, "TaiwanFuturesDaily_data_id_TX"))
        if args.part == "tx":
            result = tx_report(legs)
        else:
            mtx = load_finmind(args.data, "TaiwanFuturesDaily_data_id_MTX")
            firms = load_finmind(args.data, "TaiwanFuturesInstitutionalInvestors_data_id_MTX")
            result = mtx_report(legs, mtx, firms)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

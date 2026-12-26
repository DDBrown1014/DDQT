"""檢查 2020–2024 BTC/ETH 的資金費時間戳。需要 pyarrow。"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from public_inputs import check_archive, verified


DATA = "PietroC21/Crypto-PerpetualFutures/a07294730ca656b14771ecd46701b2dc69e8df30/data"
ARCHIVE_SHA256 = "2f61662c367c4a8e2035c290e3473b03615865ea2328b8f03a5f041f22192cfa"
RATES = {
    "BTC": "068bc0faa64581ee200c1cb1c5cb809f55d74af7698576f039690541bdd70774",
    "ETH": "a34b7e63a3ed182eddfa40706bd79654e23c379dfd3bcc9f1e867fe3234d97e2",
}
PRICES = {
    "BTC": "26aad8b1b93d7ffcd6dd6c7f37ad280a65b5a119b6893567c681c76cf325ce18",
    "ETH": "68bc34564e4241f8054c26f910808ce313300e71077305ef7f4a361864ad0604",
}


def rates(cache, coin):
    source = (f"{DATA}/raw/binance/funding_rates/{coin}USDT.parquet", RATES[coin])
    raw = pd.read_parquet(BytesIO(verified(source, cache))).funding_rate.sort_index()
    series = raw.loc["2020":"2024"]
    grid = pd.date_range("2020-01-01", "2024-12-31 16:00", freq="8h", tz="UTC")
    if not series.index.round("8h").equals(grid.as_unit(series.index.unit)) or series.isna().any():
        raise ValueError("資金費時點不完整")
    return series


def cross_check(archive, coin, raw):
    parts = []
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".parquet"):
                continue
            if f"/raw/binance/perp/{coin}USDT/funding/" in entry.name and "/year=2025/" not in entry.name:
                parts.append(pd.read_parquet(BytesIO(tar.extractfile(entry).read())))
    reference = pd.concat(parts).sort_values("timestamp").set_index("timestamp")
    if not reference.source.eq("archive_monthly").all():
        raise ValueError("第二份資料含非月檔來源")
    rounded = raw.copy()
    rounded.index = raw.index.round("8h").as_unit(reference.index.unit)
    pd.testing.assert_series_equal(
        rounded, reference.funding_rate, check_names=False, check_dtype=False, check_exact=True
    )


def diagnose(raw):
    # 資金費屬於 (當日 00:00, 次日 00:00]。比較資料戳與名義結算時間。
    printed = (raw.index - pd.Timedelta(milliseconds=1)).normalize()
    nominal = (raw.index.round("8h") - pd.Timedelta(milliseconds=1)).normalize()
    days = pd.date_range("2020-01-01", "2024-12-30", tz="UTC")
    counts = raw.groupby(printed).size().reindex(days)
    delta = (raw.groupby(printed).sum() - raw.groupby(nominal).sum()).reindex(days)
    return {
        "records": len(raw),
        "latest_delay_ms": round((raw.index - raw.index.round("8h")).max().total_seconds() * 1000),
        "different_date": int((printed != nominal).sum()),
        "days_by_settlement_count": counts.value_counts().sort_index().to_dict(),
        "different_daily_total": int((delta.abs() > 1e-12).sum()),
        "max_abs_bp": float(delta.abs().max() * 10000),
    }


def load_prices(cache, coin):
    source = (f"{DATA}/{coin}/binance_{coin}_2020-01-01_2026-03-06.parquet", PRICES[coin])
    hourly = pd.read_parquet(BytesIO(verified(source, cache))).set_index("timestamp")
    hourly = hourly.loc["2020":"2024"]
    calendar = pd.date_range("2020-01-01", "2024-12-31 23:00", freq="h")
    if not hourly.index.equals(calendar.as_unit(hourly.index.unit)):
        raise ValueError("永續合約小時資料有缺漏")
    perp = hourly.resample("D").agg(
        o=("open_perp_binance", "first"), h=("high_perp_binance", "max"),
        l=("low_perp_binance", "min"), c=("close_perp_binance", "last"),
    )
    spot = hourly.loc[hourly.index.hour == 0, "open_spot_binance"]
    if not np.isfinite(perp).all().all() or spot.isna().any():
        raise ValueError("日線資料不完整")
    return perp, spot


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--archive", type=Path, help="可另提供 Backtest f40c579 的 tar.gz 核對")
    args = parser.parse_args()
    if args.archive:
        check_archive(args.archive, ARCHIVE_SHA256)
    for symbol in RATES:
        series = rates(args.cache, symbol)
        if args.archive:
            cross_check(args.archive, symbol, series)
        print(symbol, json.dumps(diagnose(series), indent=2))

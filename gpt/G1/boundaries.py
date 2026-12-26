"""題一的暖機及同換月大盤診斷。規格見 7d5baaa，僅列差異，不挑版本。"""
import argparse
import json
from pathlib import Path

import pandas as pd

from factors import fit
from recompute import FEE, contracts, load_finmind, score, transactions


def diagnose(legs):
    # 兩組使用相同開盤到開盤的損益、進出日期和換月合約。
    def book(pos):
        trade = transactions(legs, pos)
        return (trade.gross - FEE * trade.sides).loc["1999":]

    hold = book(pd.Series(1.0, index=legs.index))
    trend = legs.price.gt(legs.price.rolling(60).mean()).astype(float)
    warm = book(trend.shift(fill_value=0))
    cold_prices = legs.loc["1999":].price
    cold_trend = cold_prices.gt(cold_prices.rolling(60).mean()).astype(float)
    cold = book(cold_trend.reindex(legs.index, fill_value=0).shift(fill_value=0))
    differing = warm.index[warm.ne(cold)]
    check = legs.loc["2023":]
    if check.exit_date.max() > pd.Timestamp("2024-12-31"):
        raise ValueError("出場跨過驗證段")
    return {
        "warmup_rows": int((legs.index < "1999-01-01").sum()),
        "with_warmup": score(warm, 252),
        "no_pre_1999_warmup": score(cold, 252),
        "different_days": len(differing),
        "last_difference": str(differing.max().date()) if len(differing) else None,
        "validation_vs_hold": fit(warm.loc[check.index], hold.loc[check.index], 252),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    tx = contracts(load_finmind(args.data, "TaiwanFuturesDaily_data_id_TX"))
    print(json.dumps(diagnose(tx), ensure_ascii=False, indent=2, allow_nan=False))

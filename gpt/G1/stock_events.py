"""查核未還原價格會出現多大的機械落差。這些快照不是原研究股票池。"""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from factors import PRICE_REPO
from public_inputs import verified


EVENTS = (
    PRICE_REPO + "market/exdiv.csv",
    "75a96f6b166e116c9a83256efc1899321d564182f62b8ee2074d51dc5bce6d36",
)
REFERENCE = (
    "b04703088/TaiwanStkInf/9c2e103580c0d5f1e2b4d7192a8e13320d577dcb/data/adjust/events.csv",
    "616b474a27aa47a106ba0225164bf214a5281c4761da02f9fc98b9f001f7349f",
)
OPENINGS = {
    "2022-06-27": "f2e7e9b2187f0f890ff5ac008c84f9babc8aa2aa212c8e1fda87cc3fee1bed19",
    "2023-06-30": "56adbe79c8d06ed638dc98fa359359ddc06e577b3e3a7fd16992a9f6453fb272",
    "2024-03-28": "fab4b714441ce76366860f545b8d08c399a2794550596d3a6bff43eab573e77c",
}


def compare(cache):
    def sample(source):
        rows = pd.read_csv(BytesIO(verified(source, cache)), dtype={"code": str})
        return rows[rows.date.between("2022-01-01", "2024-12-31")
                    & rows.code.str.fullmatch("[1-9][0-9]{3}")]

    a, b = sample(EVENTS), sample(REFERENCE)
    b = b.loc[b.kind.isin(["除息", "除權", "除權息"])]
    both = a.merge(b, how="outer", on=["date", "code"], validate="one_to_one")
    if not ((both.before == both.prev_close) & (both.ref == both.ref_price)
            & ("除" + both.type == both.kind)).all():
        raise ValueError("前收、參考價或事件類型不合，請先核對快照")
    cash = both.loc[both.type.eq("息")].copy()
    cash["adjustment"] = 1 - cash.ref / cash.before
    print("匹配事件", len(both), "純除息", len(cash),
          "參考價調降中位數", cash.adjustment.median(),
          "至少 10%", cash.adjustment.ge(0.10).sum())

    # 各年按除息參考價調整比例取最大一例，只測價格欄位，不跑策略。
    examples = cash.loc[cash.groupby(cash.date.str[:4]).adjustment.idxmax()]
    for event in examples.itertuples():
        path = PRICE_REPO + f"ohlcv/{event.date[:4]}/{event.date}.json.gz"
        day = json.loads(gzip.decompress(verified((path, OPENINGS[event.date]), cache)))
        opening = day[event.market.lower()][event.code][0]
        if day["date"] != event.date or not np.isfinite(opening) or opening <= 0:
            raise ValueError("無有效開盤價")
        print(event.date, "開盤對未調整前收", opening / event.before - 1,
              "開盤對除息參考價", opening / event.ref - 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    compare(parser.parse_args().cache)

"""驗證本次查到的歷史快照，建立 G1 的本機輸入。請在專案外使用空資料夾。"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tarfile
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

from recompute import END, FEE, contracts, load_finmind, mtx_report, retail_signal, score, transactions


TX = (
    "coollin-sudo/testback/dfc7f086f72e10676ff367bb9346f58b4551e068/data/tx_raw.json",
    "d35630c3c7e2b864b382739bd3bc80d61b331000fbc286cf3f7d5590ec71414d",
)
TX_REFERENCE = (
    "ChiJiun/tx-flow-trend-backtest/3d76eabb504695cfef5b74f84c52938c521d48e6/input/all_contracts.csv",
    "0227209ace6f044e143e0d7dd369f9927d801d5fc0125e30b6b3a3640a361d43",
)
MTX_FIRMS = (
    "Russell-Shean/tsmc-stock-data/f0eedebe29721b6019949b7e7a5ba49e45e86880/"
    "data/tsmc/taiwan_futures_institutional_investors.csv",
    "ae67b3e85de7d9e0a0e865678be7c4b45983700f289c2cc33b385804f9f3e60b",
)
MTX_TOTALS_2024 = (
    "b04703088/TaiwanStkInf/9c2e103580c0d5f1e2b4d7192a8e13320d577dcb/data/futures/mini.csv",
    "461dcf2305b905bd408d2636e7a52f1509c89f2947baadaca826d38b41113aa7",
)
MONTHLY_SHA256 = "e32895b667784480eaff484731e174ae25fbf82456f31477b519a9442251450f"


def check_archive(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError("壓縮檔與本次檢查的快照不同")


def verified(source, cache):
    path, expected = source
    local = cache / path
    if local.exists():
        data = local.read_bytes()
    else:
        for attempt in range(3):
            try:
                with urlopen("https://raw.githubusercontent.com/" + path, timeout=90) as response:
                    data = response.read()
                break
            except HTTPError as exc:
                if exc.code != 503 or attempt == 2 or exc.headers.get("Retry-After") not in (None, "0"):
                    raise
                sleep(2 ** attempt)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path} 內容和審查時不同，停止使用")
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        with local.open("xb") as output:
            output.write(data)
    return data


def check_tx(tx, reference):
    monthly = tx.contract_date.str.fullmatch(r"\d{6}")
    day = tx.loc[monthly & tx.trading_session.eq("position")].copy()
    day["contract"] = "TX" + day.contract_date
    overlap = reference.loc[reference.date <= str(END.date())]
    if overlap.empty:
        raise ValueError("沒有可比的大台行情")
    sample = day.loc[day.date.between(overlap.date.min(), overlap.date.max())]
    both = overlap.merge(sample, how="outer", on=["date", "contract"],
                         validate="one_to_one", indicator=True)
    if not both._merge.eq("both").all():
        raise ValueError("交叉核對發現交易日或合約缺漏")
    missing = both.open_x.isna() & both.close_x.isna()
    zero_volume = both.volume.eq(0) & both.open_y.eq(0) & both.close_y.eq(0)
    matched = both.open_x.eq(both.open_y) & both.close_x.eq(both.close_y)
    if not (matched | (missing & zero_volume)).all():
        raise ValueError("交叉核對發現開收盤差異，請先逐筆檢查")
    print("TX 日盤交易日", day.date.nunique(), "交集", overlap.date.min(), overlap.date.max(),
          overlap.date.nunique(), "日，交叉核對", len(both),
          "開收一致", matched.sum(), "缺報價且零成交", missing.sum())


def save_json(folder, name, rows):
    body = json.dumps({"data": rows}, ensure_ascii=False, allow_nan=False)
    target = folder / (name + ".json")
    if target.exists() and target.read_text(encoding="utf-8") == body:
        return
    with target.open("x", encoding="utf-8") as output:
        output.write(body)


def check_monthly_only(root, archive):
    # 這個公開來源只收月契約。獨立列出誤差，不能存成題二的完整輸入。
    check_archive(archive, MONTHLY_SHA256)
    monthly = []
    with tarfile.open(archive, mode="r|gz") as source:
        for file in source:
            if not file.isfile() or not re.search(r"/v1/futures/202[0-4]/[0-9-]+\.json$", file.name):
                continue
            data = json.load(source.extractfile(file))
            for month, record in data["MTX"].items():
                monthly.append((data["date"], month, record["oi"]))
    raw = pd.DataFrame(monthly, columns=["date", "contract_date", "open_interest"])
    raw["date"] = pd.to_datetime(raw.date)
    raw["trading_session"] = "position"
    sums = raw.groupby("date").open_interest.sum()
    if len(sums) != 1216 or len(monthly) != 7296 or raw.open_interest.isna().any():
        raise ValueError("月契約快照筆數不符")
    totals = pd.read_csv(BytesIO(verified(MTX_TOTALS_2024, root / "public")), parse_dates=["date"])
    totals = totals.loc[totals["product"].eq("MTX") & (totals.date <= END)].copy()
    totals = totals.rename(columns={"oi_all": "open_interest"})
    totals["trading_session"] = "position"
    totals["contract_date"] = "全部非價差合約合計"
    diff = totals.set_index("date").open_interest - sums.loc["2024"]
    if diff.isna().any() or len(diff) != 242:
        raise ValueError("2024 年交易日不一致")
    print("全合約減月契約，非零日數、最小值、最大值", diff.ne(0).sum(), diff.min(), diff.max())
    firms = load_finmind(root, "TaiwanFuturesInstitutionalInvestors_data_id_MTX")
    all_signal = retail_signal(totals, firms)
    monthly_signal = retail_signal(raw, firms).loc[all_signal.index]
    print("2024 年訊號方向不同", monthly_signal.ne(all_signal).sum(), "/", len(all_signal))
    legs = contracts(load_finmind(root, "TaiwanFuturesDaily_data_id_TX"))
    for label, signal in [("2024 全合約", all_signal), ("2024 只用月契約", monthly_signal)]:
        target = signal.reindex(legs.index).shift(1).fillna(0.0)
        book = transactions(legs, target).loc[all_signal.index[0]:]
        for multiplier in (1, 2):
            net = book.gross - FEE * multiplier * book.sides
            print(label, multiplier, "倍成本", score(net, 252), "單邊次數", int(book.sides.sum()))
    print("僅月契約、僅 2020–2024 的診斷，與完整答案分開")
    print(json.dumps(mtx_report(legs, raw, firms, monthly_subset=True), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--monthly-archive", type=Path, help="額外檢查只算月契約的影響")
    args = parser.parse_args()
    root = args.destination.resolve()
    if root.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("原始資料請放在專案外")
    cache, folder = root / "public", root / "finmind"
    folder.mkdir(parents=True, exist_ok=True)
    payload = json.loads(verified(TX, cache))
    rows = [row for row in payload["data"] if row["date"] <= str(END.date())]
    if payload["status"] != 200 or {row["futures_id"] for row in rows} != {"TX"}:
        raise ValueError("大台原始回應不符")
    check_tx(pd.DataFrame(rows), pd.read_csv(BytesIO(verified(TX_REFERENCE, cache))))
    save_json(folder, "TaiwanFuturesDaily_data_id_TX", rows)

    firms = pd.read_csv(BytesIO(verified(MTX_FIRMS, cache)))
    mtx = firms[(firms.futures_id == "MTX") & (firms.date <= str(END.date()))]
    if not mtx.groupby("date").institutional_investors.nunique().eq(3).all():
        raise ValueError("小台有缺法人類別的日期")
    print("MTX 法人", mtx.date.min(), mtx.date.max(), mtx.date.nunique(), "天", len(mtx), "筆")
    save_json(folder, "TaiwanFuturesInstitutionalInvestors_data_id_MTX", mtx.to_dict("records"))
    if args.monthly_archive:
        check_monthly_only(root, args.monthly_archive)


if __name__ == "__main__":
    main()

"""核對已提交的 CSV 與歷史版本。考試表只讀取已公布結果，核對文件敘述。"""
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import NormalDist
import subprocess

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = "d78da56"
AFTER_ROTATION = "c4e7831"
BEFORE_ROTATION = "f3ece5c"
BEFORE_DELIST = "f16fa93"


def table(name, revision=BASE):
    blob = subprocess.check_output(
        ["git", "show", f"{revision}:results/{name}.csv"], cwd=ROOT
    )
    return pd.read_csv(BytesIO(blob))


def published_pair(name):
    before = table(name if name.startswith("M_") else name + "_before_exam")
    published = table(name + "_exam")
    pd.testing.assert_frame_equal(before, published[before.columns])
    return published


def selection(daily):
    return (
        (daily.學習夏普 > 0.3)
        & (daily.驗證夏普 > 0.5)
        & (daily.驗證夏普 > daily.學習夏普 * 0.5)
        & (daily.學習賺的參數 > 0.6)
        & (daily.驗證賺的參數 > 0.6)
    )


def daily_trials():
    logs = [
        "A_tx_trend", "B_tx_session", "C_tx_contrarian", "D_perp_trend",
        "E_perp_rank", "F_funding", "G_perp_contrarian", "H_tw_factor",
        "H2_tw_small", "I_us_lev", "K_bili_252", "K_bili_365",
    ]
    records = pd.concat([table(name) for name in logs], ignore_index=True)
    if records.duplicated(["family", "name"]).any():
        raise ValueError("家族內有重複名稱")
    return records


def member_lists():
    return json.loads(subprocess.check_output(
        ["git", "show", f"{BASE}:results/通過名單.json"], cwd=ROOT
    ))


def check_members(groups, *, portfolio=False):
    """驗證原名單中的組別名稱。不把缺席者以零報酬代替。"""
    manifest = member_lists()
    skip = {"幣", "幣套利"} if portfolio else set()
    if set(groups) - skip != set(manifest) - skip:
        raise ValueError("市場與凍結名單不同，請先核對版本和輸入格式")
    for name, expected in manifest.items():
        if name in skip:
            continue
        actual = groups[name]
        if not hasattr(actual, "keys") or set(actual.keys()) != set(expected):
            raise ValueError(f"{name} 組別與凍結名單不同，請先核對版本和名稱")


def count_trials():
    records = daily_trials()
    controls = records.name.str.contains("買了放著|對照")
    print("原始日線明細", len(records), "對照", controls.sum(),
          "其餘", (~controls).sum())
    etfs = records.loc[~controls & records.family.eq("I_us_lev"), "name"]
    print("ETF 依第一個詞分組", etfs.str.split().str[0].value_counts().to_dict())
    print("字串含 QQQ 的列數", etfs.str.contains("QQQ").sum())
    groups = member_lists()
    paper = json.loads(subprocess.check_output(
        ["git", "show", f"{BASE}:紙上交易/名單.json"], cwd=ROOT
    ))
    if paper != {m: g for m, g in groups.items() if m not in {"幣", "幣套利"}}:
        raise ValueError("紙上交易的名單與五市場不同")
    source = table("final_before_exam")
    expected = source.loc[source.通過].set_index(["市場", "策略"]).參數組數.to_dict()
    found = {(m, k): len(labels) for m, group in groups.items()
             for k, (_, labels) in group.items()}
    if expected != found:
        raise ValueError("通過名單與考前表不符")
    counts = Counter((family, label) for group in groups.values()
                     for family, labels in group.values() for label in labels)
    known = set(zip(records.family, records.name))
    if set(counts) - known:
        raise ValueError("通過名單含原始明細沒有的成員")
    for group in groups.values():
        for _, labels in group.values():
            if len(labels) != len(set(labels)):
                raise ValueError("同一組內有重複成員")
    print("通過的參數席次", sum(counts.values()), "非重複", len(counts),
          "多次出現", [key for key, n in counts.items() if n > 1])
    weights = Counter()
    for _, labels in groups["美股"].values():
        for label in labels:
            weights[label.split()[0]] += 1 / len(labels) / len(groups["美股"])
    print("美股各規則在市場內平均後，按 ETF 合計", dict(weights))


def daily_checks():
    daily = table("final_before_exam")
    mask = selection(daily)
    pd.testing.assert_series_equal(mask, daily.通過, check_names=False)
    passed = daily.loc[mask]
    print("組別", len(daily), "加總的參數席次", daily.參數組數.sum(), "考前通過", len(passed))
    print("各市場通過", passed.groupby("市場").size().to_dict())
    # 固定交易且新增成本逐日非負時，負平均不會轉正。
    # 2023–2024 至多 731 筆。原驗證 SR <= 0.5 時，樣本 t < 1，
    # 即使新增成本集中在最好的一天，也不能提高到 0.5 以上。
    possible = (daily.學習夏普 >= -0.00005) & (daily.驗證夏普 >= 0.49995)
    print("倍增成本的必要條件，符合但不保證通過", possible.sum(),
          "其中原未通過", daily.loc[possible & ~mask, "策略"].tolist())
    print("表列年化截距為正", (passed.贏過大盤每年 > 0).sum(),
          "中位數", passed.贏過大盤每年.median())
    print("表列正截距 t > 1.96")
    print(passed.loc[passed.t值 > 1.96, ["市場", "策略", "贏過大盤每年", "t值"]].to_string(index=False))
    normal = NormalDist()
    for n in [len(daily), daily.參數組數.sum()]:
        critical = normal.inv_cdf(1 - 0.05 / (2 * n))
        print("雙尾常態 Bonferroni 參考", n, "臨界值", round(critical, 4),
              "通過且超過正門檻", passed.loc[passed.t值 > critical, "策略"].tolist())
    n = int(daily.參數組數.sum())
    print("全虛無假設下，單次雙尾 5% 的預期假陽性", n * 0.05, "其中正尾", n * 0.025,
          "獨立時至少一次", 1 - 0.95 ** n)
    print("獨立標準常態單尾最大值的中位數", normal.inv_cdf(0.5 ** (1 / n)))
    print("學習或驗證夏普 > 2",
          daily.loc[daily[["學習夏普", "驗證夏普"]].max(axis=1) > 2, "策略"].tolist())
    # 固定考前名單後只查已公布的樣本外統計。
    extended = published_pair("final").loc[mask]
    rank_corr = extended.驗證夏普.rank().corr(extended.考試夏普.rank())
    print("驗證、考試夏普等級相關", round(rank_corr, 6),
          "考試夏普仍正", (extended.考試夏普 > 0).sum())
    print("考試月均高於表列對照", (extended.考試每月 > extended.考試買了放著每月).sum())
    print("美股 ETF 月均贏過各自持有數", (
        extended.loc[extended.市場 == "美股", "考試每月"]
        > extended.loc[extended.市場 == "美股", "考試買了放著每月"]
    ).sum())


def historical_changes():
    old = table("final_before_exam", BEFORE_DELIST).set_index(["市場", "策略"])
    new = table("final_before_exam", BEFORE_ROTATION).set_index(["市場", "策略"])
    pd.testing.assert_index_equal(old.index, new.index)
    print("補資料後通過狀態改變", (old.通過 != new.通過).sum())
    for column in ["學習夏普", "驗證夏普", "驗證每月", "驗證最深跌"]:
        diff = (new[column] - old[column]).abs()
        print(column, "變動組數", diff.ne(0).sum(), "最大絕對差", round(diff.max(), 6),
              diff.idxmax())
    columns = ["考前每月", "考前夏普", "考前最深跌"]
    for version in [BEFORE_DELIST, BEFORE_ROTATION, AFTER_ROTATION, BASE]:
        portfolio = table("portfolio_before_exam", version)
        five = portfolio.loc[portfolio.組合.str.startswith("不含") & portfolio.槓桿.eq(1)]
        print(version, "五市場 1 倍", five[columns].to_dict("records"))
    for previous, current in [(BEFORE_ROTATION, AFTER_ROTATION), (AFTER_ROTATION, BASE)]:
        left = table("final_exam", previous).set_index(["市場", "策略"])
        right = table("final_exam", current).set_index(["市場", "策略"])
        changes = right.compare(left)
        print(previous, "→", current, "改動組數", len(changes),
              "通過變化", (left.通過 != right.通過).sum(),
              "最大考試夏普絕對差", (right.考試夏普 - left.考試夏普).abs().max(),
              "組合表相同", table("portfolio_exam", previous).equals(table("portfolio_exam", current)))


def intraday_checks():
    for tf in ["15min", "1h", "4h"]:
        rows = published_pair("M_" + tf)
        gate = (selection(rows) & (rows.學習淨bp > 0)
                & (rows.驗證淨bp > 0) & (rows.驗證筆數 >= 100))
        pd.testing.assert_series_equal(gate, rows.通過, check_names=False)
        print(tf, "組數", len(rows), "各市場", rows.groupby("市場").size().to_dict(),
              "驗證毛 bp 正數", (rows.驗證毛bp > 0).sum(), "考前通過", rows.通過.sum())
        print("考前通過者的已公布結果")
        print(rows.loc[rows.通過, ["市場", "策略", "考試淨bp", "考試每筆R", "考試夏普"]].to_string(index=False))
        positive = {}
        for unit in ["淨bp", "每筆R", "夏普"]:
            cols = [stage + unit for stage in ["學習", "驗證", "考試"]]
            positive[unit] = rows[cols].gt(0).all(axis=1)
            print("三段皆正", unit, positive[unit].sum())
        print("淨 bp 和每筆 R 都三段正", (positive["淨bp"] & positive["每筆R"]).sum())
        if tf == "15min":
            print(rows.loc[positive["淨bp"], ["市場", "策略", "學習筆數", "驗證筆數", "考試筆數",
                                            "驗證每筆R"]].to_string(index=False))
            print("等權平均淨 bp", rows[["學習淨bp", "驗證淨bp", "考試淨bp"]].mean().round(4).to_dict())
            friction = rows.驗證毛bp - rows.驗證淨bp
            print("驗證每組平均來回成本 bp", friction.groupby(rows.市場).agg(["min", "max"]))
        if tf == "4h":
            candidates = ["纏論 第三類買點", "MACD 交叉＋200 均線", "突破 20 根高點"]
            mask = rows.市場.eq("黃金") & rows.策略.isin(candidates)
            print(rows.loc[mask, ["策略", "驗證筆數", "學習夏普", "驗證夏普", "考試夏普"]].to_string(index=False))
        gold = rows.loc[rows.市場.eq("黃金")]
        print("核對文件所列黃金事後最大月 R", gold.考試每月R.max())
    check = table("M_goldcheck")
    print(check.loc[check.策略.eq("斐波那契 回撤0.5"), ["資料", "淨bp", "夏普"]].to_string(index=False))


def doc_checks():
    h3 = published_pair("H3")
    print("H3 考前通過", h3.通過.sum(), "考試截距為正", (h3.考試每年贏對照 > 0).sum(),
          "考試截距 t 最大", h3.考試t值.max(), "考試月均勝對照",
          (h3.考試每月 > h3.loc[h3.策略.eq("對照"), "考試每月"].item()).sum())
    paper = table("paper_replay")
    print(paper[["帳戶", "夏普", "每月差多少", "差超過半趴的月份", "每日相關"]].to_string(index=False))
    portfolio = published_pair("portfolio")
    print(portfolio[["組合", "槓桿", "考前每月", "考前夏普", "考前最深跌", "考試每月", "考試夏普",
                     "考試最深跌", "考試最慘月", "考試賺錢的月份", "模擬跌掉八成機率"]].to_string(index=False))
    print("固定複利月息 10% 的年報酬", 1.1 ** 12 - 1,
          "連續擴散模型所需夏普", math.sqrt(24 * math.log(1.1)))
    print("37,500 點、每點 10 元、保證金 30,000 元的名目倍數", 37500 * 10 / 30000)
    # 獨立、每筆勝率 45%，尚未出現連敗八筆時，按目前連敗長度分配機率。
    states = [1.0] + [0.0] * 7
    for _ in range(100):
        states = [0.45 * sum(states)] + [0.55 * s for s in states[:-1]]
    print("一百筆中至少連敗八次", 1 - sum(states), "連敗八筆損失", [1 - (1 - f) ** 8 for f in (0.04, 0.08)])


if __name__ == "__main__":
    count_trials()
    daily_checks()
    historical_changes()
    intraday_checks()
    doc_checks()

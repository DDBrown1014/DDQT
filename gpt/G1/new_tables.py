"""核對 812e383 的文件 07、08 與已公布彙總表。只核表，不重跑交易。"""
from itertools import product

import pandas as pd

if __package__:
    from .audit_tables import table
else:
    from audit_tables import table


REVISION = "812e383"
KEY = ["市場", "策略", "槓桿"]
US = ["SPY", "QQQ", "GLD", "TQQQ", "SOXL"]
COINS = ["BTC", "ETH", "SOL"]


def keyed(rows, keys):
    indexed = rows.set_index(keys)
    if not indexed.index.is_unique:
        raise ValueError(f"彙總鍵重複 {keys}")
    return indexed


def expected_parameters():
    """按研究規則修改紀錄 7 展開，檢查有無少列、重複或替換參數。"""
    for market in COINS + ["黃金", "歐元"] + US:
        if market in COINS:
            widths, gaps = (0.1, 0.2, 0.3), (0.005, 0.01, 0.02)
        elif market == "黃金":
            widths, gaps = (0.03, 0.05, 0.1), (0.002, 0.005, 0.01)
        elif market == "歐元":
            widths, gaps = (0.015, 0.03, 0.05), (0.001, 0.0025, 0.005)
        else:
            widths, gaps = (0.2, 0.3, 0.5), (0.02, 0.03, 0.05)
        sides = ["做多"] if market in US else ["做多", "中性", "做空"]
        levels = [1] if market in US else [1, 3, 5, 10]
        for side, exit_rule in product(sides, ["不停損", "停損重開"]):
            for lev, width, gap in product(levels, widths, gaps):
                yield market, f"網格 {side} {exit_rule}", lev, width, gap
        for lev, multiple, gap in product([1] if market in US else [1, 3, 10], [1.5, 2], gaps):
            yield market, "馬丁格爾", lev, multiple, gap


def grid_checks():
    groups = table("N_grid", revision=REVISION).filter(regex="^(?!參考)")
    detail = table("N_grid_params", revision=REVISION).drop(columns="爆倉日")
    param_key = KEY + ["範圍或倍數", "間距"]
    observed = pd.MultiIndex.from_frame(detail[param_key]).sort_values()
    expected = pd.MultiIndex.from_tuples(expected_parameters(), names=param_key).sort_values()
    pd.testing.assert_index_equal(observed, expected)
    kind = groups.策略.str.split().str[0]
    print("N 組別與對照", kind.value_counts().to_dict())
    active = keyed(groups.loc[kind.ne("買了放著")], KEY)
    counts = detail.groupby(KEY).agg(參數組數=("策略", "size"), 爆倉組數=("2024前爆倉", "sum"))
    pd.testing.assert_frame_equal(
        counts, active[counts.columns].sort_index(), check_dtype=False
    )
    print("N 明細和彙總逐組相符", len(counts), "組，共", len(detail), "個參數組合")
    print("以下爆倉取原欄 2024前爆倉，成交及停損為原表加總，無分段欄")
    print(detail.groupby(detail.策略.str.split().str[0]).agg(
        參數=("策略", "size"), 爆倉=("2024前爆倉", "sum"),
        成交次數=("成交次數", "sum"), 停損次數=("停損次數", "sum"),
    ).to_string())
    coin_mart = detail.loc[detail.市場.isin(COINS) & detail.策略.eq("馬丁格爾")]
    print("幣市馬丁格爾各倍數爆倉參數")
    print(coin_mart.groupby("槓桿")["2024前爆倉"].agg(["sum", "size"]).to_string())

    # 同一個策略的不同檢查情境只算一組，只對照身分，不取考卷績效。
    passed = active.loc[active.通過].index
    published_checks = table("N_gridcheck", revision=REVISION)
    checks = published_checks[KEY + ["檢查"]]
    covered = pd.MultiIndex.from_frame(checks[KEY].drop_duplicates())
    print("N 首關通過", len(passed), "複查表列數", len(checks), "相異組別", len(covered))
    print("首關通過分市場", passed.get_level_values("市場").value_counts().to_dict())
    print("複查所列", covered.tolist())
    print("首關通過但未逐組列出複查", passed.difference(covered).tolist())
    print("複查未在首關名單", covered.difference(passed).tolist())
    # 只核 07 所述三組舊幣市與黃金三種做法的既有數字，不延伸測試。
    print(published_checks.loc[~published_checks.檢查.str.contains("近一年"),
          ["檢查", *KEY, "夏普", "最深跌", "扣大盤每年", "t值"]].to_string(index=False))

    monthly = ["學習每月", "驗證每月"]
    hold = keyed(groups.loc[kind.eq("買了放著")], "市場")
    print("BTC 一倍做多停損重開及持有，學習每月",
          active.loc[("BTC", "網格 做多 停損重開", 1), "學習每月"], hold.at["BTC", "學習每月"])
    us = groups.loc[kind.eq("網格") & groups.市場.isin(US)].set_index("市場")
    wins = us[monthly].gt(hold.loc[us.index, monthly])
    print("美股網格", len(us), "每月為正", us[monthly].gt(0).sum().to_dict(),
          "每月高於同標的持有", wins.sum().to_dict(),
          "扣大盤每年欄負值", us.扣大盤每年.lt(0).sum(), "無逐年明細")


def annual_checks():
    starts = keyed(table("N_grid_start", revision=REVISION), ["做法", "槓桿"])
    columns = ["30天內爆倉", "一年內", "一年後賺錢", "一年後中位數"]
    # 文件 07 第 16–23 行。對照公開表格顯示的整數百分比，不推估每台開機日。
    published = {
        ("做多 不停損", 1): (0, 0, 57, 25),
        ("做多 不停損", 3): (8, 63, 35, -100),
        ("做多 不停損", 5): (23, 81, 18, -100),
        ("做多 不停損", 10): (49, 96, 4, -100),
        ("做多 停損重開", 3): (0, 0, 39, -38),
        ("中性 不停損", 3): (4, 45, 33, -49),
        ("中性 不停損", 10): (33, 87, 12, -100),
        ("做空 不停損", 3): (26, 93, 6, -100),
    }
    observed = starts.loc[list(published), columns].mul(100).round().astype(int)
    expected = pd.DataFrame(list(published.values()), index=observed.index, columns=columns)
    print("N 年度表", len(starts), "列，各列台數", starts.台數.unique().tolist(),
          "網格利潤全正列數", starts.網格利潤是正的.eq(1).sum())
    months = (2025 - 2020) * 12 + 11
    print("若三幣從 2020/01 至 2025/11 每月皆開機，台數應為", months * len(COINS),
          "。表無逐月明細，無法確定差異原因")
    print("文件 07 八列，整數百分比差異格數", observed.ne(expected).sum().sum())
    print(observed.to_string())
    print("年度表是否有買了放著獨立列", "買了放著" in starts.index.get_level_values("做法"))
    print("十倍停損重開，原表比率")
    print(starts.loc[[(s + " 停損重開", 10) for s in ("做多", "中性", "做空")], columns].to_string())


def trend_checks():
    trend = table("O_trend16", revision=REVISION)
    trend.index = trend.策略.str.strip()
    detail = trend.loc[[f"只做多 {days} 天" for days in (21, 63, 126, 252)]]
    print("O 只做多四列月均為正", detail[["學習每月", "驗證每月"]].gt(0).sum().to_dict())
    columns = ["學習夏普", "驗證夏普", "學習每月", "驗證每月", "學習最深跌", "驗證最深跌", "通過"]
    print(trend.loc[["只做多", "多空都做", "SPY 買了放著"], columns].to_string())
    print("只做多驗證夏普按 CSV 取兩位", f"{trend.at['只做多', '驗證夏普']:.2f}",
          "四個夏普直接平均", round(detail.驗證夏普.mean(), 6))
    print("portfolio_no_tw 考前表")
    print(table("portfolio_no_tw", revision=REVISION)[["組合", "考前每月", "考前夏普", "考前最深跌"]]
          .to_string(index=False))


def stock_checks():
    picks = table("P_us_pick", revision=REVISION)
    groups = picks.loc[picks.名稱.str.fullmatch(r"【.+】平均")]
    detail = picks.loc[picks.名稱.str.strip().str.endswith(("前20", "前50"))]
    comparisons = ["贏平均買_學習", "贏平均買_驗證"]
    print("P 按表列家族平均", len(groups), "組，通過", groups.通過.eq(True).sum(), "組")
    print(groups[["名稱", "學習夏普", "驗證夏普", *comparisons, "學習最深跌", "扣SPY每年",
                  "學術資料也贏", "通過"]].to_string(index=False))
    wins = detail[comparisons].gt(0)
    print("個別參數", len(detail), "月均高於對照", wins.sum().to_dict(),
          "兩段皆高", wins.all(axis=1).sum(), "通過欄有填", detail.通過.notna().sum())
    print(detail.loc[wins.all(axis=1), ["名稱", *comparisons, "扣SPY每年", "t_SPY"]].to_string(index=False))

    french = keyed(table("P_french", revision=REVISION), ["期間", "因子"])
    fields = ["每月多賺", "差的t值", "扣大盤每年", "t值"]
    learn, valid = (french.loc[period, fields] for period in ("1994–2022", "2023–2024"))
    print("P 學術因子，月差與年化截距的 t 值分列")
    print(learn.join(valid, lsuffix="_學習", rsuffix="_驗證", validate="one_to_one").to_string())
    both = learn.每月多賺.gt(0) & valid.每月多賺.gt(0)
    print("兩段月差為正", learn.index[both].tolist(), "其中學習截距 t > 2",
          learn.index[both & learn.t值.gt(2)].tolist(), "其中學習月差 t > 2",
          learn.index[both & learn.差的t值.gt(2)].tolist())
    print("動能 1964–1993", french.loc[("1964–1993", "動能"), fields].to_dict())
    etf = table("P_etf", revision=REVISION)
    print("P ETF", len(etf), "截距 t 範圍", etf.t值.min(), etf.t值.max(), "絕對值最大", etf.t值.abs().max(),
          "月均高於同期 SPY", etf.loc[etf.每月 > etf.同期SPY, "ETF"].tolist())
    print(etf[["ETF", "開始", "每月", "同期SPY", "扣SPY每年", "t值"]].to_string(index=False))


if __name__ == "__main__":
    grid_checks()
    annual_checks()
    trend_checks()
    stock_checks()

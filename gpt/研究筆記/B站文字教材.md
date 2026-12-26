# B 站量化教材，哪些規則能從文字確認？

2026/12/26 UTC　｜　G2 補充　｜　[課表對照](課表對照.md)　｜　[網格與執行](網格與執行.md)

**同一支網格影片，兩版專案說明給的標的、間距和每單數量全換了。** 可以核對文件連到哪支影片，不能據此指定講者用了哪版設定。

以下只讀 GitHub 公開文字。各 BV 編號照原文列出，影片均看不到，未取得字幕，進場、停損和停利的影片時間點都無法核實。這些材料另列，原課表的觀看進度不變。未執行程式、回測或下單。

## 一、51bitquant 的網格原理

[課程索引第 19–24 行](https://github.com/51bitquant/bitquant/blob/a19e703238a7d4c06240a0aa3d31699ad8a7e68f/README.md#L19-L24)明列網格原理影片 [BV1Jg4y1v7vr](https://www.bilibili.com/video/BV1Jg4y1v7vr/)。[第 104–105 行](https://github.com/51bitquant/bitquant/blob/a19e703238a7d4c06240a0aa3d31699ad8a7e68f/README.md#L104-L105)另列伺服器指令與部署影片 [BV1mK411n7JW](https://www.bilibili.com/video/BV1mK411n7JW/)。不能把部署影片再算成一套策略。

下表兩份舊版網格說明都直接連回同一支原理影片。數字保留設定檔的寫法。日期是文件版本日期，非影片日期。

| 原說明與 BV 連結 | 平台與交易對 | 間距欄位 `gap_percent` | 每單數量 | `max_orders` |
|---|---|---:|---:|---:|
| [2020/11/28 第 7–45 行](https://github.com/51bitquant/binance_grid_trader/blob/2a2d86a36266018fba4964a8a488d387b8f7fd4f/README.md#L7-L45) | 幣安現貨 BTCUSDT | 0.001 | 0.001 BTC | 1 |
| [2021/11/26 第 7–39 行](https://github.com/51bitquant/binance_grid_trader/blob/deb58c1c55963db223f3edc03c68c0a73c642265/README.md#L7-L39) | 幣安現貨 ETHUSDT | 0.005 | 0.01 ETH | 1 |

新版間距欄位值是舊版的五倍。這兩段說明沒有公式。再查[同版網格程式](網格教案程式.md)發現，起始報價分別以買一、賣一為基準，完全成交後改用原委託限價補單。2021 年版把 `max_orders` 寫成單邊掛單筆數上限。即使每邊同時最多掛一單，成交後若繼續補單，庫存仍可一路增加。[適用行情段落](https://github.com/51bitquant/binance_grid_trader/blob/deb58c1c55963db223f3edc03c68c0a73c642265/README.md#L57-L60)偏好高波動的震盪市場，提醒合約有爆倉風險，沒有量化如何事前識別震盪。

**後續版本另算。** 同專案的中文說明另列[合約](https://github.com/51bitquant/binance_grid_trader/blob/97a65982541b93d412b4e6e8a9bc6582509f826a/README-Chinese.md#L91-L111)及[現貨](https://github.com/51bitquant/binance_grid_trader/blob/97a65982541b93d412b4e6e8a9bc6582509f826a/README-Chinese.md#L117-L142)。範例上下界 40,000、30,000，100 格，每格價差 100。另以 BTCUSDT 示範每次 0.01 BTC。每格相對買價的毛幅度在 30,000 處約 0.333%，到 39,900 處約 0.251%。同樣一格，越靠上緣，能承受的百分比費用越少。這份說明沒有標出上述 BV，不能把 100 格填回舊影片。

與 [DDQT 的 N 家族](../../docs/01-研究規則.md#L102-L115)對照，這裡最需要分清的是「價格出界後不再下新單」。原文未交代舊單是否撤掉、持倉是否市價平掉、何時恢復或換中心。槓桿、實際費用、總盈虧與最大回撤也無法由這幾段確認。不能直接歸為出界停損重開，或認定只是原地等待。

## 二、frank-quant 的五分鐘布林帶回歸

[作者分期目錄第 1–16 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/README.md#L1-L16)與 [EP001 單集說明第 1–5 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/EP001_claude-freqtrade-bot/README.md#L1-L5)都指向 [BV1RhNA6jELx](https://www.bilibili.com/video/BV1RhNA6jELx/)。[單集第 19–24 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/EP001_claude-freqtrade-bot/README.md#L19-L24)也連到同資料夾的教學提示詞。這裡有三個階段。

| 文字來源 | 可以確認的內容 | 仍然缺少的資訊 |
|---|---|---|
| [初版練習第 5–11 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/EP001_claude-freqtrade-bot/prompts/claude-code-prompts.md#L5-L11) | 五分鐘，允許清單加入 ETH/USDT，最多同時五筆。觸布林下軌且 RSI 低於 30 才進，回中軌出，固定停損 3% | 觸軌看盤中最低還是收盤，布林和 RSI 的計算期、帶寬倍數 |
| [說明中的成品摘要第 57–60 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/EP001_claude-freqtrade-bot/README.md#L57-L60) | 加上只在 200 期指數移動平均線上方買回檔，仍寫固定停損 | 摘要沒重述停損幅度，也未逐項確認初版參數 |
| [迭代要求第 19–21 行](https://github.com/frank-quant/ai-trading-videos/blob/b1e533ad9596b544d56bcc32bfce2428050eda94/EP001_claude-freqtrade-bot/prompts/claude-code-prompts.md#L19-L21) | 加入依平均真實波幅 ATR 移動的停損，保留其餘邏輯再比較 | ATR 週期、倍數、啟動時點、與固定停損的優先順序，以及可核對的改善幅度 |

不能把三行合成一套聲稱已驗證的影片規則。若要辨認 ATR 的效果，前後兩組要用相同的均線過濾、交易對、成本和成交假設，只換停損。若訊號用完整五分鐘收盤計算，依專案規則，最早下一根開盤才能成交。K 線曾觸下軌也不能證明當時已知道收盤後的 RSI。

## 三、QMT 的價差網格與委託方式

[影片目錄第 9–11 行](https://github.com/yuhanbo758/article-code/blob/4baee17265924e17de885bb7974e4219157a4755/docs/yuhanbolh/QMT策略和yuhanbolh库相关视频.md#L9-L11)及[同作者的條件單筆記第 1–15 行](https://github.com/yuhanbo758/article-code/blob/4baee17265924e17de885bb7974e4219157a4755/财经量化/通达信预警问财轮动网格封单不足和与通达信结合等QMT自动下单以及后续更新.md#L1-L15)都列 [BV17B1iYXEiU](https://www.bilibili.com/video/BV17B1iYXEiU/)，標題含網格等八種條件。這份筆記同時列三支相關影片，只能確認題目對應。[第 22–31 行](https://github.com/yuhanbo758/article-code/blob/4baee17265924e17de885bb7974e4219157a4755/财经量化/通达信预警问财轮动网格封单不足和与通达信结合等QMT自动下单以及后续更新.md#L22-L31)的價差網格僅提到在備註寫價差，沒有上下界、格數、交易方向或出界規則。

有用的是共用委託規則。填非零委託價時用限價，填零且指定「最優五檔」時取對手方前五檔，未成交量撤銷。文件提醒此方式不支援可轉債。委託價填零時，泛稱「沒寫最優五檔就按最新價」的一行，與下方另列本方、對手方最優價的兩種例外重疊，優先順序待核。

**下單數量和成交數量要分開。** 假設想買 1,000 單位，當下五檔合共只剩 600，若簿上數量未變且都能成交，這次只能記 600 單位，其餘 400 撤掉。以全部 1,000 單位計下次賣出，會憑空增加庫存。這是依文件寫的算例，無法確認該影片採用哪種委託。

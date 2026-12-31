"""全部的設定都在這裡。標【人工確認】的，放真錢之前要由本人對照券商和交易所的最新公告再填，不能直接用這裡的值"""
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Strategy:              # 策略參數。改任何一個都算一次新的嘗試，要先寫進 docs/01
    pool: tuple = ('SPY', 'QQQ', 'EFA', 'EEM', '0050.TW')   # 只用整個市場的 ETF，不選個股，避免「倒掉的公司不見了」
    trend: int = 200         # 長期均線天數
    trend_up: int = 20       # 長期均線要比 20 天前高
    n: int = 20              # 短期均線和標準差的天數（回測測 10、20）
    z: float = 1.5           # 低於短期均線幾個標準差才買第一格（回測測 1、1.5、2）
    hold: int = 10           # 最多抱幾個交易日（回測測 10、20）
    atr: int = 20            # 平均真實波動 ATR 的天數
    lots: int = 3            # 最多三格，每格一樣大。不加倍攤平
    step: float = 1.0        # 比上一格再低 1 個 ATR 才補下一格
    stop: float = 4.0        # 第一格成交價往下 4 個 ATR 全部停損
    gap: float = 1.5         # 開盤比前一天收盤再低 1.5 個 ATR 以上，當天不買
    calm: float = .03        # ATR 超過股價 3% 就不開新倉（市場太亂）

@dataclass(frozen=True)
class Risk:
    per_trade: float = .01   # 三格全買滿又停損，最多賠淨值 1%。【人工確認】自己能不能接受
    per_symbol: float = .30  # 單一標的買滿三格，最多占淨值三成
    gross: float = 1.00      # 全部加起來最多 100%，不開槓桿
    dd_half: float = -.10    # 從最高點跌 10%，新倉減半
    dd_stop: float = -.15    # 跌 15%，全部出清並鎖住，要本人解鎖
    day_loss: float = -.03   # 【人工確認】一天賠 3%，當天不再開新倉
    max_orders: int = 12     # 【人工確認】一天最多幾張單，擋住程式失控
    band: float = .05        # 【人工確認】限價離前一天收盤最多 5%，擋住錯價
    stale_days: int = 4      # 最後一筆資料超過幾個日曆日就不下單。連假要由交易日曆判斷

@dataclass(frozen=True)
class Cost:                  # 單邊成本，占成交金額。【人工確認】用自己的手續費折數和實際滑價
    us_buy: float = .0012    # 複委託手續費 0.10% ＋ 滑價 0.02%。最低手續費另外算，見 min_fee
    us_sell: float = .0012   # 【人工確認】美股賣出還有小額規費
    tw_buy: float = .001855  # 手續費 0.1425% 打 6 折 ＋ 滑價 0.1%
    tw_sell: float = .002855 # 再加 ETF 證交稅 0.1%
    min_fee: dict = field(default_factory=lambda: {'US': 0., 'TW': 20.})   # 【人工確認】每筆最低手續費；很多複委託有低消
    def fee(s, sym, side, v): return max(v * s.rate(sym, side), s.min_fee['TW' if '.TW' in sym else 'US'])
    def rate(s, sym, side): return getattr(s, ('tw_' if sym.endswith(('.TW', '.TWO')) else 'us_') + side)

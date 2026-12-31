"""趨勢裡的三格網格：大盤長期向上時，拉回才分三格買，回到均線就賣。只有這個檔案決定買賣，回測和每天執行都用它。
decide() 只看得到今天收盤以前的資料，決定的單子最快明天開盤才成交。"""
from dataclasses import dataclass
import numpy as np, pandas as pd
from .config import Strategy, Risk

@dataclass
class Pos:                   # 一個標的的狀態
    lots: int = 0            # 已經買幾格
    unit: float = 0.         # 每格幾股
    first: float = 0.        # 第一格成交價
    last: float = 0.         # 最後一格成交價
    atr: float = 0.          # 進場那天的 ATR，整筆交易都用同一個
    days: int = 0            # 第一格成交後過了幾個交易日
    wait: bool = False       # 停損、到期或趨勢破壞之後，要先回到均線上，才准再買

def features(d, s: Strategy):
    """d：一個標的的 open/high/low/close，已還原股利和分割，照日期排序。每一列只用到那天以前的資料"""
    c = d.close; pc = c.shift(1); tr = pd.concat([d.high - d.low, (d.high - pc).abs(), (d.low - pc).abs()], axis=1).max(axis=1); t = c.rolling(s.trend).mean(); m = c.rolling(s.n).mean()
    f = pd.DataFrame(dict(close=c, trend=t, up=(c > t) & (t > t.shift(s.trend_up)), mean=m, z=(c - m) / c.rolling(s.n).std(), atr=tr.rolling(s.atr).mean())); f['ready'] = f.notna().all(axis=1) & t.shift(s.trend_up).notna(); return f

def size(nav, price, atr, s: Strategy, r: Risk, scale=1.):
    """每格幾股。三格的成交價大約是 P、P−step×ATR、P−2×step×ATR，停損在 P−stop×ATR，所以買滿又停損，一共賠 (3×stop − 3×step)×ATR×股數（三格時）。
    讓它等於淨值的 per_trade；再用單一標的上限限制一次"""
    steps = s.lots * s.stop - s.step * s.lots * (s.lots - 1) / 2; return scale * min(nav * r.per_trade / (steps * atr), nav * r.per_symbol / (s.lots * price))

def decide(p: Pos, f, s: Strategy):
    """今天收盤後要做什麼：('買', 原因)、('賣', 原因) 或 None。f 是今天那一列的 features"""
    if not f.ready: return None
    if p.lots:
        if f.close >= f['mean']: return '賣', '回到均線，獲利了結'
        if f.close < f.trend: return '賣', '跌破長期均線'
        if p.days >= s.hold: return '賣', '抱太久'
        if p.lots < s.lots and f.close <= p.last - s.step * p.atr: return '買', f'補第 {p.lots + 1} 格'
        return None
    if p.wait or not f.up or f.z > -s.z or f.atr / f.close > s.calm: return None
    return '買', '第一格'

def stop_price(p: Pos, s: Strategy): return p.first - s.stop * p.atr
def gap_ok(open_, f, s: Strategy): return open_ > f.close - s.gap * f.atr   # 跳空太大就不接

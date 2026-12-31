"""風控攔截器：每一張單送出去以前都要過這一關。上限比策略自己用的稍寬，平常碰不到；碰到就代表程式有錯。
賣出是在減少風險，所以虧損、回落、張數的限制只擋買進；緊急開關和部位對不上則是買賣都擋，交給人處理"""
from dataclasses import dataclass
HARD_SYMBOL, HARD_GROSS = 1.2, 1.05   # 策略上限的幾倍
@dataclass
class Book: nav: float; peak: float; day_start: float; hold: dict; price: dict; sent: int = 0; fresh: bool = True; matched: bool = True; killed: bool = False; locked: bool = False
def check(o, b, r):
    """回傳擋下來的原因，空的才放行。o：Order，b：Book，r：Risk"""
    w = []; px = b.price.get(o.sym) or 0
    if b.killed: w.append('緊急開關打開了')
    if not b.matched: w.append('部位和券商對不上')
    if not (o.qty > 0 and px > 0 and o.ref > 0): return w + ['數量或價格不是正的']
    if o.side == '賣': return w + (['賣的比手上的多'] if o.qty > b.hold.get(o.sym, 0) * (1 + 1e-9) else [])
    if not b.fresh: w.append('資料太舊')
    if b.locked or b.nav / b.peak - 1 <= r.dd_stop: w.append('從最高點跌太多，帳戶已鎖住')
    if b.nav / b.day_start - 1 <= r.day_loss: w.append('今天賠太多')
    if b.sent >= r.max_orders: w.append('今天下太多張單')
    if abs(px / o.ref - 1) > r.band: w.append('價格離前一天收盤太遠')
    v = o.qty * px; have = b.hold.get(o.sym, 0) * px
    if have + v > b.nav * r.per_symbol * HARD_SYMBOL: w.append('單一標的太多')
    if sum(q * (b.price.get(s) or 0) for s, q in b.hold.items()) + v > b.nav * r.gross * HARD_GROSS: w.append('全部加起來太多')
    return w

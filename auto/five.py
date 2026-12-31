"""五市場順勢 → 自動化程式。策略只給比重，這裡負責變成幾股、過風控、送單、對帳（docs/01 第 20 條）。
prepare() 開盤前出委託清單，存了就不改；execute() 開盤後照清單送單。兩步都可以當機重跑，不會重複。"""
import json, pathlib, time
import numpy as np, pandas as pd
from ddqt import costs, paper
from .broker import Order, Paper, save
from .config import Risk
from .orders import Orders
from .risk import Book, check
SCALE = .7
RULE = Risk(per_symbol=.40, gross=1., dd_half=-.15, dd_stop=-.18, day_loss=-.03, max_orders=60, band=.05)   # per_trade 用不到：這個策略不是用停損控制每筆風險
class Fees:   # 和 ddqt/paper.py 一樣。【人工確認】低消是假設，要換成自己券商的
    @staticmethod
    def rate(sym, side): return costs.TX if sym == 'TX' else costs.US if sym in paper.US or sym == '00631L.TW' else costs.TW_BUY if side == 'buy' else costs.TW_SELL
    @staticmethod
    def fee(sym, side, v): return max(v * Fees.rate(sym, side), 0. if sym == 'TX' else paper.SET['美股最低手續費'] if sym in paper.US else paper.SET['台股最低手續費'])
def price(v): return float(v) if np.isfinite(v) and v > 0 else 0.
class Five:
    def __init__(s, folder, cash, log, scale=SCALE, risk=RULE, fault=None, wait=time.sleep):
        s.dir = pathlib.Path(folder); s.p = s.dir / 'state.json'; s.b = Paper(folder, cash, Fees, fault); s.o = Orders(s.b, folder, log, wait=wait); s.log, s.scale, s.r, s.start = log, scale, risk, float(cash)
        s.x = json.loads(s.p.read_text()) if s.p.exists() else dict(nav=s.start, peak=s.start, level=1., day='', mark={}, sheets={}, step={}, force=[]); s.mine, s.money = s.replay()
    def save(s): save(s.p, s.x)
    def replay(s):
        """只用自己的訂單紀錄，從頭算一次應該有幾股、多少現金。拿來和券商說的對"""
        q, c = {}, s.start
        for x in s.o.j.values():
            if x['state'] == '成交': f, g = x['fill'], 1 if x['side'] == '買' else -1; q[x['sym']] = q.get(x['sym'], 0.) + g * f['filled']; c -= g * f['filled'] * f['price'] + f['fee']
        for e in s.x.get('events', {}).values():
            c += e['cash']
            for k, v in e['units'].items(): q[k] = q.get(k, 0.) + v
        return q, c
    def matched(s):
        h = s.b.positions(); return not s.o.unsure() and all(abs(h.get(k, 0) - s.mine.get(k, 0)) < 1e-6 for k in set(h) | set(s.mine)) and abs(s.b.cash() - s.money) < .01 * max(1, len(s.o.j) ** .5)
    def book(s, nav, px, sent): return Book(nav, max(s.x['peak'], nav), s.x['nav'], s.b.positions(), px, sent, True, s.matched(), (s.dir / 'STOP').exists() or (s.dir.parent / 'STOP').exists(), False)
    def prepare(s, day, market, tg, f):
        """tg：目標比重（還沒乘七成）。f：每個標的的 {px 一單位多少台幣, r 上次開盤到現在的漲跌}。回傳委託清單"""
        key = f'{market}-{day}'
        if key in s.x['sheets']: return s.x['sheets'][key]
        h = s.b.positions(); val = {k: q * s.x['mark'][k] * (1 + (f[k]['r'] if k in f and np.isfinite(f[k]['r']) else 0.)) for k, q in h.items()}; nav = s.b.cash() + sum(val.values()); dd = nav / max(s.x['peak'], nav) - 1
        lv = min(s.x['level'], 0. if dd <= s.r.dd_stop else .5 if dd <= s.r.dd_half else 1.); rows = []
        if lv < s.x['level']: s.x['force'] = ['台灣', '美國']; s.log('回撤太大，部位減半' if lv else '回撤太大，全部出清', '警報', 回撤=round(dd, 4)); s.x['level'] = lv
        cut = market in s.x['force']; s.x['force'] = [m for m in s.x['force'] if m != market]   # 兩個市場開盤時間不同，各自記得要減一次
        for k in sorted(k for k in set(h) | set(tg) if (k in paper.US) == (market == '美國')):
            px = price(f.get(k, {}).get('px', 0)); want = tg.get(k, 0.) * s.scale * nav * lv; v = val.get(k, 0.)
            if not px: s.log('沒有價格，不動', '警報', sym=k) if v or want else None; continue
            tx = k == 'TX'; n = float(np.round(want / px) if tx else np.floor(want / px + 1e-9)); d = n - h.get(k, 0.); ch = n * px - v; low = 1. if tx else paper.SET['美股最小下單' if k in paper.US else '台股最小下單']
            if abs(d) < 1e-6 or not (abs(ch) >= max(low, paper.SET['不調整的範圍'] * want) or (n == 0 and v > 0) or cut): continue
            rows.append(dict(id=f'{day}-{k}', sym=k, side='買' if d > 0 else '賣', qty=abs(d), ref=px, why='調整到目標比重' if n else '不再持有'))
        rows.sort(key=lambda r: r['side'] == '買'); b = s.book(nav, {k: price(f.get(k, {}).get('px', 0)) or s.x['mark'].get(k, 0) for k in set(h) | set(f)}, 0)   # 先賣再買
        for r in rows:   # 開盤前先檢查一次，看得到哪些會被擋
            w = check(Order(**r), b, s.r); r['擋下'] = '、'.join(w)
            if w: s.log('委託清單有單子過不了風控', '警報', id=r['id'], why=w)
            else: b.hold[r['sym']] = b.hold.get(r['sym'], 0.) + (r['qty'] if r['side'] == '買' else -r['qty']); b.sent += 1
        s.x['sheets'] = {k: v for k, v in s.x['sheets'].items() if k[3:] > s.x['day']} | {key: rows}; s.save(); s.log('委託清單', 清單=key, 張數=len(rows)); return rows
    def execute(s, day, f, note='', extra=None, keep=None):
        """f 另外要有 op 有沒有開盤、lim 開盤漲停買不到、roll 換月成本率。回傳當天的紀錄，做過的回傳 None。extra 加進紀錄，keep 加進存檔（影子帳）"""
        if s.x['day'] >= day: return None
        if s.o.unsure(): [s.o.lookup(i) for i in s.o.unsure()]; s.mine, s.money = s.replay()
        ok = {k for k, x in f.items() if x['op'] and price(x['px'])}
        if s.x['step'].get('day') != day:   # 先把過夜的漲跌算好並存檔，這樣中途當機重跑也不會用到已經變動的股數
            h = s.b.positions(); cash = fee = 0.; units = {}; val = {}
            idle = {}
            for k, q in h.items():
                if k not in ok:
                    val[k] = q * s.x['mark'][k]; idle[k] = s.x.get('idle', {}).get(k, 0) + any((j in paper.US) == (k in paper.US) for j in ok)   # 同一個市場有開盤，它卻沒有
                    if idle[k] == 5: s.log('手上的標的連續 5 個交易日沒有開盤，可能停牌或下市，請人工處理', '警報', sym=k)
                    continue
                v = q * s.x['mark'][k] * (1 + (f[k]['r'] if np.isfinite(f[k]['r']) else 0.)); g = v / (q * f[k]['px']); val[k] = v; fee += v * f[k].get('roll', 0.)
                if k != 'TX' and not .8 < g < 1.25: units[k] = float(np.floor(q * g + 1e-6)) - q; s.log('分割或減資，股數改變', '警報', sym=k, 倍數=round(g, 4))   # 剩下的零頭當現金
                cash += v - (q + units.get(k, 0.)) * f[k]['px']   # 除息、期貨換月的價差
            nav = s.b.cash() + sum(val.values()); s.x['step'] = dict(day=day, nav=nav, fee=fee); s.x['idle'] = idle; s.x.setdefault('events', {})[day] = dict(cash=cash - fee, units=units); s.save(); s.money += cash - fee; s.mine |= {k: s.mine.get(k, 0.) + u for k, u in units.items()}
        e = s.x['events'][day]; s.b.event(day, e['cash'], e['units']); nav = s.x['step']['nav']; px = s.x['mark'] | {k: float(f[k]['px']) for k in ok}
        if not s.matched(): s.log('部位或現金對不上，今天全部不下單', '警報', day=day)
        N = dict(委託=0, 成交=0, 擋下=0, 沒成交=0); cost = s.x['step']['fee']; sent = 0
        for key in (f'台灣-{day}', f'美國-{day}'):
            for r in s.x['sheets'].get(key, []):
                N['委託'] += 1; o = Order(**{k: r[k] for k in Order.__dataclass_fields__}); old = s.o.j.get(o.id, {}).get('state') == '成交'
                if not old:
                    if o.sym not in ok or (o.side == '買' and f[o.sym]['lim']): N['沒成交'] += 1; s.log('沒開盤或漲停，沒有成交', id=o.id); continue
                    w = check(o, s.book(nav, px, sent), s.r)
                    if w: N['擋下'] += 1; s.log('擋下來', '警報', id=o.id, why=w); continue
                s.b.price = px; g = s.o.send(o)
                if not g: N['沒成交'] += 1; continue
                if not old: q = 1 if o.side == '買' else -1; s.mine[o.sym] = s.mine.get(o.sym, 0.) + q * g['filled']; s.money -= q * g['filled'] * g['price'] + g['fee']
                N['成交'] += 1; sent += 1; cost += g['fee']
        h = s.b.positions(); last = s.x['nav']; hold = sum(q * px[k] for k, q in h.items()); now = s.b.cash() + hold; peak = max(s.x['peak'], nav); ok2 = s.matched()
        row = dict(日期=day, 淨值=round(now, 2), 當天=round(now / last - 1, 5), 累計=round(now / s.start - 1, 5)) | (extra or {}) | dict(回落=round(nav / peak - 1, 5), 風控=s.x['level'], 投入=round(hold / now, 4)) | N | dict(成本=round(cost, 2), 對帳='一致' if ok2 else '對不上', 備註=note)
        s.x |= dict(peak=peak, nav=now, day=day, mark={k: px[k] for k in h}, rows=s.x.get('rows', []) + [row]) | (keep or {}); s.save(); s.log('記帳', day=day, nav=round(s.x['nav']), 對帳=ok2, **N)
        if not ok2: s.log('收工對帳對不上', '警報', day=day)
        return row
def rows(f, cols):
    """把 ddqt.paper.feed 的陣列換成一個標的一列，只留有開盤或有價格的"""
    return {c: dict(px=f['px'][j], r=f['r'][j], op=bool(f['op'][j]), lim=bool(f['lim'][j]), roll=f['roll'][j]) for j, c in enumerate(cols) if f['op'][j] or np.nan_to_num(f['px'][j]) > 0}

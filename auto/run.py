"""把模組串起來。一天三步：open_ 開盤照昨晚的決定下單 → intraday 盤中停損 → close_ 收盤後算明天要做什麼。
每一步做完都存檔，當機重開會從存檔接著做；單號固定，同一張單不會送兩次。
策略目前沒有通過驗證（docs/10），所以這裡只接紙上帳戶。"""
import json, pathlib
from dataclasses import asdict
from .config import Strategy, Risk, Cost
from .strategy import Pos, features, decide, size, stop_price, gap_ok
from .broker import Order, save
from .orders import Orders
from .risk import Book, check
class Row(dict): __getattr__ = dict.__getitem__
class Bot:
    def __init__(s, folder, broker, log, strat=Strategy(), risk=Risk(), wait=None):
        s.dir = pathlib.Path(folder); s.p = s.dir / 'state.json'; s.b, s.log, s.s, s.r = broker, log, strat, risk; s.o = Orders(broker, folder, log, **({'wait': wait} if wait else {}))
        x = json.loads(s.p.read_text()) if s.p.exists() else dict(pos={}, want={}, mark={}, peak=broker.cash(), nav=broker.cash(), locked=False, done='', plan={}, sent={}, qty={}, ref={}, did=[]); s.x = x; s.pos = {k: Pos(**v) for k, v in x['pos'].items()}
    def save(s): s.x['pos'] = {k: asdict(v) for k, v in s.pos.items()}; save(s.p, s.x)
    def book(s, day, price, fresh=True):
        h = s.b.positions(); mine = s.x['qty']; m = s.x['mark'] | price
        ok = not s.o.unsure() and all(abs(h.get(k, 0) - mine.get(k, 0)) <= 1e-6 * max(1, abs(mine.get(k, 0))) for k in set(h) | set(mine))
        return Book(s.b.cash() + sum(q * m.get(k, 0) for k, q in h.items()), s.x['peak'], s.x['nav'], h, m, len(s.x['sent'].get(day, [])), fresh, ok, (s.dir / 'STOP').exists(), s.x['locked'])   # 在資料夾裡放一個叫 STOP 的檔案，就全部停止
    def settle(s):   # 上次斷在半路的單子：先問券商，把自己的帳補齊，再做別的
        for i in s.o.unsure(): s.o.lookup(i)   # 只查不重送：隔天價格已經不同，不能拿昨天的單再送一次
        for i, x in s.o.j.items():
            if x['state'] == '成交' and not x.get('booked'): s.fill(Order(**{k: x[k] for k in Order.__dataclass_fields__}), x['fill'])
    def fill(s, o, f):
        if not f: return
        if o.id in s.x['did']: s.o.j[o.id]['booked'] = True; return save(s.o.p, s.o.j)   # 部位記好了、訂單還沒記就當機。部位和 did 存在同一個檔案，所以以它為準
        p = s.pos.get(o.sym, Pos())
        if o.side == '買':
            if not p.lots: p = Pos(0, f['filled'], f['price'], 0., s.x['plan'][o.id]['atr'], -1)   # 收盤會加一天，買進當天算第 0 天
            p.lots += 1; p.last = f['price']; s.x['qty'][o.sym] = s.x['qty'].get(o.sym, 0.) + f['filled']
        else:
            left = s.x['qty'][o.sym] - f['filled']; s.x['qty'][o.sym] = left
            if left <= 1e-6 * o.qty: p = Pos(wait=o.why != '回到均線，獲利了結'); s.x['qty'].pop(o.sym)   # 只賣掉一部分就留著，明天收盤會再判斷一次
        s.pos[o.sym] = p; s.x['did'] = (s.x['did'] + [o.id])[-200:]; s.save(); s.o.j[o.id]['booked'] = True; save(s.o.p, s.o.j)
    def go(s, o, day, price, fresh=True):
        if s.o.j.get(o.id, {}).get('booked'): return   # 今天已經做過，重開不會再做一次
        w = check(o, s.book(day, price, fresh), s.r)
        if w: s.log('擋下來', '警報', id=o.id, sym=o.sym, side=o.side, why=w); return
        s.x['sent'] = {day: sorted({*s.x['sent'].get(day, []), o.id})}; s.save(); s.fill(o, s.o.send(o))
    def open_(s, day, price, fresh=True):
        """day：'2027-01-04'。price：各標的現在的價格。fresh：資料檢查有沒有過"""
        s.settle(); base = s.x['nav']; dd = base / s.x['peak'] - 1
        for k in [k for k in s.x['want'] if k in price]:
            side, why, f = s.x['want'][k]; f = Row(f); p = s.pos.get(k, Pos()); i = f'{day}-{k}-{side}'
            if side == '賣' and p.lots: s.go(Order(i, k, '賣', s.x['qty'][k], f.close, why), day, price)
            elif side == '買' and not s.x['locked']:
                if not gap_ok(price[k], f, s.s): s.log('跳空太大，不接', sym=k, open=price[k], close=f.close)
                elif p.lots:
                    if price[k] > stop_price(p, s.s): s.go(Order(i, k, '買', p.unit, f.close, why), day, price, fresh)
                else:
                    u = size(base, f.close, f.atr, s.s, s.r, .5 if dd <= s.r.dd_half else 1.); plan = sum(q.unit * s.s.lots * s.x['mark'].get(j, 0) for j, q in s.pos.items() if q.lots)   # 【人工確認】真的下單要改成整股或整張，無條件捨去
                    if plan + u * s.s.lots * price[k] <= base * s.r.gross: s.x['plan'] = {**{a: b for a, b in s.x['plan'].items() if a[:10] == day}, i: dict(atr=f.atr)}; s.go(Order(i, k, '買', u, f.close, why), day, price, fresh)
                    else: s.log('總部位滿了，不開新倉', sym=k)
            s.x['want'].pop(k, None); s.save()
    def intraday(s, day, k, price):   # 【人工確認】最好把停損單掛在券商那邊，這裡只是備援
        p = s.pos.get(k, Pos())
        if p.lots and price <= stop_price(p, s.s): s.go(Order(f'{day}-{k}-停損', k, '賣', s.x['qty'][k], price, '停損'), day, {k: price})
    def close_(s, day, D):
        """D：每個標的到今天為止、還原過的日線。今天沒開盤的不要放進來"""
        if s.x['done'] >= day: return
        s.settle()
        for k, d in D.items():
            f = features(d.tail(s.s.trend + s.s.trend_up + 5), s.s).iloc[-1]; p = s.pos.get(k, Pos()); s.x['mark'][k] = float(f.close)
            t, c = s.x['ref'].get(k, (None, 0.)); g = float(d.close[t]) / c if c and t in d.index else 1.; s.x['ref'][k] = [str(d.index[-1].date()), float(f.close)]
            if p.lots:
                p.days += 1
                if abs(g - 1) > 1e-6: p.first *= g; p.last *= g; p.atr *= g; s.log('除息或分割，成交價和停損價一起調整', '紀錄' if .8 < g < 1.25 else '警報', sym=k, 倍數=g)   # 分割後股數會變，部位對不上，會自動停下來等人工處理
            if p.wait and f.ready and f.close >= f['mean']: p.wait = False
            s.pos[k] = p; a = decide(p, f, s.s)
            if a: s.x['want'][k] = [*a, dict(close=float(f.close), atr=float(f.atr))]
        s.x['nav'] = s.book(day, {}).nav; s.x['peak'] = max(s.x['peak'], s.x['nav']); s.x['done'] = day; s.x['sent'] = {}
        if s.x['nav'] / s.x['peak'] - 1 <= s.r.dd_stop and not s.x['locked']: s.x['locked'] = True; s.x['want'] = {k: ['賣', '帳戶跌太多，全部出清', dict(close=s.x['mark'][k], atr=0.)] for k, p in s.pos.items() if p.lots}; s.log('跌到上限，全部出清並鎖住', '警報', nav=s.x['nav'])
        s.save(); s.log('收盤', day=day, nav=s.x['nav'], want={k: v[:2] for k, v in s.x['want'].items()})

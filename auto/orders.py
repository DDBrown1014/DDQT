"""訂單管理：先記下來再送；斷線先查有沒有送到，查不到才重送；還是不確定就停下來叫人"""
import json, pathlib, time
from dataclasses import asdict
from .broker import Lost, Rejected, save
class Orders:
    def __init__(s, broker, folder, log, tries=5, wait=time.sleep): s.b, s.log, s.tries, s.wait = broker, log, tries, wait; s.p = pathlib.Path(folder) / 'orders.json'; s.p.parent.mkdir(parents=True, exist_ok=True); s.j = json.loads(s.p.read_text()) if s.p.exists() else {}
    def mark(s, o, state, **k): s.j[o.id] = asdict(o) | dict(state=state) | k; save(s.p, s.j)
    def unsure(s): return [i for i, x in s.j.items() if x['state'] == '送出中']   # 上次當機或斷線，留下結果不明的單
    def lookup(s, i):
        """只查，不送。查到就記成交；確定沒有就記「沒送到」"""
        for n in range(s.tries):
            try: f = s.b.find(i); s.j[i] |= dict(state='成交', fill=f) if f else dict(state='沒送到'); save(s.p, s.j); s.log('補查上次斷掉的單', id=i, state=s.j[i]['state']); return f
            except (Lost, ConnectionError, TimeoutError): s.wait(min(60, 2 ** n))
        s.log('查不到上次的單子有沒有成交，停止下單', '警報', id=i); raise Lost(i)
    def send(s, o):
        """回傳成交紀錄；被拒絕回傳 None；不知道結果就丟出 Lost"""
        old = s.j.get(o.id)
        if old and old['state'] == '成交': return old['fill']
        if old and old['state'] == '拒絕': return None
        ask = old is not None; s.mark(o, '送出中')
        for i in range(s.tries):
            try:
                f = s.b.find(o.id) if ask else None; f = f or s.b.submit(o); s.mark(o, '成交', fill=f); s.log('成交', id=o.id, sym=o.sym, side=o.side, qty=f['filled'], price=f['price'], why=o.why)
                if f['filled'] < o.qty * .999: s.log('只成交一部分', '警報', id=o.id, want=o.qty, got=f['filled'])
                return f
            except Rejected as e: s.mark(o, '拒絕', why_not=str(e)); s.log('券商拒絕', '警報', id=o.id, why=str(e)); return None
            except (Lost, ConnectionError, TimeoutError) as e: ask = True; s.log('斷線，等一下先查再送', id=o.id, n=i + 1, err=type(e).__name__); s.wait(min(60, 2 ** i))
        s.log('試了很多次還是不知道結果，停止下單，請人工查券商的委託', '警報', id=o.id); raise Lost(o.id)

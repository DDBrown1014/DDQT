"""券商介面。策略和風控都不知道後面接的是紙上帳戶還是真的券商"""
import json, os, pathlib
from dataclasses import dataclass, asdict
class Lost(Exception): """斷線或逾時：不知道單子有沒有送到"""
class Rejected(Exception): """券商明確拒絕，重送也沒用"""
@dataclass(frozen=True)
class Order: id: str; sym: str; side: str; qty: float; ref: float; why: str   # ref：前一天收盤。id 每張單固定，重送用同一個，才不會買兩次
def save(p, x):   # 先寫暫存檔再換名字，寫到一半當機也不會留下壞掉的檔案
    t = pathlib.Path(str(p) + '.tmp')
    with t.open('w') as f: json.dump(x, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)
class Paper:
    """紙上帳戶：用給它的價格成交。fault(步驟, 單子) 可以故意製造斷線，測試用"""
    def __init__(s, folder, cash=1e6, cost=None, fault=None): s.p = pathlib.Path(folder) / 'broker.json'; s.p.parent.mkdir(parents=True, exist_ok=True); s.cost, s.fault, s.price = cost, fault or (lambda *a: None), {}; s.x = json.loads(s.p.read_text()) if s.p.exists() else dict(cash=cash, hold={}, orders={})
    def positions(s): return {k: q for k, q in s.x['hold'].items() if abs(q) > 1e-9}
    def cash(s): return s.x['cash']
    def find(s, i): s.fault('查詢', i); return s.x['orders'].get(i)
    def submit(s, o):
        s.fault('送出前', o)
        if o.id not in s.x['orders']:
            px = s.price[o.sym]; v = o.qty * px; fee = s.cost.fee(o.sym, 'buy' if o.side == '買' else 'sell', v); g = 1 if o.side == '買' else -1
            s.x['cash'] -= g * v + fee; s.x['hold'][o.sym] = s.x['hold'].get(o.sym, 0.) + g * o.qty; s.x['orders'][o.id] = asdict(o) | dict(filled=o.qty, price=px, fee=fee); save(s.p, s.x)
        s.fault('送出後', o); return s.x['orders'][o.id]
    def event(s, i, cash=0., units=None):   # 除息、換月、分割。同一個 id 只會記一次
        if i in s.x.setdefault('events', {}): return
        s.x['cash'] += cash; s.x['events'][i] = dict(cash=cash, units=units or {})
        for k, q in (units or {}).items(): s.x['hold'][k] = s.x['hold'].get(k, 0.) + q
        save(s.p, s.x)
class Live:
    """真的券商。故意不寫，要本人完成下面每一項才接：
    【人工確認】1. 券商 API 的文件、簽署、模擬環境測試都完成，金鑰只放自己的電腦，權限只開下單、不開出金
    【人工確認】2. 能不能帶自訂單號。不能的話，find() 要改成查今天的委託，用標的、方向、數量比對
    【人工確認】3. 停損單能不能掛在券商那邊（電腦關機也有效）。不能的話，盤中要另外有程式盯著
    【人工確認】4. 零股、整股、最低手續費、限價單有效時間、部分成交怎麼回報
    【人工確認】5. 交易日曆、開盤時間、夏令時間"""
    def __init__(s, *a, **k): raise NotImplementedError('還沒接真的券商，見 docs/04 的順序：紙上 → 模擬帳號 → 最小單位')

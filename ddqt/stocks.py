"""台股日線：Yahoo（現在還在的）＋ FinMind（2012 年以後下市的）"""
import json, functools
import numpy as np, pandas as pd
from . import engine
from .engine import DATA

@functools.lru_cache
def panel(start='2010-01-01'):
    f = DATA / 'tw_panel.pkl'
    if f.exists(): return pd.read_pickle(f)
    d = pd.read_pickle(DATA / 'yahoo' / 'tw.pkl'); d = d[d.date >= start].copy(); k = d.adj / d.close
    d['ao'] = np.where(d.open > 0, d.open * k, d.adj); d['ac'] = d.adj; d['amt'] = d.close * d.volume; d['sym'] = d.sym.str[:4]
    d = d[['date', 'sym', 'ao', 'ac', 'amt']]; have = set(d.sym); add = []
    for p in sorted((DATA / 'finmind' / 'TaiwanStockPrice').glob('*.json')):
        if p.stem in have: continue
        x = pd.DataFrame(json.loads(p.read_text())['data'])
        if len(x) < 250: continue
        x = x[x.close > 0]; add.append(pd.DataFrame(dict(date=pd.to_datetime(x.date), sym=p.stem, ao=np.where(x.open > 0, x.open, x.close), ac=x.close, amt=x.Trading_money.astype(float))))
    print('補進已下市', len(add), '檔'); d = pd.concat([d] + add).drop_duplicates(['date', 'sym'])
    O, C, M = (d.pivot(index='date', columns='sym', values=v) for v in ('ao', 'ac', 'amt'))
    ok = C.notna().sum(axis=1) > 300; O, C, M = O[ok], C[ok], M[ok]
    pd.to_pickle((O, C, M), f); return O, C, M

def hold(W, O, C, buy, sell):
    """W：每個換股日收盤後決定的目標比重。隔天開盤成交，開盤已經漲停的買不到（那份留現金）。期間不動，讓比重自己漂。回傳每日報酬和平均週轉"""
    idx = O.index; bad = (C.pct_change(fill_method=None).abs() > .105).shift(-1, fill_value=False)   # 收盤到收盤超過漲跌停，是分割或減資沒還原好，那一天當作沒漲沒跌
    Rs = (O.shift(-1) / O - 1).clip(-.21, .21).mask(bad).fillna(0).to_numpy(); lim = (O / C.shift(1) - 1 >= .09).to_numpy(); out = np.zeros(len(idx)); cur = np.zeros(O.shape[1]); tn = []; rec = []
    def note(t, x): z = np.flatnonzero(x); rec.append(pd.DataFrame(dict(date=idx[t], sym=O.columns[z], w=x[z])))   # 第 t 天開盤後的比重，紙上交易要用
    D = [idx.get_loc(t) for t in W.index]; Wn = W.reindex(columns=O.columns).fillna(0).to_numpy()
    for j, i in enumerate(D):
        a = i + 1; b = (D[j + 1] + 1) if j + 1 < len(D) else len(idx) - 1
        if a >= len(idx) - 1:
            if a == len(idx) - 1: cur = Wn[j].copy()   # 最後一天決定的，下一個開盤才換
            break
        w = Wn[j].copy(); w[lim[a] & (w > cur)] = np.minimum(cur, w)[lim[a] & (w > cur)]
        up, dn = np.maximum(w - cur, 0).sum(), np.maximum(cur - w, 0).sum(); fee = up * buy + dn * sell; tn.append(dn)
        cash, v = 1 - w.sum(), w; prev = 1.
        for t in range(a, b):
            note(t, v / prev); v = v * (1 + Rs[t]); tot = v.sum() + cash; out[t] = tot / prev - 1 - (fee if t == a else 0); prev = tot
        cur = v / prev
    note(len(idx) - 1, cur); engine.last = pd.concat(rec, ignore_index=True)
    r = pd.Series(out, idx); return r.iloc[D[0] + 1:-1], float(np.mean(tn[1:]))

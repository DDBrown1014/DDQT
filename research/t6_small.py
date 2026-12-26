"""H2 小市值（聚寬、B 站最常見的選股策略）。市值＝當時收盤 × 現在的股數，而且已下市的公司沒有股數，所以這裡的成績偏樂觀，只能當上限看"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
import t3_tw as t3
from ddqt import stocks, costs, engine
F = engine.DATA / 'finmind'; sh = {}
for f, k, n in (('cap_L.json', '公司代號', '已發行普通股數或TDR原股發行股數'), ('cap_O.json', 'SecuritiesCompanyCode', 'IssueShares')):
    for r in json.loads((F / f).read_text()):
        try: sh[r[k]] = float(r[n])
        except ValueError: pass
O, C, M = t3.O, t3.C, t3.M; d = pd.read_pickle(engine.DATA / 'yahoo' / 'tw.pkl'); d['sym'] = d.sym.str[:4]; X = d.drop_duplicates(['date', 'sym']).pivot(index='date', columns='sym', values='close').reindex(index=O.index, columns=O.columns)
cap = X * pd.Series(sh).reindex(O.columns); L = engine.Log('H2_tw_small'); mk = (1 + t3.R.where(t3.U).mean(axis=1)).cumprod(); up = mk > mk.rolling(60).mean()
for amt in (1e7, 3e7):
    U = (t3.liq >= amt) & (t3.age >= 250) & C.notna() & cap.notna()
    for rb in ('月', '週'):
        ds = t3.RB[rb]; ds = ds[ds >= O.index[260]]
        for n in (10, 30):
            for flt in (False, True):
                if flt and rb == '週': continue
                w = (cap.where(U).loc[ds].rank(axis=1, method='first') <= n).astype(float) / n; w = w.mul(up.reindex(ds).astype(float), axis=0) if flt else w
                L.add(f'最小{n}檔 每{rb} 成交≥{amt / 1e4:.0f}萬' + (' 大盤站上季線才買' if flt else ''), stocks.hold(w, O, C, costs.TW_BUY + .001, costs.TW_SELL + .001)[0])   # 小型股滑價多算 0.1%
L.save()

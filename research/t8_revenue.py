"""H3 台股月營收動能。FinMind 一檔要一次查詢，免費次數不夠抓全部，所以用事先抽好的 260 檔隨機樣本（含已下市，種子 20261226）。
公司最晚每月 10 日公布上個月營收，所以 11 日以後的第一個交易日收盤才拿來選股，隔天開盤買。"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
import t3_tw as t3
from ddqt import stocks, costs, engine
O, C, M = t3.O, t3.C, t3.M; rows = []
for p in (engine.DATA / 'finmind' / 'TaiwanStockMonthRevenue').glob('*.json'):
    for r in json.loads(p.read_text())['data']: rows.append((r['stock_id'], pd.Timestamp(r['date']), r['revenue']))
V = pd.DataFrame(rows, columns=['s', 'd', 'v']).drop_duplicates(['s', 'd'], keep='last').pivot(index='d', columns='s', values='v').sort_index().asfreq('MS'); V = V[[c for c in V if c in O]]; print('樣本', V.shape[1], '檔')
q = V.rolling(3).sum(); X = {'營收創12月新高': (V / V.shift(1).rolling(12).max()), '近3月營收年增': q / q.shift(12) - 1, '單月營收年增': V / V.shift(12) - 1, '年增加速': (q / q.shift(12)) - (q.shift(3) / q.shift(15))}
day = {m: next((t for t in O.index if t >= m + pd.Timedelta(days=10)), None) for m in V.index}; H = engine.Log('H3_tw_revenue')
U = ((t3.liq >= 1e7) & (t3.age >= 250) & C.notna())[V.columns]
def go(name, x, frac):
    x = x.rename(index=day); x = x[x.index.notna() & (x.index >= O.index[260])]; x = x[~x.index.duplicated()].replace([np.inf, -np.inf], np.nan).where(U.reindex(x.index)); n = (x.notna().sum(axis=1) * frac).round().clip(lower=1)
    w = x.rank(axis=1, ascending=False, method='first').le(n, axis=0).astype(float); H.add(name, stocks.hold(w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0), O, C, costs.TW_BUY, costs.TW_SELL)[0])
go('對照：樣本全部平均買', V.notna().astype(float).where(V.notna()), 1.)
for k, x in X.items():
    for f in (.1, .2, .3): go(f'{k} 前{f:.0%}', x, f)
H.save()

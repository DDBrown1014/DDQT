"""H3 月營收的挑毛病檢查。判定（docs/01 第 11 條）出來之後才加的，只當附註，不改判定。全部股票、四種做法平均（前 20%），和同一批股票全部平均買比。"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
import t3_tw as t3
from ddqt import stocks, costs, engine
O, C = t3.O, t3.C
rows = [(r['stock_id'], pd.Timestamp(r['date']), r['revenue']) for p in (engine.DATA / 'finmind' / 'TaiwanStockMonthRevenue').glob('*.json') for r in json.loads(p.read_text())['data']]
V = pd.DataFrame(rows, columns=['s', 'd', 'v']).drop_duplicates(['s', 'd'], keep='last').pivot(index='d', columns='s', values='v').sort_index().asfreq('MS'); V = V[[c for c in V if c in O]]
q = V.rolling(3).sum(); X = [V / V.shift(1).rolling(12).max(), q / q.shift(12) - 1, V / V.shift(12) - 1, q / q.shift(12) - q.shift(3) / q.shift(15)]
def run(x, frac, wait=10, late=0, amt=1e7, cost=1.):
    day = {m: next((i for i, t in enumerate(O.index) if t >= m + pd.Timedelta(days=wait)), None) for m in V.index}; day = {m: O.index[i + late] if i is not None and i + late < len(O) else None for m, i in day.items()}
    U = ((t3.liq >= amt) & (t3.age >= 250) & C.notna())[V.columns]; x = x.rename(index=day); x = x[x.index.notna() & (x.index >= O.index[260])]; x = x[~x.index.duplicated()].replace([np.inf, -np.inf], np.nan).where(U.reindex(x.index)); n = (x.notna().sum(axis=1) * frac).round().clip(lower=1)
    w = x.rank(axis=1, ascending=False, method='first').le(n, axis=0).astype(float); r, tn = stocks.hold(w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0), O, C, costs.TW_BUY * cost, costs.TW_SELL * cost); return r, tn, n.iloc[-12:].mean()
def nw(d, l=10): d = d.dropna(); u = d - d.mean(); s = (u @ u + 2 * sum((1 - k / (l + 1)) * (u.iloc[k:].to_numpy() @ u.iloc[:-k].to_numpy()) for k in range(1, l + 1))) / len(d); return d.mean() / (s / len(d)) ** .5
out = []
CASES = {'原本': {}, '晚 5 個交易日才買': dict(late=5), '成本加倍': dict(cost=2.), '每天成交要 5000 萬以上': dict(amt=5e7)}
pick = [k for k in CASES if not sys.argv[1:] or k in sys.argv[1:]]
for k in pick:
    a = [run(x, .2, **CASES[k]) for x in X]; r = pd.concat([z[0] for z in a], axis=1).mean(axis=1); b = run(V.notna().astype(float).where(V.notna()), 1., **CASES[k])[0]; z = r - b
    out.append(dict(情況=k, 前段每年贏=z.loc[:'2024'].mean() * 252, 前段t=nw(z.loc[:'2024']), 後段每年贏=z.loc['2025':].mean() * 252, 後段t=nw(z.loc['2025':]), 每次換掉=np.mean([y[1] for y in a]), 每種持股數=np.mean([y[2] for y in a])))
    if k == '原本': Y = pd.DataFrame({'做法': r, '對照': b}); y = Y.groupby(Y.index.year).apply(lambda d: (1 + d).prod() - 1); y['贏'] = y.做法 - y.對照; m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1; print(y.round(3).to_string()); print('贏的年數', int((y.贏 > 0).sum()), '/', len(y), '；單月最好', round(m.max(), 3), '最差', round(m.min(), 3), '；單月超過 10% 的比例', round((m > .1).mean(), 3)); y.to_csv(engine.RES / 'H3_years.csv', float_format='%.4f')
print(pd.DataFrame(out).round(3).to_string(index=False))

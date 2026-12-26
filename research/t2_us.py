"""I 美股槓桿 ETF 與資產輪動。台灣用複委託就能買"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import costs, engine
d = pd.read_pickle(engine.DATA / 'yahoo' / 'us.pkl'); d['f'] = d.adj / d.close; d['ao'] = d.open * d.f
d = d[~(d.sym.isin(['0050.TW', '00631L.TW']) & (d.date < '2015-01-06'))]   # Yahoo 這兩檔更早的分割沒有還原，會出現假的 -75%、-95%
A = d.pivot_table(index='date', columns='sym', values='adj'); O = d.pivot_table(index='date', columns='sym', values='ao')
I = engine.Log('I_us_lev')
def one(px, sig, name, w=1.):
    o = O[px].dropna(); r = o.shift(-1) / o - 1; I.add(name, engine.run((sig * w).rename(px).reindex(o.index).ffill(), r, costs.US))
for e, u in (('SPY', '^GSPC'), ('QQQ', '^NDX'), ('TQQQ', '^NDX'), ('UPRO', '^GSPC'), ('SOXL', 'QQQ'), ('00631L.TW', '^TWII'), ('0050.TW', '^TWII')):
    q = A[u].dropna(); one(e, pd.Series(1., q.index), f'{e} 買了放著')
    for n in (50, 100, 200): one(e, (q > q.rolling(n).mean()).astype(float), f'{e} 站上{n}日線才抱')
    a = A[e].dropna(); v = a.pct_change().ewm(span=20).std() * 252 ** .5
    for t in (.25, .4): one(e, (t / v).clip(upper=1).round(1), f'{e} 波動控制在{t:.0%}')
    one(e, (.4 / v).clip(upper=1).round(1) * (q > q.rolling(200).mean()), f'{e} 站上200日線＋波動40%')
U = ['SPY', 'QQQ', 'EFA', 'EEM', 'TLT', 'GLD', 'IEF', 'DBC']; P = A[U].dropna(); Q = O[U].reindex(P.index); R = Q.shift(-1) / Q - 1   # 一定要先只留美股的交易日。整張表有比特幣，週末也有一列，直接 shift 會漏掉週五到週一
for n in (60, 120, 250):
    for k in (1, 3):
        m = P / P.shift(n) - 1; w = ((m.rank(axis=1, ascending=False) <= k) & (m > 0)).astype(float) / k
        w = w[w.index.to_series().dt.month != w.index.to_series().shift(-1).dt.month].reindex(P.index).ffill()
        engine.last = w; I.add(f'資產輪動 過去{n}天前{k}名', (w.shift(1) * R).sum(axis=1, min_count=1) - w.shift(1).diff().abs().sum(axis=1) * costs.US)
I.save()

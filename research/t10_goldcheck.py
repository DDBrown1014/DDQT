"""斐波那契回撤是真的，還是 PAXG 成交太少造成的假象？同一套規則、同一段時間，換成真正的黃金價格再跑一次"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
import t9_m15 as t9
from ddqt import engine, stats
def show(title, f, tf, a, b, hold):
    B = t9.book('黃金', f, tf, hold); days = pd.bdate_range(a, b)
    for k in ('斐波那契 回撤0.5', '斐波那契 回撤0.618', '斐波那契 回撤0.786', '布林帶 碰下軌做反彈', '支撐壓力 突破', 'MACD 交叉＋200 均線'):
        q = B[k]; q = q[(q.t >= a) & (q.t < b)]; n = q.rr.nunique() or 1; d = (q.groupby(q.x.dt.normalize()).net.sum() / n).reindex(days, fill_value=0); rows.append(dict(資料=title, 策略=k, 筆數=round(len(q) / n), 勝率=(q.net > 0).mean(), 毛bp=q.g.mean() * 1e4, 淨bp=q.net.mean() * 1e4, 夏普=stats.sharpe(d), t值=q.net.mean() / q.net.std() * (len(q) / n) ** .5))
rows = []; D = engine.DATA / 'm15'
g = pd.read_pickle(D / 'GC_1h.pkl'); g.assign(v=1.).to_pickle(D / 'GCF.pkl')   # Yahoo 的黃金期貨小時線，時間已經是 UTC
for f, n in (('PAXG', 'PAXG 15分'), ('XAU', '黃金永續 15分')): show(n, f, '15min', '2025-12-12', '2026-11-30', 96)
for f, n in (('PAXG', 'PAXG 1小時'), ('GCF', 'COMEX 黃金期貨 1小時')): show(n, f, '1h', '2024-09-01', '2026-11-30', 120)
t = pd.DataFrame(rows); t.to_csv(engine.RES / 'M_goldcheck.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); print(t.sort_values(['策略', '資料']).round(2).to_string(index=False))
for f in ('PAXG', 'XAU'): r = t9.load(f).loc['2025-12-12':].c.pct_change(); print(f, '15 分鐘自我相關', round(r.autocorr(1), 3))

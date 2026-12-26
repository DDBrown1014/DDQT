"""N 家族通過的組別再查一次。規則見 docs/01 修改紀錄 8"""
import sys, io, zipfile, pathlib, urllib.request; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import t12_grid as n
import t9_m15 as t9
from ddqt import engine, stats
from ddqt.grid import grid, martin
def old(s):
    f = engine.DATA / 'm15' / f'{s}_spot_2017.pkl'
    if f.exists(): return pd.read_pickle(f)
    def one(m):
        for i in range(4):
            try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/monthly/klines/{s}USDT/15m/{s}USDT-15m-{m}.zip', timeout=40).read())); return [r.split(',')[:5] for r in z.read(z.namelist()[0]).decode().splitlines() if r[:1].isdigit()]
            except Exception:
                if i == 3: raise
    with ThreadPoolExecutor(12) as ex: d = pd.DataFrame([r for q in ex.map(one, [str(m) for m in pd.period_range('2017-08', '2019-12', freq='M')]) for r in q], columns=list('tohlc')).astype(float)
    d.index = pd.to_datetime(d.t, unit='ms'); d = d[~d.index.duplicated()].sort_index(); d.to_pickle(f); return d
def go(d, m, name, L, cost, carry, ann, a=None, b=None):
    d = d.loc[a:b]; days = d.index.normalize(); u = days.unique(); y = u.get_indexer(days); A = [d[k].to_numpy(float) for k in 'ohlc'] + [np.zeros(len(d)), y]; P = n.MK[m][1]; E = []
    if name == '馬丁格爾': E = [martin(*A, g, z, float(L), *cost, carry[0]) for g in P['g'] for z in (1.5, 2.)]
    else: md, st = name.split()[1:]; E = [grid(*A, R, g, float(L), {v: k for k, v in n.MODE.items()}[md], {v: k for k, v in n.STOP.items()}[st], *cost, *carry) for R in P['R'] for g in P['g']]
    X = pd.DataFrame({i: pd.Series(e[0], u) for i, e in enumerate(E)}); X = X.div(X.shift(1).fillna(1.)).replace([np.inf, -np.inf], np.nan).fillna(1.) - 1; r = X.mean(axis=1); k = pd.Series(d.c.to_numpy(), days).groupby(level=0).last().pct_change().fillna(0); al, t = stats.alpha(r, k, ann)
    return dict(市場=m, 策略=name, 槓桿=L, 夏普=stats.sharpe(r, ann), 每月=stats.monthly(r).mean(), 最深跌=stats.maxdd(r), 爆倉組數=sum(e[1] >= 0 for e in E), 扣大盤每年=al, t值=t, 買了放著夏普=stats.sharpe(k, ann), 買了放著最深跌=stats.maxdd(k))
rows = []; add = lambda t, *a, **k: rows.append(dict(檢查=t) | go(*a, **k))
for m, s in (('BTC', '馬丁格爾'), ('ETH', '馬丁格爾'), ('ETH', '網格 做多 不停損')): add('2017/8–2019 新考卷', old(m), m, s, 1, (.0002, .0008), (0., 0.), 365)
G = t9.load('PAXG'); body = G[['o', 'c']]; T = G.copy(); T['h'] = np.maximum(body.max(axis=1), G.h * .9995); T['l'] = np.minimum(body.min(axis=1), G.l * 1.0005)
H = G.c.resample('1h').last().dropna(); H = pd.DataFrame(dict(o=H.shift(1), c=H)).dropna(); H['h'], H['l'] = H.max(axis=1), H.min(axis=1); X = t9.load('XAU'); c15 = (.05 / 252 / 92, 0.); c60 = (.05 / 252 / 23, 0.)
for s in ('網格 做多 停損重開', '網格 中性 停損重開', '馬丁格爾'):
    for t, d, cr, a, b in (('原本 2021–2024', G, c15, '2021', '2024'), ('1 要穿過 0.05% 才成交', T, c15, '2021', '2024'), ('2 只用 1 小時收盤', H, c60, '2021', '2024'), ('3 PAXG 近一年', G, c15, '2025-12-12', '2026-11-30'), ('3 真正的黃金 近一年', X, c15, '2025-12-12', '2026-11-30')): add(t, d, '黃金', s, 1, (.0001, .0001), cr, 252, a=a, b=b)
t = pd.DataFrame(rows); t.to_csv(engine.RES / 'N_gridcheck.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
i = pd.read_csv(engine.RES / 'N_grid_params.csv'); q = i[(i.市場 == '黃金') & (i.策略 == '網格 中性 停損重開') & (i.槓桿 == 1)]; print(q[['範圍或倍數', '間距', '成交次數', '停損次數']].to_string(index=False))

"""ChatGPT 指出的五個程式問題，對 M 家族和網格表的影響（docs/01 第 17 條）。M 家族只算到 2024 年底，不碰 2010–2020 黃金。網格照原來描述用的 204 台重算。
用法：python research/t24_g2_check.py 15min | 1h | 4h | 網格"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np, pandas as pd
import t9_m15 as t9
from ddqt import engine, stats, intraday as D, bars
SEG = dict(學習=('2021', '2022'), 驗證=('2023', '2024'))
def old(O, H, L, C, sg, st, T, hold, idx, cost):   # 舊版，切到 2024 年底以前進場的
    e, x, g, r = D.trades(O, H, L, C, sg, st, T, hold); q = pd.DataFrame(dict(e=e, x=x, g=g, R=r)); q['risk'] = np.where(r != 0, g / np.where(r == 0, 1, r), np.nan); q['why'] = np.where(x == np.minimum(e + hold, len(O) - 1), 2, 0); return q
def new(O, H, L, C, sg, st, T, hold, idx, cost, hold_fix=True, cut=True):
    out = []
    for a, b in (SEG.values() if cut else [('2020', '2024')]):
        i, j = idx.searchsorted(pd.Timestamp(a)), idx.searchsorted(pd.Timestamp(str(int(b) + 1)))
        if cut: j0 = j
        else: j0 = len(idx)
        e, x, g, k, w = bars.trades(O, H, L, C, sg, st, T, hold + (0 if hold_fix else 1), max(i - 1, 0), j0); out.append(pd.DataFrame(dict(e=e, x=x, g=g, risk=k, why=w)))
    q = pd.concat(out); q['R'] = q.g / q.risk; return q
def line(z, a, b, monday, mo=24):
    n = z.rr.nunique() or 1; d = z.x.dt.normalize(); d = d + pd.to_timedelta(np.where(d.dt.dayofweek == 6, 1, 0) if monday else 0, unit='D'); day = pd.bdate_range(f'{a}-01-01', f'{b}-12-31'); s = z.groupby(d).net.sum() / n; r = s.reindex(day, fill_value=0)
    return dict(筆數=round(len(z) / n), 淨bp=z.net.mean() * 1e4, 每筆R=z.Rn.clip(-3, 5).mean(), 夏普=stats.sharpe(r), 賺的參數=(z.groupby('rr').net.mean() > 0).mean() if len(z) else 0, 漏掉的bp=(z.net.sum() / n - r.sum()) * 1e4)
def ok(A, B): return bool(A['夏普'] > .3 and B['夏普'] > .5 and B['夏普'] > A['夏普'] / 2 and A['賺的參數'] > .6 and B['賺的參數'] > .6 and B['筆數'] >= 100 and B['淨bp'] > 0)
def family(tf):
    hold = {'15min': 96, '1h': 120, '4h': 60}[tf]; rows, cnt = [], []
    for m, f in (('黃金', 'PAXG'), ('歐元', 'EUR')):
        d = t9.load(f, tf); idx = d.index; o, h, l, c = (d[k].to_numpy(float) for k in 'ohlc'); full = idx < pd.Timestamp('2025')
        B = {}
        for side, (O, H, L, C) in (('多', (o, h, l, c)), ('空', (-o, -l, -h, -c))):
            Q = D.pivots(H, L, 2, 4)[0]; six = np.isfinite(Q).all(axis=1)
            for k, (sg, st, tg) in D.signals(O, H, L, C, idx).items():
                sg = np.nan_to_num(sg).astype(bool); bad = sg & ~six if k == '纏論 第三類買點' else np.zeros(len(sg), bool)
                for rr in ((1, 2, 3) if tg is None else (0,)):
                    T = (C + rr * (C - st)) if tg is None else tg; S, T = np.nan_to_num(np.asarray(st, float), nan=1e18), np.nan_to_num(np.asarray(T, float), nan=-1e18); a = (O, H, L, C); z = (S, T, hold, idx, t9.COST[m])
                    for v, q in {'舊版': old(*a, sg, *z), '①期限': new(*a, sg, *z, cut=False), '②跨段': new(*a, sg, *z, hold_fix=False), '④六個端點': old(*a, sg & ~bad, *z), '全部': new(*a, sg & ~bad, *z)}.items():
                        q = q.assign(rr=rr, side=side, bad=bad[q.e.to_numpy() - 1]); q['t'] = idx[q.e]; q['x'] = idx[q.x]; q['net'] = q.g - 2 * t9.COST[m]; q['Rn'] = q.R - 2 * t9.COST[m] / q.risk; B.setdefault(k, {}).setdefault(v, []).append(q[q.t < '2025'])
        for k, vs in B.items():
            for v, q in vs.items():
                q = pd.concat(q); r = {s: line(q[(q.t >= a) & (q.t < str(int(b) + 1))], a, b, v in ('②跨段', '全部')) for s, (a, b) in SEG.items()}
                rows.append(dict(週期=tf, 市場=m, 策略=k, 版本=v) | {s + n: x for s, y in r.items() for n, x in y.items()} | dict(通過=ok(r['學習'], r['驗證'])))
                if v == '舊版':
                    z = q[q.t >= '2021']; n = z.rr.nunique() or 1; yr = lambda t: np.where(t < pd.Timestamp('2023'), 0, np.where(t < pd.Timestamp('2025'), 1, 2))
                    cnt.append(dict(週期=tf, 市場=m, 策略=k, 筆數=len(z), 抱到期=int((z.why == 2).sum()), 跨段=int((yr(z.t) != yr(z.x)).sum()), 星期日出場=int((z.x.dt.dayofweek == 6).sum()), 原價出場=int((z.g == 0).sum()), 端點不足=int(z.bad.sum())))
    return pd.DataFrame(rows), pd.DataFrame(cnt)
def grids():
    import t12_grid as n; from ddqt.grid import grid; rows = []
    for m in ('BTC', 'ETH', 'SOL'):
        d, f, (mk, tk), _, _ = n.data(m); A = [d[k].to_numpy(float) for k in 'ohlc'] + [f.to_numpy(float)]
        for s in pd.date_range(max(d.index[0], pd.Timestamp('2020-01-01')).ceil('D'), '2025-11-30', freq='MS'):
            i, j = d.index.searchsorted(s), d.index.searchsorted(s + pd.Timedelta(days=365)); y = np.arange(j - i) // 96
            for md in (1, 0, -1):
                for st in (1, 0):
                    for L in (1, 2, 3, 5, 10): a = [x[i:j] for x in A]; e, dead, won, k, rs = grid(*a, y, .2, .01, float(L), md, st, mk, tk, 0., 0.); E, dd, net, cn, ol = bars.pairs(*a, .2, .01, float(L), md, st, mk, tk); rows.append((f'{n.MODE[md]} {n.STOP[st]}', L, dead, dd, e[-1], E, won, ol, net, cn))
    return pd.DataFrame(rows, columns=['做法', '槓桿', '舊爆倉', '新爆倉', '舊權益', '新權益', '舊網格利潤', '重算舊網格利潤', '配對淨利', '配對數'])
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); w = sys.argv[1]
    if w == '網格':
        t = grids(); print('台數', len(t), '爆倉時間一樣', (t.舊爆倉 == t.新爆倉).all(), '權益最大差', abs(t.舊權益 - t.新權益).max(), '舊網格利潤最大差', abs(t.舊網格利潤 - t.重算舊網格利潤).max()); g = t.groupby(['做法', '槓桿']); r = pd.DataFrame({'台數': g.size(), '舊算法是正的': g.舊網格利潤.apply(lambda x: (x > 0).mean()), '配對淨利是正的': g.配對淨利.apply(lambda x: (x > 0).mean()), '一對都沒有': g.配對數.apply(lambda x: (x == 0).sum()), '一年後真的賺錢': g.新權益.apply(lambda x: (x > 1).mean())}); r.to_csv(engine.RES / 'N_grid_pairs.csv', float_format='%.4f'); print(r.round(3).to_string())
    else: t, k = family(w); t.to_csv(engine.RES / f'M_fix_{w}.csv', index=False, float_format='%.4f'); k.to_csv(engine.RES / f'M_fix_count_{w}.csv', index=False); print(w, t.groupby('版本').通過.sum().to_dict()); print(k.drop(columns='策略').groupby(['週期', '市場']).sum().to_string())

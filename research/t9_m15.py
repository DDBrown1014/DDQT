"""M 黃金、歐元 15 分鐘：課表和影片裡的策略。考試段只存檔不印，加 --exam 才印"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import intraday as D, engine, stats
EXAM = '--exam' in sys.argv; COST = {'黃金': 1e-4, '歐元': .5e-4}; SEG = dict(學習=('2021', '2022'), 驗證=('2023', '2024'), 考試=('2025', '2026')); rows, keep = [], {}
def load(f, tf='15min'):
    d = pd.read_pickle(engine.DATA / 'm15' / f'{f}.pkl'); d = d.loc['2020-12-15':]; ny = d.index.tz_localize('UTC').tz_convert('America/New_York'); w, hr = ny.dayofweek, ny.hour
    d = d[~((w == 5) | ((w == 4) & (hr >= 17)) | ((w == 6) & (hr < 18)))]   # 黃金和外匯的休市時間（紐約週五 17 點到週日 18 點）
    return d if tf == '15min' else d.resample(tf).agg(dict(o='first', h='max', l='min', c='last')).dropna()
def book(m, f, tf='15min', hold=96):
    d = load(f, tf); o, h, l, c = (d[k].to_numpy(float) for k in 'ohlc'); out = {}
    for side, (O, H, L, C) in (('多', (o, h, l, c)), ('空', (-o, -l, -h, -c))):
        for k, (sg, st, tg) in D.signals(O, H, L, C, d.index).items():
            for rr in ((1, 2, 3) if tg is None else (0,)):
                T = c * 0 + (C + rr * (C - st)) if tg is None else tg; e, x, g, r = D.trades(O, H, L, C, np.nan_to_num(sg).astype(bool), np.nan_to_num(np.asarray(st, float), nan=1e18), np.nan_to_num(np.asarray(T, float), nan=-1e18), hold)
                q = pd.DataFrame(dict(t=d.index[e], x=d.index[x], g=g, risk=np.where(r != 0, g / np.where(r == 0, 1, r), np.nan), R=r, rr=rr, side=side)); q['net'] = q.g - 2 * COST[m]; q['Rn'] = q.R - 2 * COST[m] / q.risk; out.setdefault(k, []).append(q)
    return {k: pd.concat(v) for k, v in out.items()}
def line(m, k, q):
    x = dict(市場=m, 策略=k)
    for s, (a, b) in SEG.items():
        z = q[(q.t >= a) & (q.t < str(int(b) + 1))]; nset = z.groupby(['rr']).ngroups or 1; mo = 24 if s != '考試' else 23
        x |= {f'{s}筆數': round(len(z) / nset), f'{s}勝率': (z.net > 0).mean(), f'{s}毛bp': z.g.mean() * 1e4, f'{s}淨bp': z.net.mean() * 1e4, f'{s}每筆R': z.Rn.clip(-3, 5).mean(), f'{s}每月R': z.Rn.clip(-3, 5).sum() / nset / mo}
        daily = (z.groupby(z.x.dt.normalize()).net.sum() / nset).reindex(pd.bdate_range(f'{a}-01-01', f'{b}-12-31' if b != '2026' else '2026-11-30'), fill_value=0); x[f'{s}夏普'] = stats.sharpe(daily); x[f'{s}賺的參數'] = (z.groupby('rr').net.mean() > 0).mean() if len(z) else 0
    x['通過'] = bool(x['學習夏普'] > .3 and x['驗證夏普'] > .5 and x['驗證夏普'] > x['學習夏普'] / 2 and x['學習賺的參數'] > .6 and x['驗證賺的參數'] > .6 and x['驗證筆數'] >= 100 and x['驗證淨bp'] > 0); return x
if __name__ == '__main__':
    tf = next((a for a in sys.argv[1:] if a.endswith('h') or a.endswith('min')), '15min'); hold = {'15min': 96, '1h': 120, '4h': 60}[tf]
    for m, f in (('黃金', 'PAXG'), ('歐元', 'EUR')):
        for k, q in book(m, f, tf, hold).items(): rows.append(line(m, k, q)); keep[(m, k)] = q
    t = pd.DataFrame(rows); pd.to_pickle(keep, engine.DATA / f'm15_{tf}.pkl'); hide = [] if EXAM else [c for c in t if '考試' in c]; t.drop(columns=hide).to_csv(engine.RES / f'M_{tf}{"_exam" if EXAM else ""}.csv', index=False, float_format='%.4f')
    pd.set_option('display.unicode.east_asian_width', True); print(tf, '策略', len(t), '通過', int(t.通過.sum()), '；驗證段不算成本就賺的', int((t.驗證毛bp > 0).sum()), '；扣成本後賺的', int((t.驗證淨bp > 0).sum()))
    show = ['市場', '策略', '學習筆數', '學習勝率', '學習毛bp', '學習淨bp', '學習夏普', '驗證筆數', '驗證勝率', '驗證毛bp', '驗證淨bp', '驗證夏普', '驗證每月R'] + (['考試筆數', '考試勝率', '考試毛bp', '考試淨bp', '考試夏普', '考試每月R'] if EXAM else []) + ['通過']; print(t.sort_values('驗證夏普', ascending=False)[show].round(2).to_string(index=False))

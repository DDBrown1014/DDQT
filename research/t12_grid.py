"""N 家族：網格和馬丁格爾。規則見 docs/01 修改紀錄 7。2025–2026 只印出來參考，不用來判定"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from ddqt import engine, stats, costs
from ddqt.grid import grid, martin
D = engine.DATA; COIN = dict(R=(.1, .2, .3), g=(.005, .01, .02)); US = dict(R=(.2, .3, .5), g=(.02, .03, .05))
MK = {'BTC': ('BTC', COIN), 'ETH': ('ETH', COIN), 'SOL': ('SOL', COIN), '黃金': ('PAXG', dict(R=(.03, .05, .1), g=(.002, .005, .01))), '歐元': ('EUR', dict(R=(.015, .03, .05), g=(.001, .0025, .005)))} | {s: (s, US) for s in ('SPY', 'QQQ', 'GLD', 'TQQQ', 'SOXL')}
MODE = {1: '做多', 0: '中性', -1: '做空'}; STOP = {1: '停損重開', 0: '不停損'}
def data(m):
    """價格、每根 K 棒的資金費、成本、多空利息、一年幾天"""
    f = MK[m][0]
    if m in ('BTC', 'ETH', 'SOL'):
        d = pd.read_pickle(D / 'm15' / f'{f}.pkl'); q = pd.read_pickle(D / 'binance' / 'um_fund.pkl'); q = q[q.sym == f + 'USDT']; r = q.groupby(pd.to_datetime(q.t, unit='ms').dt.floor('15min')).rate.sum(); return d, r.reindex(d.index).fillna(0), (.0002, .0008), (0., 0.), 365
    if m in ('黃金', '歐元'):
        import t9_m15 as t9; d = t9.load(f); n = 252 * 92; return (d, pd.Series(0., d.index)) + (((.0001, .0001), (.05 / n, 0.)) if m == '黃金' else ((.00005, .00005), (.02 / n, .02 / n))) + (252,)
    x = pd.read_pickle(D / 'yahoo' / 'us.pkl'); x = x[(x.sym == f) & (x.date >= '2010-03-15') & (x.open > 0)].drop_duplicates('date').set_index('date').sort_index(); k = x.adj / x.close; d = pd.DataFrame(dict(o=x.open * k, h=x.high * k, l=x.low * k, c=x.adj)); d['h'] = d.max(axis=1); d['l'] = d.min(axis=1); return d, pd.Series(0., d.index), (costs.US,) * 2, (0., 0.), 252
def run(m):
    d, f, (mk, tk), (cl, cs), ann = data(m); P = MK[m][1]; us = m in ('SPY', 'QQQ', 'GLD', 'TQQQ', 'SOXL'); days = d.index.normalize(); u = days.unique(); y = u.get_indexer(days); a = [d[k].to_numpy(float) for k in 'ohlc'] + [f.to_numpy(float), y]; out = {}; info = []
    ret = lambda e: pd.Series(e, u).pipe(lambda s: s / s.shift(1).fillna(1.)).where(lambda s: np.isfinite(s), 1.) - 1
    b = pd.Series(d.c.to_numpy(), days).groupby(level=0).last().pct_change().fillna(0) - (0 if us else pd.Series(f.to_numpy(), days).groupby(level=0).sum()); pre = lambda dead: dead >= 0 and d.index[dead] < pd.Timestamp('2025')
    for L in ((1,) if us else (1, 3, 5, 10)):
        for mode in ((1,) if us else (1, 0, -1)):
            for stop in (1, 0):
                k = (m, f'網格 {MODE[mode]} {STOP[stop]}', L)
                for R in P['R']:
                    for g in P['g']: e, dead, won, n, rs = grid(*a, R, g, float(L), mode, stop, mk, tk, cl, cs); out.setdefault(k, {})[(R, g)] = ret(e); info.append(k + (R, g, d.index[dead] if dead >= 0 else pd.NaT, pre(dead), n, rs))
        if L == 5: continue
        for g in P['g']:
            for z in (1.5, 2.): k = (m, '馬丁格爾', L); e, dead, w = martin(*a, g, z, float(L), mk, tk, cl); out.setdefault(k, {})[(z, g)] = ret(e); info.append(k + (z, g, d.index[dead] if dead >= 0 else pd.NaT, pre(dead), w, 0))
    rows = []
    for k, v in out.items():
        X = pd.DataFrame(v); r = X.mean(axis=1); s = stats.split(r, ann); A, B, E = s['learn'], s['check'], s['exam']; al, t = stats.alpha(r.loc[:'2024'], b, ann); good = min((X.loc[i:j].mean() > 0).mean() for i, j in (stats.LEARN, stats.CHECK)); bust = sum(i[6] for i in info if i[:3] == k)
        ok = A['sharpe'] > .3 and B['sharpe'] > .5 and B['sharpe'] > A['sharpe'] / 2 and good > .6 and bust == 0 and al > 0
        rows.append(dict(市場=k[0], 策略=k[1], 槓桿=k[2], 參數組數=X.shape[1], 爆倉組數=bust, 學習夏普=A['sharpe'], 驗證夏普=B['sharpe'], 學習每月=A['m_mean'], 驗證每月=B['m_mean'], 學習最深跌=A['mdd'], 驗證最深跌=B['mdd'], 扣大盤每年=al, t值=t, 通過=ok, 參考夏普=E['sharpe'], 參考每月=E['m_mean'], 參考最深跌=E['mdd']))
    s = stats.split(b, ann); rows.append(dict(市場=m, 策略='買了放著', 槓桿=1, 學習夏普=s['learn']['sharpe'], 驗證夏普=s['check']['sharpe'], 學習每月=s['learn']['m_mean'], 驗證每月=s['check']['m_mean'], 學習最深跌=s['learn']['mdd'], 驗證最深跌=s['check']['mdd'], 通過=False, 參考夏普=s['exam']['sharpe'], 參考每月=s['exam']['m_mean'], 參考最深跌=s['exam']['mdd']))
    return rows, info
if __name__ == '__main__':
    with ProcessPoolExecutor(4) as ex: Z = list(ex.map(run, MK))
    t = pd.DataFrame([r for z in Z for r in z[0]]); t.to_csv(engine.RES / 'N_grid.csv', index=False, float_format='%.4f'); i = pd.DataFrame([r for z in Z for r in z[1]], columns=['市場', '策略', '槓桿', '範圍或倍數', '間距', '爆倉日', '2024前爆倉', '成交次數', '停損次數']); i.to_csv(engine.RES / 'N_grid_params.csv', index=False)
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 260); n = t[t.策略 != '買了放著']; print('參數', len(i), '組', len(n), '通過', int(n.通過.sum())); print(n[n.通過].round(3).to_string(index=False)); print(t[t.策略 == '買了放著'].dropna(axis=1, how='all').round(3).to_string(index=False))
    g = i.assign(死=i['2024前爆倉']).groupby(['策略', '槓桿']).死.agg(['mean', 'size']); print('2024 年底以前爆倉的比例'); print(g['mean'].unstack().round(2).to_string())

"""P 家族 B：標普 500 當時的成分股，每月選股。規則見 docs/01 修改紀錄 10。預設只看到 2024；--exam 只印通過的組別的 2025–2026"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats, costs, us
EXAM = '--exam' in sys.argv; END = '2026-12-31' if EXAM else '2024-12-31'
def load():
    M = pd.read_pickle(engine.DATA / 'sp500' / 'members.pkl'); x = pd.read_pickle(engine.DATA / 'yahoo' / 'sp500.pkl').drop_duplicates(['date', 'sym']); p = {k: x.pivot(index='date', columns='sym', values=k) for k in ('open', 'close', 'adj')}; day = p['close'].SPY.dropna().index; C = p['adj'].loc[day].where(lambda v: v > 0); O = (p['open'].where(lambda v: v > 0) * p['adj'] / p['close']).loc[day]; O = O.where((O > 0) & np.isfinite(O)).fillna(C.where(O.isna()))   # 有收盤沒開盤的日子，用收盤代替
    return O.loc[:END], C.loc[:END], M
def signals(C):
    R = C.pct_change(fill_method=None); v = R.rolling(120, min_periods=100).std(); return {'動能12-1月': ('動能', C.shift(20) / C.shift(250) - 1), '動能6月': ('動能', C / C.shift(120) - 1), '離一年高點近': ('動能', C / C.rolling(250, min_periods=240).max()), '動能÷波動': ('動能', (C.shift(5) / C.shift(125) - 1) / v), '低波動': ('低波動', -v), '反轉20天': ('短期反轉', -(C / C.shift(20) - 1))}
def universe(C, M):
    """月底可以選的股票：最近一份季名單裡有、當天有價格、有滿一年資料。另外算出名單裡找不到價格的比例"""
    s = C.index.to_series(); D = s[(s.dt.to_period('M') != s.shift(-1).dt.to_period('M')).values][:-1]; D = D[D >= '2004-12-15'].index; m = M.reindex(M.index.union(D)).ffill().loc[D]; m = m.where(m.notna(), False).astype(bool); have = C.loc[D].notna().reindex(columns=m.columns, fill_value=False); miss = 1 - (m & have).sum(axis=1) / m.sum(axis=1)
    k = [c for c in m.columns if c in C.columns]; old = C.notna().cumsum().loc[D, k] >= 250; return D, (m[k] & have[k] & old), miss, m.sum(axis=1)
if __name__ == '__main__':
    O, C, M = load(); D, U, miss, size = universe(C, M); K = list(U.columns); S = signals(C[K]); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 260)
    print('每年：名單檔數、找不到價格的比例'); print(pd.DataFrame(dict(檔數=size, 缺=miss)).groupby(D.year).mean().round(3).T.to_string())
    run = lambda W: us.hold(W, O[K], costs.US); w = U.astype(float); w = w.div(w.sum(axis=1), axis=0); base, tb = run(w); spy = (O.SPY.shift(-1) / O.SPY - 1).reindex(base.index).fillna(0); out = {}; tn = {}
    for k, (fam, X) in S.items():
        for n in (20, 50): out[(fam, f'{k} 前{n}')], tn[f'{k} 前{n}'] = run(us.top(X.loc[D].where(U), n))
    A = pd.read_csv(engine.RES / 'P_french.csv').set_index(['因子', '期間']); rows = []; mm = lambda r, a, b: stats.monthly(r.loc[a:b]).mean(); seg = ('2005', '2022'), ('2023', '2024')
    def row(name, r, fam=None, X=None):
        s = stats.split(r); L, V = s['learn'], s['check']; al, t = stats.alpha(r.loc[:'2024'], spy, 252); ab, tb2 = stats.alpha(r.loc[:'2024'], base, 252); d = [mm(r, *q) - mm(base, *q) for q in seg]; z = dict(名稱=name, 學習夏普=L['sharpe'], 驗證夏普=V['sharpe'], 學習每月=L['m_mean'], 驗證每月=V['m_mean'], 學習最深跌=L['mdd'], 驗證最深跌=V['mdd'], 贏平均買_學習=d[0], 贏平均買_驗證=d[1], 扣平均買每年=ab, t平均買=tb2, 扣SPY每年=al, t_SPY=t)
        if X is not None:
            good = min((X.loc[a:b].mean() > 0).mean() for a, b in seg); aok = all(A.loc[(fam, p), '贏大盤'] for p in ('1994–2022', '2023–2024')); z |= dict(賺錢參數=good, 學術資料也贏=aok, 通過=bool(L['sharpe'] > .3 and V['sharpe'] > .5 and V['sharpe'] > L['sharpe'] / 2 and good > .6 and min(d) > 0 and al > 0 and aok))
        rows.append(z); return z
    ok = []
    for fam in ('動能', '低波動', '短期反轉'):
        X = pd.DataFrame({k[1]: r for k, r in out.items() if k[0] == fam}); m = X.mean(axis=1); z = row(f'【{fam}】平均', m, fam, X); ok += [(fam, m)] * z['通過']
        for c in X: row('　' + c, X[c])
    row('對照：同一批平均買', base); rows[-1] |= dict(扣平均買每年=np.nan, t平均買=np.nan); row('SPY', spy); rows[-1] |= dict(扣SPY每年=np.nan, t_SPY=np.nan)
    t = pd.DataFrame(rows)
    if not EXAM:
        t.to_csv(engine.RES / 'P_us_pick.csv', index=False, float_format='%.4f'); print(t.round(3).to_string(index=False)); print('每月換掉', {k: round(v, 2) for k, v in tn.items()}, '平均買', round(tb, 3)); print('通過', [f for f, _ in ok], '平均缺', round(miss.mean(), 3)); pd.DataFrame({k[1]: r for k, r in out.items()} | {'平均買': base, 'SPY': spy}).to_pickle(engine.DATA / 'rets' / 'P_us_pick.pkl')
    else:
        for n, r in ok + [('同一批平均買', base), ('SPY', spy)]: e = stats.split(r)['exam']; print(n, {k: round(e[k], 3) for k in ('m_mean', 'sharpe', 'mdd', 'm_worst')})

"""R 美股大跌後，隔天開盤買台指期。規則：docs/01 第 14 條，跑之前就提交。
用法：python t22_us_drop.py --檢查（只看資料好不好，不算成績）｜（不加，前兩關）｜--exam（前兩關過了才會算第三關）｜--附註"""
import sys; import numpy as np, pandas as pd
import t21_us_lead as Q
from ddqt import engine, stats
x = Q.x; sp = Q.d[Q.d.sym == '^GSPC'].drop_duplicates('date').set_index('date').close.sort_index(); ASIA = {'1321.T': '日本', '069500.KS': '韓國', '2800.HK': '香港'}
P = [(th, h) for th in (-.01, -.015, -.02) for h in (1, 2, 3)]

def drop(idx):
    """每個開盤日看得到的：上次開盤到這次開盤之間，標普 500 一共漲跌多少（美股日期要比當地早一天以上）"""
    j = sp.index.searchsorted(idx - pd.Timedelta(days=1), side='right') - 1; c = np.where(j >= 0, sp.to_numpy()[np.maximum(j, 0)], np.nan); u = np.r_[np.nan, c[1:] / c[:-1] - 1]; u[np.r_[False, np.diff(idx) > np.timedelta64(12, 'D')]] = np.nan; return u

def hold(u, th, h):
    """跌破門檻的那天開盤買，抱 h 個開盤到開盤。抱著時又大跌就重新算"""
    s = pd.Series((u <= th).astype(float)); return s.rolling(h, min_periods=1).max().to_numpy()

def book(idx): u = drop(idx); return pd.DataFrame({f'跌{-th:.1%} 抱{h}天': hold(u, th, h) for th, h in P}, idx)

def etf(k):
    g = E[E.sym == k].drop_duplicates('date').set_index('date').sort_index(); g = g[(g.open > 0) & (g.close > 0) & (g.volume > 0)]; o = g.open; w = pd.Series(g.index, g.index); return g, (o.shift(-1) / o - 1).where((w.shift(-1) - w).dt.days <= 12)   # 不用還原權息的價格：Yahoo 的 1321.T 在 2015 年以前是負數。沒成交的日子拿掉，中間缺超過 12 天的不算

def nw(z, l=10): z = z.dropna(); u = (z - z.mean()).to_numpy(); s = (u @ u + 2 * sum((1 - k / (l + 1)) * (u[k:] @ u[:-k]) for k in range(1, l + 1))) / len(z); return z.mean() / (s / len(z)) ** .5

def trades(q, r):
    """每一次進出（連續抱著算一次）的報酬"""
    q = np.asarray(q) > 0; i = np.cumsum(q & ~np.r_[False, q[:-1]]); return pd.Series(np.log1p(np.asarray(r)))[q].groupby(i[q]).sum().pipe(np.expm1)

q = book(x.index); hb = pd.Series(Q.net(np.ones((len(x), 1)))[:, 0], x.index); net = lambda c=1.: pd.DataFrame(Q.net(q, c), x.index, q.columns)
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True, 'display.width', 250, 'display.max_columns', 30); f = engine.DATA / 'yahoo' / 'asia.pkl'; E = pd.read_pickle(f)
    if '--檢查' in sys.argv:
        for k, n in ASIA.items():
            g, r = etf(k); g, r = g.loc[:'2024'], r.loc[:'2024']; pc = g.close.shift(1); y = lambda s: s.groupby(s.index.year).mean().round(3).to_dict()
            print(n, k, g.index[0].date(), g.index[-1].date(), len(g), '天；開盤等於前一天收盤', round((g.open == pc).mean(), 3), '；開盤超出高低點', round(((g.open > g.high * 1.0001) | (g.open < g.low * .9999)).mean(), 4), '；開盤高低收全一樣', round(((g.open == g.close) & (g.high == g.low)).mean(), 4), '；單日漲跌超過 12%', int((r.abs() > .12).sum()), '；和標普前一晚的跳空相關', round(pd.Series(drop(g.index), g.index).corr(g.open / pc - 1), 3)); print('   每年「開盤等於前一天收盤」', y((g.open == pc) * 1.))
        sys.exit()
    N = net(); r = N.mean(axis=1); H = engine.Log('R_us_drop'); [H.add(c, N[c]) for c in N]; H.save(show=False); a, t = stats.alpha(r.loc['2010':'2024'], hb.loc['2010':'2024'], 252); ok1 = a > 0 and t > 2; out = [dict(關='一 台指期 2010–2024', 每年多=a, t值=t, 過=ok1)]
    skip = set(sys.argv[sys.argv.index('--拿掉') + 1].split(',')) if '--拿掉' in sys.argv else set(); Z = {}
    for k, n in ASIA.items():
        if k in skip: continue
        g, o = etf(k); o = o.loc[:'2024']; m = book(o.index).mean(axis=1) * o; d = pd.concat([m, o], axis=1).dropna(); be = np.cov(d.T)[0, 1] / d.iloc[:, 1].var(); Z[n] = m - be * o; a, t = stats.alpha(m, o, 252); out.append(dict(關=f'　{n}', 每年多=a, t值=t, 過=a > 0))
    z = pd.DataFrame(Z).mean(axis=1); t = nw(z); ok2 = len(Z) >= 2 and t > 2 and sum(v.mean() > 0 for v in Z.values()) >= 2; out.append(dict(關='二 三個市場合起來', 每年多=z.mean() * 252, t值=t, 過=ok2))
    if '--exam' in sys.argv and ok1 and ok2:
        e = r.loc['2025':]; a, t = stats.alpha(e, hb.loc['2025':], 252); w = pd.concat([trades(q[c].loc['2025':], N[c].loc['2025':]) for c in N]); out.append(dict(關='三 台指期 2025–2026', 每年多=a, t值=t, 過=bool(a > 0 and w.mean() > 0), 平均每次=w.mean(), 次數=len(w) / len(P)))
    o = pd.DataFrame(out); o.to_csv(engine.RES / ('R_exam.csv' if '--exam' in sys.argv else 'R_before_exam.csv'), index=False, float_format='%.4f'); print(o.round(4).to_string(index=False)); end = '2026' if '--exam' in sys.argv and ok1 and ok2 else '2024'
    T = pd.DataFrame([dict(做法=c, 次數=len(v), 平均每次=v.mean(), 賺的比例=(v > 0).mean(), 最慘一次=v.min(), 抱著的天數比例=(q[c].loc['2010':'2024'] > 0).mean()) for c in N for v in [trades(q[c].loc['2010':'2024'], N[c].loc['2010':'2024'])]]); T.to_csv(engine.RES / 'R_trades.csv', index=False, float_format='%.4f'); print('台指期 2010–2024，扣成本'); print(T.round(4).to_string(index=False))
    if '--附註' in sys.argv:
        g = lambda s, i='2010', j='2024': dict(zip(('每年多', 't值'), stats.alpha(s.loc[i:j], hb.loc[i:j], 252))); no = lambda s: s[~s.index.year.isin([2008, 2020])]
        n = pd.DataFrame({'2010–2024': g(r), '成本加倍': g(net(2.).mean(axis=1)), '成本 3 倍': g(net(3.).mean(axis=1)), '拿掉 2020': dict(zip(('每年多', 't值'), stats.alpha(no(r).loc['2010':'2024'], no(hb).loc['2010':'2024'], 252))), '1998–2009': g(r, '1998', '2009')}).T; n.to_csv(engine.RES / 'R_notes.csv', float_format='%.4f'); print(n.round(4)); y = pd.DataFrame({'做法': r, '買了放著': hb}).loc[:end]; print(y.groupby(y.index.year).apply(lambda s: (1 + s).prod() - 1).round(3).T.to_string()); s = {k: stats.report(r.loc[i:j]) for k, (i, j) in {'2010–2024': ('2010', '2024')}.items()}; print({k: {a: round(b, 4) for a, b in v.items()} for k, v in s.items()})

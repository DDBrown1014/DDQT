"""K 中文教學影片（B 站等）最常教的策略。規則用公開的標準版本，參數用教學的預設值再加上左右各一組。
只有日線的開高低收：同一天上下兩邊都碰到時，不知道先後，取比較差的那個結果。R-Breaker 只測突破那一半，反轉那一半需要分鐘資料。"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import tx, costs, engine
x = tx.tx(); T = pd.DataFrame(dict(o=x.open, h=x.high, l=x.low, c=x.close, px=x.px, hi=x.hi, lo=x.lo, r=x.roo)); T['same'] = x.k == x.k.shift()
B = engine.DATA / 'binance' / 'um_1d.pkl'; b = pd.read_pickle(B) if B.exists() else None; MK = {'台指期': (T, costs.TX, 252)}
for s in ('BTCUSDT', 'ETHUSDT') if B.exists() else ():   # 紙上交易不碰幣，沒有這份資料
    q = b[b.sym == s].copy(); q.index = pd.to_datetime(q.t.where(q.t < 1e14, q.t // 1000), unit='ms').dt.normalize(); q = q[~q.index.duplicated()].sort_index()
    MK[s[:3]] = (pd.DataFrame(dict(o=q.o, h=q.h, l=q.l, c=q.c, px=q.c, hi=q.h, lo=q.l, r=q.o.shift(-1) / q.o - 1)), costs.PERP_BIG, 365)
def intraday(d, up, dn, cost):
    """開盤後碰到 up 買進、碰到 dn 放空，收盤出場"""
    a, z = np.maximum(up, d.o), np.minimum(dn, d.o); hu, hd = d.h >= up, d.l <= dn; L, Sx = d.c / a - 1, 1 - d.c / z; both = pd.concat([(z / a - 1) + Sx, (1 - a / z) + L], axis=1).min(axis=1)
    r = pd.Series(0., d.index); r[hu & ~hd] = (L - 2 * cost)[hu & ~hd]; r[hd & ~hu] = (Sx - 2 * cost)[hd & ~hu]; r[hu & hd] = (both - 4 * cost)[hu & hd]; return r.where(up.notna()).clip(lower=-1)
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
logs = {}
for m, (d, cost, ann) in MK.items():
    K = logs.setdefault(ann, engine.Log(f'K_bili_{ann}', ann)); run = lambda n, p: K.add(f'{m} {n}', engine.run(p, d.r, cost)); add = lambda n, r: K.add(f'{m} {n}', r)
    run('對照：買了放著', pd.Series(1., d.index)); f = d.c / d.px; ph, pl, pc = (d.hi.shift(1) * f, d.lo.shift(1) * f, d.px.shift(1) * f)   # 昨天的價格換算到今天的合約
    for n in (2, 4, 10):
        for k in (.3, .5, .7):
            g = np.maximum(d.hi.rolling(n).max() - d.px.rolling(n).min(), d.px.rolling(n).max() - d.lo.rolling(n).min()).shift(1) * f; add(f'Dual Thrust N={n} K={k}', intraday(d, d.o + k * g, d.o - k * g, cost))
    add('菲阿里四價', intraday(d, ph, pl, cost)); p = (ph + pl + pc) / 3; add('R-Breaker 突破', intraday(d, ph + 2 * (p - pl), pl - 2 * (ph - p), cost))
    lo, hi = d.lo, d.hi
    for n in (14, 18, 24):
        beta = lo.rolling(n).cov(hi) / lo.rolling(n).var(); z = (beta - beta.rolling(600, min_periods=250).mean()) / beta.rolling(600, min_periods=250).std(); s = pd.Series(np.where(z > .7, 1., np.where(z < -.7, 0., np.nan)), d.index).ffill().where(z.notna()); run(f'RSRS N={n}', s.fillna(0)) if s.notna().sum() < 50 else K.add(f'{m} RSRS N={n}', engine.run(s.fillna(0), d.r, cost).loc[s.first_valid_index():])
    e = ema(d.px, 12) - ema(d.px, 26); run('MACD 金叉死叉', np.sign(e - ema(e, 9)).clip(lower=0))
    for a, c in ((5, 20), (10, 30), (20, 60)): run(f'雙均線 {a}/{c}', (d.px.rolling(a).mean() > d.px.rolling(c).mean()).astype(float))
    mu, sd = d.px.rolling(20).mean(), d.px.rolling(20).std(); run('布林下軌買 中軌賣', pd.Series(np.where(d.px < mu - 2 * sd, 1., np.where(d.px > mu, 0., np.nan)), d.index).ffill().fillna(0)); run('布林上軌突破買 中軌賣', pd.Series(np.where(d.px > mu + 2 * sd, 1., np.where(d.px < mu, 0., np.nan)), d.index).ffill().fillna(0))
    dx = d.px.diff(); rs = dx.clip(lower=0).ewm(alpha=1 / 14).mean() / (-dx.clip(upper=0)).ewm(alpha=1 / 14).mean(); q = 100 - 100 / (1 + rs); run('RSI 30買 70賣', pd.Series(np.where(q < 30, 1., np.where(q > 70, 0., np.nan)), d.index).ffill().fillna(0))
    tr = pd.concat([hi - lo, (hi - d.px.shift()).abs(), (lo - d.px.shift()).abs()], axis=1).max(axis=1).ewm(alpha=1 / 10).mean().to_numpy(); mid = ((hi + lo) / 2).to_numpy(); px = d.px.to_numpy(); u, w, st = mid + 3 * tr, mid - 3 * tr, np.ones(len(px))
    for i in range(1, len(px)):
        u[i] = min(u[i], u[i - 1]) if px[i - 1] <= u[i - 1] else u[i]; w[i] = max(w[i], w[i - 1]) if px[i - 1] >= w[i - 1] else w[i]; st[i] = 1 if px[i] > u[i - 1] else 0 if px[i] < w[i - 1] else st[i - 1]
    run('SuperTrend 10,3', pd.Series(st, d.index))
    for g in (.03, .05, .1):   # 網格：先買一半，每跌 g 加一成、每漲 g 減一成，最多滿倉、最少空手
        pos, last, out = .5, px[0], []
        for v in px:
            while v <= last * (1 - g) and pos < 1: pos, last = min(1, pos + .1), last * (1 - g)
            while v >= last * (1 + g) and pos > 0: pos, last = max(0, pos - .1), last * (1 + g)
            if pos >= 1 and v < last or pos <= 0 and v > last: last = v if abs(v / last - 1) > g else last
            out.append(pos)
        run(f'網格 每{g:.0%}一格', pd.Series(out, d.index))
for K in logs.values(): K.save()

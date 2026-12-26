"""15 分鐘 K 線的訊號和逐筆模擬。訊號只寫「做多」，做空就把價格上下顛倒再用同一套，保證兩邊規則一樣"""
import numpy as np, pandas as pd
from numba import njit

@njit(cache=True)
def trades(o, h, l, c, sig, stop, tgt, hold):
    """sig[t] 收盤成立 → t+1 開盤買。先檢查停損再檢查停利；跳空越過停損，用開盤價出場。回傳 進場、出場、報酬、R"""
    t, n, m = 0, len(o), 0; E, X, G, R = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n)
    while t < n - 2:
        if sig[t] and stop[t] < o[t + 1] < tgt[t]:
            e, a = t + 1, o[t + 1]; x, j = c[min(e + hold, n - 1)], min(e + hold, n - 1)
            for k in range(e, min(e + hold, n)):
                if l[k] <= stop[t]: x, j = min(stop[t], o[k]), k; break
                if h[k] >= tgt[t]: x, j = max(tgt[t], o[k]) if k > e else tgt[t], k; break
            E[m] = e; X[m] = j; G[m] = (x - a) / abs(a); R[m] = (x - a) / (a - stop[t]); m += 1; t = j
        else: t += 1
    return E[:m], X[:m], G[:m], R[:m]

@njit(cache=True)
def pivots(h, l, n, gap):
    """轉折點：左右各 n 根都沒有更高（更低）才算，所以第 i 根的轉折要到第 i+n 根收盤才知道。高低交替；同一邊再出現就留比較極端的。
    回傳每一根 K 棒當下看得到的最近 6 個轉折（0 是最新的）：價格、位置，以及最新那個是高（1）還是低（-1）、是不是剛確認"""
    N, K = len(h), 6; P, I = np.full((N, K), np.nan), np.full((N, K), -1); T, new = np.zeros(N), np.zeros(N, np.bool_); p, q, ty = np.full(K, np.nan), np.full(K, -1), 0
    for t in range(2 * n, N):
        i = t - n; hi = lo = True
        for k in range(i - n, t + 1):
            if h[k] > h[i]: hi = False
            if l[k] < l[i]: lo = False
        for s, on, v in ((1, hi, h[i]), (-1, lo, l[i])):
            if not on or (hi and lo): continue
            if s == ty:
                if (v - p[0]) * s > 0: p[0], q[0] = v, i; new[t] = True
            elif q[0] < 0 or i - q[0] >= gap:
                for k in range(K - 1, 0, -1): p[k], q[k] = p[k - 1], q[k - 1]
                p[0], q[0], ty = v, i, s; new[t] = True
        P[t], I[t], T[t] = p, q, ty
    return P, I, T, new

ema = lambda x, n: pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()
roll = lambda x, n, f: getattr(pd.Series(x).rolling(n), f)().to_numpy()
def lag(x, k=1): y = np.roll(x, k).astype(float); y[:k] = np.nan; return y
def atr(h, l, c, n=14): p = lag(c); return ema(np.fmax(h - l, np.fmax(abs(h - p), abs(l - p))), 2 * n - 1)

def signals(o, h, l, c, tm):
    """回傳 {名稱: (訊號, 停損價, 停利價或 None)}；停利 None 的，由外面用停損的 1、2、3 倍去設"""
    A = atr(h, l, c); S = {}; cross = lambda x: (c > x) & (lag(c) <= lag(x)); up = c > o
    P, I, T, new = pivots(h, l, 8, 5); L0 = np.where(T < 0, P[:, 0], P[:, 1]); H0 = np.where(T > 0, P[:, 0], P[:, 1]); low, high = T < 0, T > 0
    with np.errstate(all='ignore'):
        S['支撐壓力 反彈'] = ((l <= L0 + .1 * A) & (c > L0) & up, L0 - A, None)
        S['支撐壓力 突破'] = ((c > H0) & (lag(c) <= H0), c - 1.5 * A, None)
        S['趨勢線 123 法則'] = (low & (P[:, 0] > P[:, 2]) & (P[:, 1] < P[:, 3]) & (c > P[:, 1]) & (lag(c) <= P[:, 1]), P[:, 0] - .1 * A, None)
        leg = P[:, 0] - P[:, 1]; big = high & (leg > 3 * A)
        for r in (.5, .618, .786): z = P[:, 0] - r * leg; S[f'斐波那契 回撤{r}'] = (big & (l <= z) & (lag(l) > z) & (c > P[:, 1]), P[:, 1] - .2 * A, P[:, 0])
        m, sd = roll(c, 20, 'mean'), roll(c, 20, 'std'); S['布林帶 碰下軌做反彈'] = ((l < m - 2 * sd) & (c > m - 2 * sd) & up, c - 1.5 * A, m)
        bw = sd / abs(m); S['布林帶 縮口後突破'] = (cross(m + 2 * sd) & (lag(bw) <= pd.Series(bw).rolling(200).quantile(.2).to_numpy()), c - 1.5 * A, None)
        S['型態 W 底'] = (low & (abs(P[:, 0] - P[:, 2]) < .5 * A) & (c > P[:, 1]) & (lag(c) <= P[:, 1]), np.fmin(P[:, 0], P[:, 2]) - .1 * A, P[:, 1] + (P[:, 1] - np.fmin(P[:, 0], P[:, 2])))
        S['型態 頭肩底'] = (low & (P[:, 2] < P[:, 0] - .5 * A) & (P[:, 2] < P[:, 4] - .5 * A) & (abs(P[:, 0] - P[:, 4]) < 1.5 * A) & (c > np.fmax(P[:, 1], P[:, 3])) & (lag(c) <= np.fmax(P[:, 1], P[:, 3])), P[:, 0] - .1 * A, None)
        e = {n: ema(c, n) for n in (9, 20, 21, 50, 100, 200)}; S['均線 9/21 黃金交叉'] = ((e[9] > e[21]) & (lag(e[9]) <= lag(e[21])), c - 2 * A, None); S['均線 20/50 黃金交叉'] = ((e[20] > e[50]) & (lag(e[20]) <= lag(e[50])), c - 2 * A, None)
        S['均線 多頭排列回檔'] = ((e[20] > e[50]) & (e[50] > e[100]) & (l <= e[20]) & (c > e[20]) & up, c - 1.5 * A, None)
        X, a, b, cc = P[:, 3], P[:, 2], P[:, 1], P[:, 0]; xa = a - X; rb = (a - b) / xa; rc = (cc - b) / (a - b); okh = high & (xa > 3 * A) & (rc > .382) & (rc < .886)
        for nm, lo_, hi_, d in (('Gartley', .568, .668, .786), ('Bat', .382, .5, .886), ('Butterfly', .736, .836, 1.27), ('Crab', .382, .618, 1.618)): D = a - d * xa; S[f'和諧型態 {nm}'] = (okh & (rb > lo_) & (rb < hi_) & (l <= D) & (lag(l) > D), D - .2 * xa, D + .618 * (cc - D))
        Q, J, U, nw = pivots(h, l, 2, 4); hist = ema(c, 12) - ema(c, 26); hist = hist - ema(hist, 9); cs = np.concatenate([[0], np.cumsum(np.where(hist < 0, -hist, 0))]); ar = lambda i, j: cs[np.maximum(J[:, i], 0) + 1] - cs[np.maximum(J[:, j], 0)]
        lo2 = (U < 0) & nw; w0, w1 = ar(0, 1), ar(2, 3); S['纏論 第一類買點（背離）'] = (lo2 & (Q[:, 0] < Q[:, 2]) & (Q[:, 2] < Q[:, 4]) & (Q[:, 1] < Q[:, 3]) & (w0 < w1), Q[:, 0] - .2 * A, None)
        w2 = ar(4, 5); S['纏論 第二類買點'] = (lo2 & (Q[:, 0] > Q[:, 2]) & (Q[:, 2] < Q[:, 4]) & (Q[:, 3] < Q[:, 5]) & (w1 < w2), Q[:, 2] - .2 * A, None)
        zg, zd = np.fmin(Q[:, 3], Q[:, 5]), np.fmax(Q[:, 2], Q[:, 4]); S['纏論 第三類買點'] = (lo2 & (zg > zd) & (Q[:, 1] > zg) & (Q[:, 0] > zg), zg - .2 * A, None)
        S['MACD 背離'] = (low & new & (P[:, 0] < P[:, 2]) & (hist > np.where(I[:, 2] >= 0, hist[np.maximum(I[:, 2], 0)], np.nan)), P[:, 0] - .2 * A, None)
        S['MACD 交叉＋200 均線'] = ((hist > 0) & (lag(hist) <= 0) & (c > e[200]), c - 1.5 * A, None)
        g = l > lag(h, 2) + .3 * A; top, bot = pd.Series(np.where(g, l, np.nan)).ffill(limit=20).to_numpy(), pd.Series(np.where(g, lag(h, 2), np.nan)).ffill(limit=20).to_numpy(); S['SMC 公允價值缺口 FVG'] = (~g & (l <= lag(top)) & (lag(l) > lag(top)) & (c > lag(bot)) & (c > e[200]), lag(bot) - .1 * A, None)
        bos = (c > H0) & (lag(c) <= H0) & (c - lag(c, 3) > 1.5 * A); dn = np.where(c < o, h, np.nan); dl = np.where(c < o, l, np.nan); oh, ol = pd.Series(dn).ffill().to_numpy(), pd.Series(dl).ffill().to_numpy(); zt, zb = (pd.Series(np.where(bos, v, np.nan)).ffill(limit=60).to_numpy() for v in (oh, ol)); S['SMC 訂單塊 OB'] = (~bos & (l <= lag(zt)) & (lag(l) > lag(zt)) & (c > lag(zb)), lag(zb) - .1 * A, None)
        f = lag(l, 2); fr = (f < lag(l, 3)) & (f < lag(l, 4)) & (f < lag(l, 1)) & (f < l); S['均線 20/50/100＋威廉分型'] = (fr & (e[20] > e[50]) & (e[50] > e[100]) & (f < e[20]) & (c > e[100]), np.where(f < e[50], e[100], e[50]) - .1 * A, None)
        ny = tm.tz_localize('UTC').tz_convert('America/New_York'); ld = tm.tz_localize('UTC').tz_convert('Europe/London'); day = pd.Series(ny.date)
        for nm, k, a0, a1, z1 in (('亞洲區間 倫敦突破', ld, 0, 7 * 60, 12 * 60), ('紐約開盤 30 分鐘突破', ny, 570, 600, 14 * 60)):
            mm = k.hour * 60 + k.minute; dd = pd.Series(k.date); box = pd.Series((mm >= a0) & (mm < a1)); hh, ll = pd.Series(h).where(box).groupby(dd).transform('max').to_numpy(), pd.Series(l).where(box).groupby(dd).transform('min').to_numpy(); s = (mm >= a1) & (mm < z1) & (c > hh); s = s & (pd.Series(s).astype(int).groupby(dd).cumsum().to_numpy() == 1); S[nm] = (s, ll, None)
        up_, dn_ = (h + l) / 2 + 3 * A, (h + l) / 2 - 3 * A; st = supertrend(c, up_, dn_); S['SuperTrend 10,3 翻多'] = ((st > 0) & (lag(st) < 0) & (c > e[200]), dn_, None)
        for n in (20, 55): S[f'突破 {n} 根高點'] = ((c > lag(roll(h, n, 'max'))) & (lag(c) <= lag(roll(h, n, 'max'), 2)), c - 2 * A, None)
    return S

@njit(cache=True)
def supertrend(c, u, d):
    u, d = u.copy(), d.copy(); s = np.ones(len(c))
    for i in range(1, len(c)):
        if c[i - 1] <= u[i - 1]: u[i] = min(u[i], u[i - 1])
        if c[i - 1] >= d[i - 1]: d[i] = max(d[i], d[i - 1])
        s[i] = 1 if c[i] > u[i - 1] else -1 if c[i] < d[i - 1] else s[i - 1]
    return s

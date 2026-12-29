"""多週期事件：大週期（1h、4h）找結構，15 分鐘找進場。所有條件都只用當下已經收完的 K 棒（docs/01 第 18 條）"""
import numpy as np, pandas as pd
from numba import njit
from ddqt import intraday as D

def up(d, tf): return d.resample(tf).agg(dict(o='first', h='max', l='min', c='last')).dropna()
def asof(small, big, tf):
    """每一根 15 分鐘 K 棒收盤時，最近一根已經收完的大週期 K 棒是第幾根；沒有就是 -1"""
    return big.index.searchsorted(small.index + pd.Timedelta('15min') - pd.Timedelta(tf), side='right') - 1

def center(H, L):
    """最近四個轉折點圍出來的區間：上沿是兩個高點裡較低的，下沿是兩個低點裡較高的。四個都要有，而且上沿高於下沿"""
    P, I, T, new = D.pivots(H, L, 2, 4); hi, lo = np.where(T[:, None] > 0, P[:, [0, 2]], P[:, [1, 3]]), np.where(T[:, None] > 0, P[:, [1, 3]], P[:, [0, 2]]); u, d = hi.min(1), lo.max(1); bad = ~(np.isfinite(P[:, :4]).all(1) & (u > d)); u[bad] = d[bad] = np.nan
    return u, d

@njit(cache=True)
def third(o, h, l, c, brk, U, Dn, A, W, depth, leave):
    """突破上沿的事件（大週期 K 棒收盤站上），和後來的回踩。每個區間、每個方向只算第一次突破。
    回傳 突破那根、上沿、下沿、ATR、結果（1 回踩守住、0 先碰回上沿、-1 時間到都沒等到）、回踩確認那根"""
    n = len(c); m = 0; E = np.zeros((n // 4 + 10, 6)); lu = ld = np.nan
    for i in range(1, n - 2):
        if not brk[i] or (U[i] == lu and Dn[i] == ld): continue
        lu, ld = U[i], Dn[i]; top = h[i]; res, k = -1, min(i + W, n - 2)
        for j in range(i + 1, min(i + W, n - 2) + 1):
            if l[j] <= lu: res, k = 0, j; break
            top = max(top, h[j])
            if j >= i + 3 and top - lu >= leave * A[i] and l[j - 1] <= top - depth * (top - lu) and l[j - 1] < l[j - 2] and l[j - 1] < l[j] and h[j - 1] < h[j - 2] and h[j - 1] < h[j] and c[j] > o[j]: res, k = 1, j; break
        E[m, 0], E[m, 1], E[m, 2], E[m, 3], E[m, 4], E[m, 5] = i, lu, ld, A[i], res, k; m += 1
    return E[:m]

def events(d, tf, sign, W=20, depth=.382, leave=1.):
    """sign=-1 就把價格上下顛倒，做空用同一套規則。回傳事件表和（顛倒後的）15 分鐘價格"""
    b = up(d, tf); o, h, l, c = (x.to_numpy(float) for x in ((d.o, d.h, d.l, d.c) if sign > 0 else (-d.o, -d.l, -d.h, -d.c))); H, L, C = (x.to_numpy(float) for x in ((b.h, b.l, b.c) if sign > 0 else (-b.l, -b.h, -b.c)))
    j = asof(d, b, tf); ok = j >= 0; g = lambda x: np.where(ok, x[np.maximum(j, 0)], np.nan); u, dn = center(H, L); n = {'1h': 4, '4h': 16}[tf]; big = {'1h': '4h', '4h': '1D'}[tf]; B = up(d, big); C2 = B.c.to_numpy(float) * sign; tr = C2 > D.roll(C2, 20, 'mean'); k = asof(d, B, big)
    brk = ok & (np.r_[-1, j[:-1]] != j) & (g(C) > g(u)) & (g(D.lag(C)) <= g(u))   # 這一根 15 分鐘收盤時，大週期剛好也收盤
    e = pd.DataFrame(third(o, h, l, c, brk, g(u), g(dn), g(D.atr(H, L, C)), W * n, depth, leave), columns=['i', 'U', 'D', 'A', 'res', 'k']).astype(dict(i=int, res=int, k=int)); e['tr_i'] = (tr[np.maximum(k, 0)] & (k >= 20))[e.i]; e['tr_k'] = (tr[np.maximum(k, 0)] & (k >= 20))[e.k]; return e, (o, h, l, c)

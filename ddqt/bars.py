"""15 分鐘逐筆模擬的修正版（docs/01 第 17 條）。舊版 intraday.trades、grid.grid 不動，因為黃金 2010–2020 的考題指定用舊版"""
import numpy as np
from numba import njit

@njit(cache=True)
def trades(o, h, l, c, sig, stop, tgt, hold, a, b):
    """只看第 a 到 b-1 根，段末還沒出場的用最後一根收盤平掉。hold 含進場那根，最後一根也先檢查停損停利。
    回傳 進場、出場、報酬、風險（進場到停損的距離，占進場價的比例）、原因（0 停損、1 停利、2 到期、3 段末）"""
    t, m, n = a, 0, len(o); E, X, W = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64); G, K = np.zeros(n), np.zeros(n)
    while t < b - 1:
        if sig[t] and stop[t] < o[t + 1] < tgt[t]:
            e = t + 1; p = o[e]; j = min(e + hold, b) - 1; x = c[j]; w = 2 if e + hold <= b else 3
            for k in range(e, j + 1):
                if l[k] <= stop[t]: x, j, w = min(stop[t], o[k]), k, 0; break
                if h[k] >= tgt[t]: x, j, w = max(tgt[t], o[k]), k, 1; break
            E[m] = e; X[m] = j; W[m] = w; G[m] = (x - p) / abs(p); K[m] = (p - stop[t]) / abs(p); m += 1; t = j
        else: t += 1
    return E[:m], X[:m], G[:m], K[:m], W[:m]

@njit(cache=True)
def pairs(o, h, l, c, fund, R, g, L, mode, stop, mk, tk):
    """網格重寫一次，每一格各記一筆帳，用來核對 grid.grid。回傳 期末權益、第幾根爆倉、一買一賣配成對的淨利（扣掉兩邊手續費）、配成幾對、舊算法的「網格利潤」。
    一開始用市價買（賣）的那幾格，第一次平掉不算配對"""
    r = 1 + g; N = max(2, int(round(np.log((1 + R) / (1 - R)) / np.log(r)))); E = 1.; live = False; net = old = 0.; cnt = 0; C = Q = q = 0.; i = 0; ln = np.zeros(N + 1); at = np.zeros(N + 1); sd = np.zeros(N + 1)
    for t in range(len(o)):
        if not live:
            p = o[t]; ln = p * (1 - R) * r ** np.arange(N + 1); i = min(N, max(0, int(round(np.log(1 / (1 - R)) / np.log(r))))); q = E * L / (N * p); at[:] = 0.; sd[:] = 0.; Q = 0.
            for k in range(1, N + 1):   # 第 k 格在 ln[k-1] 和 ln[k] 之間。做多：上面每一格先買好；做空：下面每一格先賣好
                if mode == 1 and k > i: sd[k] = 1.; Q += q
                if mode == -1 and k <= i: sd[k] = -1.; Q -= q
            C = E - Q * p - abs(Q) * p * tk; live = True
        C -= Q * o[t] * fund[t]; up = c[t] >= o[t]
        for s in range(4):
            P = o[t] if s == 0 else c[t] if s == 3 else (l[t] if (s == 1) == up else h[t]); X = 0.
            if stop and mode != -1 and P <= ln[0] / r: X = o[t] if s == 0 else ln[0] / r
            if stop and mode != 1 and P >= ln[N] * r: X = o[t] if s == 0 else ln[N] * r
            while i < N and ln[i + 1] <= P:
                i += 1; v = ln[i]; C += q * v * (1 - mk); Q -= q; old += q * (v - ln[i - 1])
                if sd[i] > 0:
                    if at[i] > 0: net += q * (v - at[i]) - q * (v + at[i]) * mk; cnt += 1
                    sd[i] = 0.; at[i] = 0.
                else: sd[i] = -1.; at[i] = v
            while i > 0 and ln[i - 1] >= P:
                v = ln[i - 1]; C -= q * v * (1 + mk); Q += q
                if sd[i] < 0:
                    if at[i] > 0: net += q * (at[i] - v) - q * (v + at[i]) * mk; cnt += 1
                    sd[i] = 0.; at[i] = 0.
                else: sd[i] = 1.; at[i] = v
                i -= 1
            if abs(Q) < q * 1e-6: Q = 0.
            Y = X if X > 0 else P
            if Q != 0 and C + Q * Y <= .01 * abs(Q) * Y: return 0., t, net, cnt, old
            if X > 0: C += Q * X - abs(Q) * X * tk; Q = 0.
            if X > 0 or (Q == 0 and mode != 0): E = C; live = False; break
        if not live and E <= 0: return 0., t, net, cnt, old
    return C + Q * c[-1], -1, net, cnt, old

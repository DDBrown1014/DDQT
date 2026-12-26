"""網格和馬丁格爾。帳戶從 1 元開始，每根 K 棒照「收漲先跌再漲、收跌先漲再跌」走一遍，碰到掛單就成交。
回傳每天結束時的淨值（含還沒賣掉的浮動盈虧）。交易所機器人的畫面常把「網格利潤」和「浮動盈虧」分開，只看前者一定是賺的。"""
import numpy as np
from numba import njit
MM = .01   # 維持保證金：權益剩不到部位的 1% 就爆倉

@njit(cache=True)
def target(mode, q, i, N, i0): return q * (N - i) if mode == 1 else -q * i if mode == -1 else q * (i0 - i)

@njit(cache=True)
def grid(o, h, l, c, fund, day, R, g, L, mode, stop, mk, tk, cl, cs):
    """mode：1 做多、0 中性、-1 做空。stop：1 出界就停損重開、0 等它回來。mk、tk：掛單、市價的單邊成本。cl、cs：多、空每根 K 棒的利息"""
    eq = np.zeros(day[-1] + 1); E = 1.; live = False; dead = -1; r = 1 + g; N = max(2, int(round(np.log((1 + R) / (1 - R)) / np.log(r)))); C = 0.; Q = 0.; q = 0.; i = i0 = 0; lines = np.zeros(N + 1); won = 0.; fills = 0; resets = 0
    for t in range(len(o)):
        if dead >= 0: eq[day[t]] = 0.; continue
        if not live:
            p = o[t]; lines = p * (1 - R) * r ** np.arange(N + 1); i = i0 = min(N, max(0, int(round(np.log(1 / (1 - R)) / np.log(r))))); q = E * L / (N * p); Q = target(mode, q, i, N, i0); C = E - Q * p - abs(Q) * p * tk; live = True
        C -= Q * o[t] * fund[t] + abs(Q) * o[t] * (cl if Q > 0 else cs); up = c[t] >= o[t]
        for k in range(4):
            P = o[t] if k == 0 else c[t] if k == 3 else (l[t] if (k == 1) == up else h[t]); X = 0.
            if stop and mode != -1 and P <= lines[0] / r: X = o[t] if k == 0 else lines[0] / r
            if stop and mode != 1 and P >= lines[N] * r: X = o[t] if k == 0 else lines[N] * r
            while i < N and lines[i + 1] <= P: i += 1; n = target(mode, q, i, N, i0); C -= (n - Q) * lines[i] + abs(n - Q) * lines[i] * mk; Q = n; won += q * (lines[i] - lines[i - 1]); fills += 1
            while i > 0 and lines[i - 1] >= P: i -= 1; n = target(mode, q, i, N, i0); C -= (n - Q) * lines[i] + abs(n - Q) * lines[i] * mk; Q = n; fills += 1
            Y = X if X > 0 else P
            if Q != 0 and C + Q * Y <= MM * abs(Q) * Y: dead = t; break
            if X > 0: C += Q * X - abs(Q) * X * tk; Q = 0.; resets += 1
            if X > 0 or (Q == 0 and mode != 0): E = C; live = False; break
        if dead < 0 and not live and E <= 0: dead = t
        eq[day[t]] = 0. if dead >= 0 else C + Q * c[t]
    return eq, dead, won, fills, resets

@njit(cache=True)
def martin(o, h, l, c, fund, day, d, m, L, mk, tk, cl, adds=6):
    """馬丁格爾：先買一份，每跌 d 再買 m 倍，最多加 adds 次。回到均價以上 d 全部賣掉，下一根重來。不停損"""
    eq = np.zeros(day[-1] + 1); E = 1.; live = False; dead = -1; S = 0.
    for k in range(adds + 1): S += m ** k
    C = Q = b = p0 = cost = 0.; n = 0; wins = 0
    for t in range(len(o)):
        if dead >= 0: eq[day[t]] = 0.; continue
        if not live: p0 = o[t]; b = E * L / S; Q = b / p0; cost = b; C = E - b - b * tk; n = 0; live = True
        C -= Q * o[t] * (fund[t] + cl); up = c[t] >= o[t]
        for k in range(4):
            P = o[t] if k == 0 else c[t] if k == 3 else (l[t] if (k == 1) == up else h[t])
            while n < adds and p0 * (1 - d) ** (n + 1) >= P: n += 1; x = p0 * (1 - d) ** n; v = b * m ** n; Q += v / x; cost += v; C -= v + v * mk
            T = cost / Q * (1 + d)
            if P >= T: C += Q * T * (1 - mk); Q = 0.; E = C; live = False; wins += 1; break
            if C + Q * P <= MM * Q * P: dead = t; break
        eq[day[t]] = 0. if dead >= 0 else C + Q * c[t]
    return eq, dead, wins

"""五項影片研究可不可行：只數機會有幾次、停損多寬、成本占多少，不算賺賠。只看 2020–2024 年。停損用各項最直接的防守位"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import t9_m15 as t9
from ddqt import engine, intraday as D, multi
MK = {'BTC': .0008, 'ETH': .0008, 'SOL': .0008, 'PAXG': 1e-4, 'EUR': .5e-4}
def load(m): d = pd.read_pickle(engine.DATA / 'm15' / f'{m}.pkl')[list('ohlc')] if m in ('BTC', 'ETH', 'SOL') else t9.load(m)[list('ohlc')]; return d.loc[:'2024']
def count(m):
    d = load(m); out = []; add = lambda n, tf, t, stop, px: out.append(pd.DataFrame(dict(項目=n, 週期=tf, 市場=m, t=t, 停損=np.abs(np.asarray(px) - np.asarray(stop)) / np.abs(px))))
    for tf in ('1h', '4h'):
        b = multi.up(d, tf)
        for s in (1, -1):
            e, (o, h, l, c) = multi.events(d, tf, s); mid = (e.U + e.D) / 2; add('1 突破（全部）', tf, d.index[e.i], mid, o[e.i + 1]); q = e[e.res == 1]; add('1 回踩守住', tf, d.index[q.k], (q.U + q.D) / 2, o[q.k + 1]); q = e[e.res == 0]; add('1 先碰回上沿（等回踩就不買）', tf, d.index[q.k], (q.U + q.D) / 2, o[q.i + 1]); q = e[e.res == -1]; add('1 一直沒回踩（等回踩會錯過）', tf, d.index[q.i], (q.U + q.D) / 2, o[q.i + 1]); q = e[(e.res == 1) & e.tr_k]; add('1 回踩守住＋大週期同向', tf, d.index[q.k], (q.U + q.D) / 2, o[q.k + 1])
            O, H, L, C = (x.to_numpy(float) for x in ((b.o, b.h, b.l, b.c) if s > 0 else (-b.o, -b.l, -b.h, -b.c))); S = D.signals(O, H, L, C, b.index); Q, J, T, new = D.pivots(H, L, 2, 4); A = D.atr(H, L, C); end = b.index + pd.Timedelta(tf)
            sg, st, _ = S['纏論 第二類買點']; w = np.flatnonzero(sg); w = w[w < len(b) - 1]; add('2 二買', tf, end[w], st[w], O[w + 1])
            p, i, ty, nw = D.pivots(h, l, 2, 4); hist = D.ema(c, 12) - D.ema(c, 26); hist = hist - D.ema(hist, 9); cs = np.r_[0, np.cumsum(np.where(hist < 0, -hist, 0))]; keep = []
            for x in w:   # 回撤的最後一段裡，15 分鐘最後兩個低點：更低，但綠柱面積更小
                z = d.index.searchsorted(end[x]) - 1; a0 = d.index.searchsorted(b.index[J[x, 1]]); lo = [(p[z, k], i[z, k], i[z, k + 1]) for k in range(5) if i[z, k + 1] >= a0 and (ty[z] < 0) == (k % 2 == 0)]
                if len(lo) >= 2 and lo[0][0] < lo[1][0] and cs[lo[0][1] + 1] - cs[lo[0][2]] < cs[lo[1][1] + 1] - cs[lo[1][2]]: keep.append(x)
            keep = np.array(keep, int); add('2 二買＋15 分鐘背離', tf, end[keep], st[keep], O[keep + 1])
            sg, st, _ = S['纏論 第一類買點（背離）']; w = np.flatnonzero(sg); w = w[w < len(b) - 1]; add('5 一買', tf, end[w], st[w], O[w + 1]); w = w[C[w] > Q[w, 2]]; add('5 一買＋收復前低', tf, end[w], st[w], O[w + 1])
            P, I, Ty, _ = D.pivots(H, L, 8, 5); h1, h2 = np.where(Ty > 0, P[:, 0], P[:, 1]), np.where(Ty > 0, P[:, 2], P[:, 3]); z1, z0 = np.fmax(h1, h2), np.minimum(h1, h2); near = (np.abs(h1 - h2) < A) & np.isfinite(h1 + h2); brk = near & (C > z1) & (D.lag(C) <= z1); r = []; seen = None; bw = np.flatnonzero(brk); bw = bw[bw < len(b) - 1]
            f = [x for n, x in enumerate(bw) if n == 0 or z1[x] != z1[bw[n - 1]]]; add('3 壓力帶突破（全部）', tf, end[f], z0[f] - .2 * A[f], O[np.array(f, int) + 1])
            for x in f:
                for k in range(x + 1, min(x + 21, len(b) - 1)):
                    if C[k] < z0[x]: break
                    if L[k] <= z1[x] + .1 * A[x] and C[k] > z1[x] and C[k] > O[k]: r.append((k, z0[x] - .2 * A[x])); break
            r = np.array(r).reshape(-1, 2); k = r[:, 0].astype(int); add('3 第一次回測守住', tf, end[k], r[:, 1], O[k + 1])
    for tf in ('15min', '1h', '4h'):
        b = d if tf == '15min' else multi.up(d, tf); end = b.index + pd.Timedelta(tf)
        for s in (1, -1):
            O, H, L, C = (x.to_numpy(float) for x in ((b.o, b.h, b.l, b.c) if s > 0 else (-b.o, -b.l, -b.h, -b.c))); A = D.atr(H, L, C); mb, sd = D.roll(C, 20, 'mean'), D.roll(C, 20, 'std'); ke = D.ema(C, 20); sq = (mb + 2 * sd < ke + 1.5 * A) & (mb - 2 * sd > ke - 1.5 * A); ll, hh = D.roll(L, 9, 'min'), D.roll(H, 9, 'max'); rsv = np.where(hh > ll, (C - ll) / np.where(hh > ll, hh - ll, 1) * 100, 50.); ew = lambda x: pd.Series(x).fillna(50).ewm(alpha=1 / 3, adjust=False).mean().to_numpy(); K = ew(rsv); G = ew(K); J = 3 * K - 2 * G
            e = np.flatnonzero(sq[:-1] & ~sq[1:]) + 1; low = np.minimum(O, C) < mb - 2 * sd; w = e[(e > 30) & (e < len(b) - 8)]; w0 = w[low[w - 1] | (low[w - 2] & sq[w - 2])]; add('4 擠壓結束＋收在帶外', tf, end[w0], L[w0 - 1] - .1 * A[w0], O[w0 + 1]); r = []
            for x in w0:
                if J[x - 1] < 20 or J[x - 2] < 20:
                    for k in range(x, x + 6):
                        if J[k] >= 20: r.append(k); break
            r = np.array(r, int); add('4 再加 KDJ 回到界線內', tf, end[r], np.minimum(L[r], L[r - 1]) - .1 * A[r], O[r + 1])
    return pd.concat(out)
if __name__ == '__main__':
    with ProcessPoolExecutor(4) as ex: t = pd.concat(ex.map(count, MK))
    t['成本R'] = 2 * t.市場.map(MK) / t.停損; t['段'] = np.where(t.t < pd.Timestamp('2023'), '學習', '驗證'); t['組'] = np.where(t.市場.isin(['PAXG', 'EUR']), '黃金歐元', '幣')
    g = t.groupby(['組', '項目', '週期']); r = pd.DataFrame({'學習次數': g.段.apply(lambda x: (x == '學習').sum()), '驗證次數': g.段.apply(lambda x: (x == '驗證').sum()), '停損寬度中位數': g.停損.median(), '成本占風險': g.成本R.median()}); r['驗證段要多賺幾R才看得出來'] = 2 * 1.3 / r.驗證次數.clip(lower=1) ** .5
    r.to_csv(engine.RES / 'V_feasible.csv', float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 200); print(r.round(3).to_string())

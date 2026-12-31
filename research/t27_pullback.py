"""W 家族：趨勢裡的三格網格（docs/01 第 19 條）。一天一天走，和 auto/ 每天執行用同一個 decide()。
用法：python research/t27_pullback.py          學習、驗證
      python research/t27_pullback.py --考試    只有通過才會打開 2025–2026"""
import sys, pathlib, itertools; sys.path[:0] = [str(pathlib.Path(__file__).parents[1])]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from auto.config import Strategy, Risk, Cost
from auto.strategy import Pos, features, decide, size, stop_price, gap_ok
from ddqt import engine, stats
GRID = [dict(n=n, z=z, hold=h) for n, z, h in itertools.product((10, 20), (1., 1.5, 2.), (10, 20))]   # 12 組，用平均判定，不挑最好的
def load(pool, end):
    d = pd.read_pickle(engine.DATA / 'yahoo' / 'us.pkl'); out = {}
    for s in pool:
        q = d[(d.sym == s) & (d.open > 0) & (d.volume > 0) & (d.date <= end)].drop_duplicates('date').set_index('date').sort_index(); q = q.loc['2015-01-06':] if s == '0050.TW' else q   # Yahoo 的 0050 在 2015 年以前分割沒還原
        k = q.adj / q.close; x = pd.DataFrame({c: q[c] * k for c in ('open', 'high', 'low', 'close')}); x['high'] = x.max(axis=1); x['low'] = x.min(axis=1); out[s] = x
    return out
def simulate(D, s=Strategy(), r=Risk(), c=Cost(), start='2010', cost=1., nav0=1e6, stops=True):
    """回傳：每天淨值的漲跌、逐筆交易、每天投入多少"""
    F = {k: features(d, s) for k, d in D.items()}; R = {k: {t: x for t, x in zip(d.index, zip(d.open, d.low, d.close, F[k].itertuples(index=False)))} for k, d in D.items()}; P = {k: Pos() for k in D}; want = {}; C = nav0; nav = peak = nav0; mark = {}; q = dict.fromkeys(D, 0.); paid = {}; led, trades = [], []; locked = False
    class Row:   # 讓 decide() 用同一種寫法讀 pandas 的列和這裡的列
        def __init__(z, t): z.t = t
        def __getattr__(z, k): return getattr(z.t, k)
        def __getitem__(z, k): return getattr(z.t, k)
    def sell(k, px, why, day):
        nonlocal C; p = P[k]; v = q[k] * px; C += v * (1 - cost * c.rate(k, 'sell')); trades.append(dict(標的=k, 進場=paid[k][0], 出場=day, 格數=p.lots, 天數=p.days, 原因=why, 損益=(v * (1 - cost * c.rate(k, 'sell')) - paid[k][1]) / paid[k][2], 報酬=v * (1 - cost * c.rate(k, 'sell')) / paid[k][1] - 1)); q[k] = 0.; P[k] = Pos(wait=why != '回到均線，獲利了結')
    for t in sorted(set().union(*[d.index for d in D.values()])):
        if t < pd.Timestamp(start): continue
        base = nav; dd = nav / peak - 1
        for k in D:
            if t not in R[k]: continue
            o, l, cl, f = R[k][t]; f = Row(f); p = P[k]; w = want.pop(k, None)
            if p.lots: p.days += 1
            if w and w[0] == '賣' and p.lots: sell(k, o, w[1], t)
            elif w and w[0] == '買' and not locked and gap_ok(o, w[2], s):
                if not p.lots:
                    u = size(base, w[2].close, w[2].atr, s, r, .5 if dd <= r.dd_half else 1.); plan = sum(P[j].unit * s.lots * mark.get(j, 0) for j in D if P[j].lots)
                    if plan + u * s.lots * o <= base * r.gross: p.unit, p.first, p.atr = u, o, w[2].atr; paid[k] = [t, 0., base]
                    else: u = 0.
                if p.unit and (not stops or o > stop_price(p, s)): p.lots += 1; p.last = o; q[k] += p.unit; b = p.unit * o * (1 + cost * c.rate(k, 'buy')); C -= b; paid[k][1] += b
            if stops and P[k].lots and l <= stop_price(P[k], s): sell(k, min(o, stop_price(P[k], s)), '停損', t)
            mark[k] = cl; p = P[k]
            if p.wait and f.ready and cl >= f['mean']: p.wait = False
            if f.ready:
                a = decide(p, f, s)
                if a: want[k] = a + (f,)
        nav = C + sum(q[k] * mark.get(k, 0.) for k in D); peak = max(peak, nav); led.append((t, nav / base - 1, 1 - C / nav))
        if nav / peak - 1 <= r.dd_stop and not locked: locked = True; want = {k: ('賣', '帳戶跌太多，全部出清') for k in D if P[k].lots}
        elif locked: want = {k: v for k, v in want.items() if v[0] == '賣'}
    L = pd.DataFrame(led, columns=['date', 'r', '投入']).set_index('date'); return L.r, pd.DataFrame(trades), L.投入, locked
def one(a): g, end, kw = a; s = replace(Strategy(), **g); return simulate(load(s.pool, end), s, **kw)
def family(end, **kw):
    with ProcessPoolExecutor(4) as ex: return list(ex.map(one, [(g, end, kw) for g in GRID]))
def hold(end, start='2010'): D = load(Strategy().pool, end); return pd.DataFrame({k: d.close.pct_change() for k, d in D.items()}).loc[start:].mean(axis=1)
def table(Z, bh, segs):
    X = pd.DataFrame({i: z[0] for i, z in enumerate(Z)}).fillna(0); y = X.mean(axis=1); E = pd.concat([z[2] for z in Z], axis=1).mean(axis=1); rows = {}
    for n, (a, b) in segs.items():
        q = y.loc[a:b]; T = [z[1][(z[1].進場 >= a) & (z[1].進場 < str(int(b) + 1))] for z in Z]; t = pd.concat(T); al, tv = stats.alpha(q, bh.reindex(q.index).fillna(0), 252); h = bh.loc[a:b]
        rows[n] = dict(每月平均=stats.monthly(q).mean(), 一年=(1 + q).prod() ** (252 / len(q)) - 1, 夏普=stats.sharpe(q), 最深跌=stats.maxdd(q), 平均投入=E.loc[a:b].mean(), 一年幾筆=len(t) / len(Z) / (len(q) / 252), 勝率=(t.報酬 > 0).mean(), 平均每筆=t.報酬.mean(), 最慘一筆占淨值=t.損益.min(), 賺的參數=(X.loc[a:b].mean() > 0).mean(), 扣大盤每年=al, t值=tv, 買了放著一年=(1 + h).prod() ** (252 / len(h)) - 1, 買了放著夏普=stats.sharpe(h), 買了放著最深跌=stats.maxdd(h))
    return pd.DataFrame(rows), X
def walk(X, first=2014, last=2024):
    """每年初挑「過去三年夏普最高」的那一組，和 12 組平均比。如果挑選有用，前者應該明顯比較好"""
    pick = pd.concat([X.loc[str(y), X.loc[str(y - 3):str(y - 1)].apply(stats.sharpe).idxmax()] for y in range(first, last + 1)]); a = X.loc[str(first):str(last)].mean(axis=1); I = X.loc[str(first):str(last)]; best = I.apply(stats.sharpe).idxmax(); return pd.Series({'事後挑最好的（偷看答案）': stats.sharpe(I[best]), '每年挑過去最好的': stats.sharpe(pick), '12 組平均': stats.sharpe(a)})
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); SEG = dict(學習=('2010', '2022'), 驗證=('2023', '2024'))
    if '--考試' in sys.argv:
        ok = pd.read_csv(engine.RES / 'W_pullback.csv', index_col=0).loc['通過'].iloc[0]; sys.exit('沒有通過，不打開 2025–2026') if str(ok) != 'True' else None
        t, _ = table(family('2026-11-30'), hold('2026-11-30'), dict(考試=('2025', '2026'))); t.to_csv(engine.RES / 'W_pullback_exam.csv', float_format='%.4f'); print(t.round(4).to_string()); sys.exit()
    Z = family('2024-12-31'); bh = hold('2024-12-31'); t, X = table(Z, bh, SEG); a, b = t.學習, t.驗證
    ok = bool(a.夏普 > .3 and b.夏普 > .5 and b.夏普 > a.夏普 / 2 and min(a.賺的參數, b.賺的參數) > .6 and min(a.平均每筆, b.平均每筆) > 0 and min(a.扣大盤每年, b.扣大盤每年) > 0 and stats.alpha(X.mean(axis=1), bh, 252)[1] > 2); t.loc['通過'] = ok; t.to_csv(engine.RES / 'W_pullback.csv', float_format='%.4f'); print(t.to_string(float_format=lambda v: f'{v:.4f}')); print('整段扣大盤：每年、t 值', [round(v, 4) for v in stats.alpha(X.mean(axis=1), bh, 252)], '鎖住的組數', sum(z[3] for z in Z))
    T = pd.concat(z[1] for z in Z); g = T.groupby('原因').報酬.agg(['size', 'mean']); g['size'] /= len(Z); print(g.round(4).to_string()); g.to_csv(engine.RES / 'W_exits.csv', float_format='%.4f'); print(T.groupby('標的').報酬.agg(['size', 'mean']).round(4).to_string())
    pa = pd.DataFrame([g | dict(學習夏普=stats.sharpe(X[i].loc[:'2022']), 驗證夏普=stats.sharpe(X[i].loc['2023':]), 一年=(1 + X[i]).prod() ** (252 / len(X)) - 1, 最深跌=stats.maxdd(X[i])) for i, g in enumerate(GRID)]); pa.to_csv(engine.RES / 'W_params.csv', index=False, float_format='%.4f'); print(pa.round(3).to_string(index=False)); w = walk(X); w.to_csv(engine.RES / 'W_walk.csv', float_format='%.4f'); print(w.round(2).to_string())
    N = {'原本': X.mean(axis=1)} | {n: pd.DataFrame({i: z[0] for i, z in enumerate(family('2024-12-31', **kw))}).fillna(0).mean(axis=1) for n, kw in {'不算成本': dict(cost=0.), '成本加倍': dict(cost=2.), '拿掉停損': dict(stops=False)}.items()}; n = pd.DataFrame({k: dict(夏普=stats.sharpe(v), 一年=(1 + v).prod() ** (252 / len(v)) - 1, 最深跌=stats.maxdd(v)) for k, v in N.items()}).T; n.to_csv(engine.RES / 'W_notes.csv', float_format='%.4f'); print(n.round(4).to_string())

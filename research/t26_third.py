"""V 家族：突破區間就買，還是等回踩守住再買（docs/01 第 18 條）。只用 2024 年底以前的資料。--新考卷 才讀 2017–2019 的現貨，只給通過的用"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from numba import njit
from ddqt import engine, stats, multi
import t25_feasible as F
SEG = dict(學習=('2020', '2022'), 驗證=('2023', '2024')); HOLD = {'1h': 480, '4h': 960}; COIN = ('BTC', 'ETH', 'SOL')
@njit(cache=True)
def play(o, h, l, c, e, stop, tgt, hold, b):
    """第 e 根開盤買。開盤已經越過停損或停利就不買（回傳 0）。先檢查停損；第 b 根是段末，強制平倉。原因：1 停損、2 停利、3 到期或段末"""
    n = len(e); G = np.zeros(n); X = np.zeros(n, np.int64); W = np.zeros(n, np.int64)
    for i in range(n):
        s, p = e[i], o[min(e[i], len(o) - 1)]
        if s >= b[i] or not stop[i] + abs(p) * 1e-9 < p < tgt[i]: continue   # 開盤剛好等於停損價也不買；小數誤差會讓它看起來高一點點
        j = min(s + hold, b[i]) - 1; x = c[j]; w = 3
        for k in range(s, j + 1):
            if l[k] <= stop[i]: x, j, w = min(stop[i], o[k]), k, 1; break
            if h[k] >= tgt[i]: x, j, w = max(tgt[i], o[k]), k, 2; break
        G[i] = (x - p) / abs(p); X[i] = j; W[i] = w
    return G, X, W
def market(m, d=None):
    d = F.load(m) if d is None else d; seg = np.array([d.index.searchsorted(pd.Timestamp(x)) for x in ('2023', '2025')]); fee = 2 * F.MK.get(m, .0008); out = []; f = pd.Series(0., d.index)
    if m in COIN: q = pd.read_pickle(engine.DATA / 'binance' / 'um_fund.pkl'); q = q[q.sym == m + 'USDT']; f = q.groupby(pd.to_datetime(q.t, unit='ms').dt.floor('15min')).rate.sum().reindex(d.index).fillna(0)
    cf = np.r_[0, np.cumsum(f.to_numpy())]
    for tf in ('1h', '4h'):
        for s in (1, -1):
            e, (o, h, l, c) = multi.events(d, tf, s)
            for name, q, at in (('直接買', e, 'i'), ('等回踩', e[e.res == 1], 'k')):
                x = q[at].to_numpy() + 1; end = seg[np.minimum(np.searchsorted(seg, q.i.to_numpy(), side='right'), 1)] if len(seg) else None; end = np.minimum(end, len(d))
                for sn, st in (('中線', (q.U + q.D).to_numpy() / 2), ('下沿', q.D.to_numpy())):
                    for k in (1, 2, 3):
                        g, y, w = play(o, h, l, c, x, st, q.U.to_numpy() + k * (q.U.to_numpy() - st), HOLD[tf], end); a = w > 0; z = q[a]; r = np.abs(o[x[a]] - st[a]) / np.abs(o[x[a]]); fd = s * (cf[y[a] + 1] - cf[x[a]])   # 開盤那一刻的資金費也算進去，寧可多算
                        out.append(pd.DataFrame(dict(市場=m, 週期=tf, 方向=s, 做法=name, 停損=sn, 倍數=k, 事件=z.i.to_numpy(), 結果=z.res.to_numpy(), 同向=(z.tr_i if at == 'i' else z.tr_k).to_numpy(), t=d.index[z.i], x=d.index[y[a]], g=g[a], 風險=r, 毛R=g[a] / r, R=(g[a] - fee - fd) / r, why=w[a])))
    ev = [multi.events(d, tf, s)[0].assign(市場=m, 週期=tf, 方向=s) for tf in ('1h', '4h') for s in (1, -1)]; ev = pd.concat(ev); ev['t'] = d.index[ev.i]; return pd.concat(out), ev, d.c.groupby(d.index.normalize()).last().pct_change()
def judge(q, bh, segs, nm):
    par = ['週期', '停損', '倍數']; r = {}; S = []
    for s, (a, b) in segs.items():
        z = q[(q.t >= a) & (q.t < str(int(b) + 1))]; day = pd.date_range(pd.Timestamp(a), f'{b}-12-31'); y = (z.groupby(z.x.dt.normalize()).R.sum() / 12 / nm).reindex(day, fill_value=0) * .01; S.append(y)
        r |= {s + '筆數': round(len(z) / 12), s + '勝率': (z.R > 0).mean(), s + '毛R': z.毛R.mean(), s + '每筆R': z.R.mean(), s + '夏普': stats.sharpe(y, 365), s + '賺的參數': (z.groupby(par).R.mean() > 0).mean(), s + '最深跌': stats.maxdd(y)}
    y = pd.concat(S); al, t = stats.alpha(y, bh.reindex(y.index).fillna(0), 365); return r | dict(扣大盤每年=al, t值=t)
def groups(t): return {'直接買': t[t.做法 == '直接買'], '等回踩': t[t.做法 == '等回踩'], '直接買＋大週期同向': t[(t.做法 == '直接買') & t.同向], '等回踩＋大週期同向': t[(t.做法 == '等回踩') & t.同向]}
def compare(t, ev):
    """同一批突破：每一次突破平均賺幾 R（沒買到算 0），誤差用同一週一起算"""
    rows = []; key = ['市場', '週期', '方向', '事件']
    for s, (a, b) in SEG.items():
        e = ev[(ev.t >= a) & (ev.t < str(int(b) + 1))].rename(columns=dict(i='事件')).set_index(key); z = t[(t.t >= a) & (t.t < str(int(b) + 1))]; v = {n: (z[z.做法 == n].groupby(key).R.sum() / 6).reindex(e.index).fillna(0) for n in ('直接買', '等回踩')}; wk = e.t.dt.to_period('W')
        def tv(x): y = (x - x.mean()).groupby(wk.reindex(x.index)).sum(); return x.mean() / ((y ** 2).sum() ** .5 / len(x))
        for n, i in (('全部突破', slice(None)), ('回踩守住的', e.res == 1), ('先碰回上沿的', e.res == 0), ('一直沒回踩的', e.res == -1)):
            A, B = v['直接買'][i] if n != '全部突破' else v['直接買'], v['等回踩'][i] if n != '全部突破' else v['等回踩']; rows.append(dict(段=s, 哪些突破=n, 次數=len(A), 直接買=A.mean(), t直接=tv(A), 等回踩=B.mean(), t回踩=tv(B), 回踩減直接=(B - A).mean(), t差=tv(B - A)))
    return pd.DataFrame(rows)
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 250)
    if '--新考卷' in sys.argv:
        ok = pd.read_csv(engine.RES / 'V_third.csv').query('通過 and 組 == "幣"').做法.tolist(); sys.exit('沒有通過的，不打開新考卷') if not ok else None
        Z = [market(m, pd.read_pickle(engine.DATA / 'm15' / f'{m}_spot_2017.pkl')[list('ohlc')]) for m in ('BTC', 'ETH')]; t = pd.concat(z[0] for z in Z); bh = pd.concat([z[2] for z in Z], axis=1).mean(axis=1); r = pd.DataFrame([dict(做法=k) | judge(groups(t)[k], bh, dict(新考卷=('2017-08-17', '2019')), 2) for k in ok]); r.to_csv(engine.RES / 'V_exam_2017.csv', index=False, float_format='%.4f'); print(r.round(3).to_string(index=False)); sys.exit()
    with ProcessPoolExecutor(4) as ex: Z = list(ex.map(market, F.MK))
    rows = []
    for g, ms in (('幣', COIN), ('黃金歐元（參考）', ('PAXG', 'EUR'))):
        z = [x for m, x in zip(F.MK, Z) if m in ms]; t = pd.concat(x[0] for x in z); bh = pd.concat([x[2] for x in z], axis=1).mean(axis=1); ev = pd.concat(x[1] for x in z)
        for k, q in groups(t).items(): r = judge(q, bh, SEG, len(ms)); rows.append(dict(組=g, 做法=k) | r | dict(通過=bool(r['學習夏普'] > .3 and r['驗證夏普'] > .5 and r['驗證夏普'] > r['學習夏普'] / 2 and min(r['學習賺的參數'], r['驗證賺的參數']) > .6 and r['驗證筆數'] >= 100 and min(r['學習每筆R'], r['驗證每筆R']) > 0 and r['扣大盤每年'] > 0)))
        c = compare(t, ev); c.to_csv(engine.RES / f'V_compare_{"coin" if g == "幣" else "ref"}.csv', index=False, float_format='%.4f'); print(g); print(c.round(3).to_string(index=False))
        if g == '幣': p = t.assign(段=np.where(t.t < pd.Timestamp('2023'), '學習', '驗證')).groupby(['做法', '週期', '停損', '倍數', '段']).R.agg(['size', 'mean']).unstack(); p.to_csv(engine.RES / 'V_params.csv', float_format='%.4f')
    r = pd.DataFrame(rows); r.to_csv(engine.RES / 'V_third.csv', index=False, float_format='%.4f'); print(r.round(3).T.to_string())

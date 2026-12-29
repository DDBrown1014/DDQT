"""Q 用美股漲跌做台指期。規則：docs/01 第 13 條，跑之前就提交。
美股第 t 天收盤是台灣 t+1 天清晨，台指期 t+1 天 8:45 開盤才成交，所以看得到。
用法：python t21_us_lead.py [--exam] [--附註]。要先有 yahoo/lead.pkl（^GSPC ^NDX ^SOX）"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import tx as T, costs, engine, stats
x = T.tx(); d = pd.read_pickle(engine.DATA / 'yahoo' / 'lead.pkl'); NAME = {'^GSPC': '標普', '^NDX': '那斯達克', '^SOX': '費半'}
roll = ((x.k != x.k.shift()) * 2. * costs.TX).to_numpy(); roo, day = x.roo.to_numpy(), x.day.to_numpy()

def rules(c, h, l):
    """A 家族的 13 種順勢規則，1＝往上，-1＝往下"""
    s = {f'均線{n}': np.sign(c - c.rolling(n).mean()) for n in (10, 20, 40, 60, 120, 200)} | {f'過去{n}天報酬': np.sign(c / c.shift(n) - 1) for n in (20, 60, 120, 250)}
    for n in (20, 55, 100): z = pd.Series(np.nan, c.index); z[c >= h.rolling(n).max().shift(1)] = 1; z[c <= l.rolling(n).min().shift(1)] = -1; s[f'突破{n}'] = z.ffill()
    return pd.DataFrame(s).fillna(0)

def seen(s, late=0):
    """每個台指期開盤日，看得到的最後一個美股收盤（日期要比台灣早一天以上）"""
    j = s.index.searchsorted(x.index - pd.Timedelta(days=1), side='right') - 1 - late; return pd.DataFrame(np.where((j >= 0)[:, None], s.to_numpy()[np.maximum(j, 0)], 0.), x.index, s.columns)

def net(q, cost=1., ret=None):
    """q：每天開盤後拿著的部位（一欄一組參數）。回傳每一組扣成本後的每日報酬"""
    q = q.to_numpy() if isinstance(q, pd.DataFrame) else q
    if ret is not None: return q * ret[:, None] - np.abs(q) * 2 * costs.TX * cost   # 只做日盤：每天進出各一次
    return q * roo[:, None] - np.abs(np.diff(q, axis=0, prepend=0)) * costs.TX * cost - np.abs(q) * roll[:, None] * cost

tw = rules(x.px, x.hi, x.lo).shift(1).fillna(0); A = net(tw.clip(lower=0)).mean(axis=1)   # 現在已經有的：台指期順勢 只做多
U, S = {}, {}
for k, n in NAME.items():
    g = d[d.sym == k].drop_duplicates('date').set_index('date').sort_index(); g = g[g.close > 0]
    for c, v in rules(g.close, g.high, g.low).items(): U[f'{n} {c}'] = v
    for m in (1, 2, 3, 5): S[f'{n} 過去{m}天'] = np.sign(g.close / g.close.shift(m) - 1).fillna(0)
start = max(v.index[0] for v in U.values()); U, S = (pd.DataFrame(z).sort_index().ffill().fillna(0) for z in (U, S))

def groups(late=0, cost=1.):
    u, s = seen(U, late), seen(S, late); both = pd.DataFrame({c: (u[c] > 0) & (tw[c.split(' ', 1)[1]] > 0) for c in u}).astype(float)
    return {'Q1 美股順勢 只做多': (u.clip(lower=0), None), 'Q2 美股順勢 多空': (u, None), 'Q3 美股台股都往上才做多': (both, None), 'Q4 美股這幾天漲就做多': (s.clip(lower=0), None), 'Q5 美股這幾天漲跌 多空': (s, None), 'Q6 美股漲跌 只做日盤': (s, day)}

def judge(r, P, b): L, K = (stats.report(r.loc[i:j]) for i, j in (stats.LEARN, stats.CHECK)); good = [(P.loc[i:j].mean() > 0).mean() for i, j in (stats.LEARN, stats.CHECK)]; al, t = stats.alpha(r.loc[:'2024'], b.loc[:'2024'], 252); return L, K, good, al, t

if __name__ == '__main__':
    b = pd.Series(A, x.index); hold = pd.Series(net(np.ones((len(x), 1)))[:, 0], x.index); H = engine.Log('Q_us_lead'); out = []; print('美股資料從', start.date(), '；台指期', x.index[0].date(), x.index[-1].date())
    old = engine.DATA / 'rets' / 'A_tx_trend.pkl'
    if old.exists(): o = pd.read_pickle(old); o = pd.DataFrame({k: v for k, v in o.items() if '只做多' in k}).mean(axis=1); print('和 A 家族原本的結果差', float((o - b).abs().max()))
    for k, (q, ret) in groups().items():
        P = pd.DataFrame(net(q, ret=ret), x.index, q.columns).loc[start:]; r = P.mean(axis=1); [H.add(f'{k[:2]} {c}', P[c]) for c in P]; L, K, good, al, t = judge(r, P, b)
        ok = L['sharpe'] > .3 and K['sharpe'] > .5 and K['sharpe'] > L['sharpe'] / 2 and min(good) > .6; ha, ht = stats.alpha(r.loc[:'2024'], hold.loc[:'2024'], 252)
        z = dict(策略=k, 組數=len(P.T), 學習夏普=L['sharpe'], 驗證夏普=K['sharpe'], 學習每月=L['m_mean'], 驗證每月=K['m_mean'], 學習最深跌=L['mdd'], 驗證最深跌=K['mdd'], 原本標準=ok, 比台指期順勢每年多=al, t值=t, 比買了放著每年多=ha, t值2=ht, 通過=bool(ok and al > 0 and t > 2.64))
        if '--exam' in sys.argv and z['通過']: E = stats.report(r.loc['2025':]); ea, et = stats.alpha(r.loc['2025':], b.loc['2025':], 252); z |= dict(考試夏普=E['sharpe'], 考試每月=E['m_mean'], 考試最深跌=E['mdd'], 考試比順勢每年多=ea, 考試t=et)
        out.append(z)
    for n, r in (('對照：台指期順勢 只做多', b.loc[start:]), ('對照：買了放著', hold.loc[start:])): L, K = (stats.report(r.loc[i:j]) for i, j in (stats.LEARN, stats.CHECK)); out.append(dict(策略=n, 學習夏普=L['sharpe'], 驗證夏普=K['sharpe'], 學習每月=L['m_mean'], 驗證每月=K['m_mean'], 學習最深跌=L['mdd'], 驗證最深跌=K['mdd']))
    H.save(show=False); t = pd.DataFrame(out); t.to_csv(engine.RES / ('Q_exam.csv' if '--exam' in sys.argv else 'Q_before_exam.csv'), index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True, 'display.width', 250, 'display.max_columns', 30); print(t.round(3).to_string(index=False))
    if '--附註' not in sys.argv: sys.exit()
    n = []; G = groups(); m = (x.index >= start) & (x.index < '2025'); rng = np.random.default_rng(7); sh = rng.integers(500, m.sum() - 500, 300); Y = {'2000 年代': ('1999', '2009'), '2010 年代': ('2010', '2019'), '2020–2024': ('2020', '2024')}
    for k, (q, ret) in G.items():
        f = lambda q, c=1.: pd.Series(net(q, c, ret).mean(axis=1), x.index).loc[start:'2024']; real = stats.alpha(f(q), b.loc[:'2024'], 252)[1]; own = (tw[[c.split(' ', 1)[1] for c in q]] > 0).to_numpy()[m] if k[:2] == 'Q3' else 1.; Q = (G['Q1 美股順勢 只做多'][0] if k[:2] == 'Q3' else q).to_numpy()[m]; ts = []
        for s in sh:   # 只錯開美股的訊號，台股自己的不動
            z = np.zeros((len(x), Q.shape[1])); z[m] = np.roll(Q, s, axis=0) * own; ts.append(stats.alpha(f(z), b.loc[:'2024'], 252)[1])
        w = dict(策略=k, t值=real, 贏過隨機錯開=(np.array(ts) < real).mean(), 晚一天t=stats.alpha(f(groups(1)[k][0]), b.loc[:'2024'], 252)[1], 成本加倍t=stats.alpha(f(q, 2.), b.loc[:'2024'], 252)[1])
        for y, (i, j) in Y.items(): a, tt = stats.alpha(f(q).loc[i:j], b.loc[i:j], 252); w |= {f'{y}每年多': a, f'{y}t': tt}
        n.append(w)
    n = pd.DataFrame(n); n.to_csv(engine.RES / 'Q_notes.csv', index=False, float_format='%.4f'); print(n.round(3).to_string(index=False))

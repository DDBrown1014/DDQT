"""S 月營收選股，大盤轉弱就減碼或避險。規則：docs/01 第 15 條，跑之前就提交。
要先跑過 t1_tx.py 和 t8_revenue.py --set=全部。用法：python t23_revenue_overlay.py [--exam] [--附註]"""
import sys; import numpy as np, pandas as pd
import t21_us_lead as Q
from ddqt import costs, engine, stats
x = Q.x; R = pd.read_pickle(engine.DATA / 'rets' / 'H3_tw_revenue_all.pkl'); base = pd.DataFrame({k: v for k, v in R.items() if not k.startswith('對照')}).mean(axis=1).dropna()
day = base.index.intersection(x.index); print('股票有、期貨沒有的日子', len(base.index.difference(x.index)), [str(i.date()) for i in base.index.difference(x.index)][:8]); full = base; base = base[day]
up = Q.tw.clip(lower=0).mean(axis=1).reindex(day); wk = pd.Series(day.to_period('W'), day); first = (wk != wk.shift()).to_numpy()   # 每週第一個交易日開盤調整，用的是前一天收盤的訊號
tx = x.roo.reindex(day).to_numpy(); roll = pd.Series(Q.roll, x.index).reindex(day).to_numpy(); b = base.to_numpy(); w0 = up.to_numpy()

def weekly(late=0, every=False):
    f = np.where(first | every, w0, np.nan); f = pd.Series(f).ffill().fillna(1.); return (f.shift(5 * late).fillna(1.) if late else f).to_numpy()

def run(f, kind, c=1.):
    """f：每天開盤後的大盤強度（0 到 1）。S1 股票留 f；S2 股票全留，放空 1-f 的台指期"""
    d = np.diff(f, prepend=1.); hedge = 1 - f
    return f * b - np.maximum(d, 0) * costs.TW_BUY * c - np.maximum(-d, 0) * costs.TW_SELL * c if kind == 'S1' else b - hedge * tx - np.abs(d) * costs.TX * c - hedge * roll * c

S = lambda r: pd.Series(r, day); sr = lambda r: r.mean() / r.std() * 252 ** .5
if __name__ == '__main__':
    pd.set_option('display.unicode.east_asian_width', True, 'display.width', 250, 'display.max_columns', 30); f = weekly(); pre = day < '2025'; H1, H2 = (day < '2018'), (day >= '2018') & pre; out = []; rng = np.random.default_rng(7)
    L = np.flatnonzero(first & pre); fw = f[L]; n = pre.sum(); ln = np.diff(np.r_[L, n]); sh = rng.integers(26, len(L) - 26, 1000); print('資料', day[0].date(), day[-1].date(), '；2024 以前平均留幾成', round(f[pre].mean(), 3), '；每年調整幾次', round((np.abs(np.diff(f[pre])) > 1e-9).sum() / (n / 252), 1))
    for kind, name in (('原本', '原本 月營收選股'), ('S1', 'S1 減碼'), ('S2', 'S2 避險')):
        r = b if kind == '原本' else run(f, kind); a = stats.report(S(r)[pre]); z = dict(做法=name, 每年=a['cagr'], 每月=a['m_mean'], 夏普=a['sharpe'], 最深跌=a['mdd'], 最慘一個月=a['m_worst'], 前半夏普=sr(r[H1]), 後半夏普=sr(r[H2]))
        if kind != '原本':
            o = out[0]; g = f.copy(); rd = []
            for s in sh: g[:L[0]] = 1.; g[L[0]:n] = np.repeat(np.roll(fw, s), ln); rd.append(sr(run(g, kind)[pre]))
            z['贏過隨機'] = (np.array(rd) < sr(r[pre])).mean(); ok = [z['最深跌'] >= o['最深跌'] * .75, z['前半夏普'] > o['前半夏普'] and z['後半夏普'] > o['後半夏普'], z['贏過隨機'] >= .975]; z |= {'1 跌得少': ok[0], '2 兩半都好': ok[1], '3 不是運氣': ok[2], '通過': all(ok)}
            if '--exam' in sys.argv and all(ok): e, eo = stats.report(S(r)['2025':]), stats.report(S(b)['2025':]); z |= dict(考試每年=e['cagr'], 考試夏普=e['sharpe'], 考試最深跌=e['mdd'], 原本考試夏普=eo['sharpe'], 原本考試最深跌=eo['mdd'], 考試過=e['mdd'] > eo['mdd'] and e['sharpe'] >= eo['sharpe'])
        out.append(z)
    t = pd.DataFrame(out); t.to_csv(engine.RES / ('S_exam.csv' if '--exam' in sys.argv else 'S_before_exam.csv'), index=False, float_format='%.4f'); print(t.round(3).to_string(index=False))
    if '--附註' in sys.argv:
        m = f[pre].mean(); V = {'原本': b, 'S1': run(f, 'S1'), 'S2': run(f, 'S2'), 'S1 成本加倍': run(f, 'S1', 2.), 'S2 成本加倍': run(f, 'S2', 2.), 'S1 晚一週': run(weekly(1), 'S1'), 'S2 晚一週': run(weekly(1), 'S2'), 'S1 每天調': run(weekly(0, True), 'S1'), 'S2 每天調': run(weekly(0, True), 'S2'), '固定放一樣多': b * m}
        us = pd.read_pickle(engine.DATA / 'yahoo' / 'us.pkl'); q = us[(us.sym == '0050.TW') & (us.open > 0)].drop_duplicates('date').set_index('date'); q = q.open * q.adj / q.close; V['0050（2015 起）'] = (q.shift(-1) / q - 1).reindex(day).where(day >= '2015').to_numpy(); V['原本（2015 起）'] = np.where(day >= '2015', b, np.nan); V['S1（2015 起）'] = np.where(day >= '2015', V['S1'], np.nan); V['S2（2015 起）'] = np.where(day >= '2015', V['S2'], np.nan)
        n = pd.DataFrame({k: {a: v for a, v in stats.report(S(r)[pre]).items() if a in ('cagr', 'sharpe', 'mdd', 'm_mean', 'm_worst')} for k, r in V.items()}).T; n.to_csv(engine.RES / 'S_notes.csv', float_format='%.4f'); print(n.round(3).to_string())
        y = pd.DataFrame({'原本': b, 'S1': V['S1'], 'S2': V['S2'], '平均留幾成': f}, day)[pre]; g = y.groupby(y.index.year); y = g[['原本', 'S1', 'S2']].apply(lambda s: (1 + s).prod() - 1).assign(平均留幾成=g.平均留幾成.mean()); y.to_csv(engine.RES / 'S_years.csv', float_format='%.4f'); print(y.round(3).T.to_string())
    if '--放幾成' in sys.argv:   # 不是新策略，只是同一個策略少放一點錢。每天維持固定比例，現金不算利息。整段到 2026 年，底子的成績第 11 條已經看過
        t = pd.DataFrame([dict(放幾成=k, 每年=a['cagr'], 最深跌=a['mdd'], 最慘一個月=a['m_worst'], 考試段每年=e['cagr'], 考試段最深跌=e['mdd']) for k in (1., .7, .5, .3) for a, e in [(stats.report(S(b * k)[pre]), stats.report(S(b * k)['2025':]))]]); t.to_csv(engine.RES / 'S_size.csv', index=False, float_format='%.4f'); print(t.round(3).to_string(index=False))

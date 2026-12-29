"""以最深跌 20% 為上限，錢該放幾成。規則：docs/01 第 16 條，跑之前就提交。要先跑過 portfolio.py --exam、t1_tx.py、t8_revenue.py --set=全部"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats
CAP, HIST, PROB = .20, .15, .05; rd = lambda f: pd.read_pickle(engine.DATA / f)
a = rd('port_tw.pkl').astype(float).loc['2015-03-09':]; idx = a.index; v = rd('rets/H3_tw_revenue_all.pkl'); b = pd.DataFrame({k: r for k, r in v.items() if not k.startswith('對照')}).mean(axis=1).reindex(idx).fillna(0)
us = rd('yahoo/us.pkl'); q = us[(us.sym == '0050.TW') & (us.open > 0)].drop_duplicates('date').set_index('date'); o = q.open * q.adj / q.close; z = (o.shift(-1) / o - 1).reindex(idx).fillna(0)
w = us[us.sym == '^TWII'].drop_duplicates('date').set_index('date').close['2007':'2009']; dB = float((w / w.cummax() - 1).min()); t = rd('rets/A_tx_trend.pkl'); t = pd.DataFrame({k: r for k, r in t.items() if '只做多' in k}).mean(axis=1)['2007':'2009']; dT = stats.maxdd(t); dA = min(dT, stats.maxdd(a))
print('加權指數 2007–2009 最深跌', round(dB, 3), '；台指期順勢同期', round(dT, 3), '；五市場自己的歷史', round(stats.maxdd(a), 3), '；五市場和月營收的相關係數（每週）', round(a.resample('W').sum().corr(b.resample('W').sum()), 2))

def risk(r, years=3, n=10000, block=60, seed=7):
    x = r.to_numpy(); rng = np.random.default_rng(seed); L = int(years * 365); k = L // block + 1; hit = []
    for _ in range(n // 1000):
        i = (rng.integers(0, len(x) - block, (1000, k))[:, :, None] + np.arange(block)).reshape(1000, -1)[:, :L]; c = np.cumprod(1 + x[i], 1); hit.append((c / np.maximum(np.maximum.accumulate(c, 1), 1) - 1).min(1))
    return float((np.concatenate(hit) < -CAP).mean())

out = []; pick = {}
for n, r, crash in (('只做五市場', a, dA), ('一半一半', a / 2 + b / 2, dA / 2 + dB / 2), ('只做月營收', b, dB), ('對照：0050', z, dB)):
    for k in np.arange(.1, 1.01, .1).round(1):
        e = stats.report(r * k, 365); c = [e['mdd'] >= -HIST, (p := risk(r * k)) < PROB, k * crash >= -CAP]; out.append(dict(配法=n, 放幾成=k, 每年=e['cagr'], 每月=e['m_mean'], 最深跌=e['mdd'], 最慘一個月=e['m_worst'], 三年內跌破兩成的機率=p, 重演2008=k * crash, 歷史過=c[0], 模擬過=c[1], 重演過=c[2], 都過=all(c)))
        if all(c): pick[n] = (k, r)
t = pd.DataFrame(out); t.to_csv(engine.RES / 'size.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True, 'display.width', 250, 'display.max_columns', 30); print(t.round(3).to_string(index=False)); print('\n每種配法最多放幾成')
def monthly(k, x, y):
    """每個月初才調回比例"""
    m = pd.Series(idx.to_period('M'), idx); f = lambda s: (1 + s).groupby(m).cumprod(); g = 1 + k / 2 * (f(x) - 1) + k / 2 * (f(y) - 1); p = g.groupby(m).shift(1).fillna(1); return g / p - 1
for n, (k, r) in pick.items():
    e, f, h = stats.report(r * k, 365), stats.report((r * k)[:'2024'], 365), stats.report((r * k)['2025':], 365); print(n, f'{k:.0%}', {'每年': round(e['cagr'], 4), '最深跌': round(e['mdd'], 3), '2015–2024 每年': round(f['cagr'], 4), '2025–2026 每年': round(h['cagr'], 4), '賺錢的月份': round(e['m_pos'], 2), '十年內跌破兩成': round(risk(r * k, 10, 4000), 3)})
if '一半一半' in pick: k = pick['一半一半'][0]; e = stats.report(monthly(k, a, b), 365); print('一半一半，每月才調一次', {'每年': round(e['cagr'], 4), '最深跌': round(e['mdd'], 3)})

"""現實檢核：「穩定、低波動」和「每月 10%」要同時成立，需要什麼條件。只描述，不挑策略"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1])]
import numpy as np, pandas as pd
from ddqt import engine
pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 200); rng = np.random.default_rng(1); G = .10 * 12
u = pd.read_pickle(engine.DATA / 'yahoo' / 'us.pkl'); px = {n: u[u.sym == s].drop_duplicates('date').set_index('date').adj.sort_index().loc[a:'2026-11-30'] for n, s, a in (('短天期美債 SHY', 'SHY', '2010'), ('美股 SPY', 'SPY', '2010'), ('台股 0050', '0050.TW', '2015-01-06'), ('黃金 GLD', 'GLD', '2010'), ('比特幣', 'BTC-USD', '2015'))}
px['歐元兌美元'] = pd.read_pickle(engine.DATA / 'm15' / 'EUR.pkl').c.resample('D').last().dropna().loc[:'2026-11-30']; rows = []
for n, p in px.items():
    m = p.resample('ME').last().pct_change().dropna(); r = p.pct_change().dropna(); ann = 365 if n in ('比特幣',) else 252 if n != '歐元兌美元' else len(r) / ((r.index[-1] - r.index[0]).days / 365.25); v = r.std() * ann ** .5
    rows.append(dict(標的=n, 一年波動=v, 一個月通常動多少=m.abs().median(), 每個月方向都猜對要幾倍槓桿=.10 / m.abs().median(), 夏普1要幾倍槓桿=G / v, 漲超過一成的月份=(m >= .10).mean(), 跌超過一成的月份=(m <= -.10).mean()))
a = pd.DataFrame(rows); a.to_csv(engine.RES / 'reality_markets.csv', index=False, float_format='%.4f'); print(a.round(3).to_string(index=False)); rows = []
for s in (.5, 1., 1.5, 2., 3., 4., 5.):   # 平均每月 10%，等於一年波動一定要是 120% ÷ 夏普，和標的穩不穩定無關
    v = G / s; x = rng.standard_t(5, (4000, 252)) / (5 / 3) ** .5 * v / 252 ** .5 + G / 252; c = np.cumprod(np.maximum(1 + x, 0), 1); dd = (c / np.maximum(np.maximum.accumulate(c, 1), 1) - 1).min(1)
    rows.append(dict(夏普=s, 需要的一年波動=v, 一年後的中位數=np.median(c[:, -1]) - 1, 一年後賠錢=(c[:, -1] < 1).mean(), 一年內最深跌的中位數=np.median(dd), 一年內跌破兩成=(dd < -.2).mean(), 一年內跌破五成=(dd < -.5).mean()))
b = pd.DataFrame(rows); b.to_csv(engine.RES / 'reality_sharpe.csv', index=False, float_format='%.4f'); print(b.round(3).to_string(index=False))

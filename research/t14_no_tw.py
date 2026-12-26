"""同一套組合方法，換成不含台股的市場。不是重新挑策略，只是看拿掉台灣之後長什麼樣。2025–2026 只供參考"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import pandas as pd
from ddqt import engine, paper, stats
K = pd.read_pickle(engine.DATA / 'sleeves.pkl'); idx = pd.date_range('2014-10-01', '2026-11-30'); mk = {}
for (m, n), (r, a, ok) in K.items():
    if ok: mk.setdefault(m, []).append(r.reindex(idx))
M = pd.DataFrame({m: pd.concat(v, axis=1).mean(axis=1) for m, v in mk.items()}); u = pd.read_pickle(engine.DATA / 'rets' / 'I_us_lev.pkl'); out = []
def row(n, r):
    r = r.loc['2015':]; a, b = (stats.report(r.loc[i:j], 365) for i, j in (('2015', '2024'), ('2025', '2026-11-30'))); out.append(dict(組合=n) | {f'{p}{k}': x[v] for p, x in (('考前', a), ('參考', b)) for k, v in (('每月', 'm_mean'), ('夏普', 'sharpe'), ('最深跌', 'mdd'))})
for n, c in (('五市場（現在紙上交易的）', ['台指期', '台股', '美股', '台槓桿ETF', '資產輪動']), ('拿掉台股選股', ['台指期', '美股', '台槓桿ETF', '資產輪動']), ('只留美股和輪動（股、債、黃金、商品）', ['美股', '資產輪動']), ('美股、輪動、比特幣順勢', ['美股', '資產輪動', '幣'])):
    X = M[c]; row(n, (paper.shares(X) * X.fillna(0)).sum(axis=1, min_count=1))
for n in ('SPY 買了放著', 'QQQ 買了放著'): row(n, u[n].reindex(idx).fillna(0))
t = pd.DataFrame(out); t.to_csv(engine.RES / 'portfolio_no_tw.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); print(t.round(3).to_string(index=False))

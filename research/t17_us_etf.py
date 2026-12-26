"""P 家族 C：真的買得到的美股選股 ETF，和同期間的 SPY 比。規則見 docs/01 修改紀錄 10。只看到 2024"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import pandas as pd
from ddqt import engine, stats
K = dict(MTUM='動能', SPMO='動能', PDP='動能', QUAL='獲利', USMV='低波動', SPLV='低波動', VLUE='價值', VTV='價值', IWM='小型', RSP='平均買', SCHD='股息', COWZ='現金流')
C = pd.read_pickle(engine.DATA / 'yahoo' / 'factor_etf.pkl').drop_duplicates(['date', 'sym']).pivot(index='date', columns='sym', values='adj').loc['2005':'2024']; R = C.pct_change(fill_method=None); rows = []
for s, k in K.items():
    r = R[s].dropna(); b = R.SPY.reindex(r.index); al, t = stats.alpha(r, b, 252); d = lambda i, j: stats.monthly(r.loc[i:j]).mean() - stats.monthly(b.loc[i:j]).mean()
    rows.append(dict(ETF=s, 類別=k, 開始=str(r.index[0].date()), 每月=stats.monthly(r).mean(), 同期SPY=stats.monthly(b).mean(), 夏普=stats.sharpe(r), SPY夏普=stats.sharpe(b), 最深跌=stats.maxdd(r), SPY最深跌=stats.maxdd(b), 每月多賺到2022=d('2000', '2022'), 每月多賺2023到2024=d('2023', '2024'), 扣SPY每年=al, t值=t))
t = pd.DataFrame(rows); t.to_csv(engine.RES / 'P_etf.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 250); print(t.round(4).to_string(index=False))

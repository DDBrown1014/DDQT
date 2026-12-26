"""報告要引用的幾個數字"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats
t = pd.read_csv(engine.RES / 'final_exam.csv'); print('驗證段夏普 和 考試段夏普 的等級相關', round(t.驗證夏普.rank().corr(t.考試夏普.rank()), 2), '；只看通過的', round(t[t.通過].驗證夏普.rank().corr(t[t.通過].考試夏普.rank()), 2))
g = t[t.通過]; print('通過的', len(g), '組：考試段賺錢', int((g.考試每月 > 0).sum()), '；夏普>0.5', int((g.考試夏普 > .5).sum()), '；贏過買了放著（夏普）', int((g.考試夏普 > g.考試買了放著夏普).sum()), '；每月超過 10%：', int((g.考試每月 >= .1).sum()), '；全部 66 組每月最高', t.考試每月.max(), t.loc[t.考試每月.idxmax(), '策略'])
print(t[t.策略.str.contains('反著|散戶|融資|小市值|Dual|菲阿里|網格|資金費買')][['策略', '學習夏普', '驗證夏普', '考試夏普', '考試每月', '考試最深跌']].round(3).to_string(index=False))
R = lambda f: pd.read_pickle(engine.DATA / 'rets' / f'{f}.pkl')
for n, r, a in (('台指期', R('A_tx_trend')['買了放著'], 252), ('0050', R('I_us_lev')['0050.TW 買了放著'], 252), ('正2', R('I_us_lev')['00631L.TW 買了放著'], 252), ('SPY', R('I_us_lev')['SPY 買了放著'], 252), ('BTC', R('D_perp_trend')['BTCUSDT 買了放著'], 365), ('組合 七市場', pd.read_pickle(engine.DATA / 'port_all.pkl'), 365), ('組合 台灣可操作', pd.read_pickle(engine.DATA / 'port_tw.pkl'), 365)):
    x, y = stats.report(r.loc['2015':'2024'], a), stats.report(r.loc['2025':], a); print(f"{n:10s} 2015-2024 每月 {x['m_mean']:.1%} 夏普 {x['sharpe']:.2f} 最深 {x['mdd']:.0%} ｜ 2025-2026 每月 {y['m_mean']:.1%} 夏普 {y['sharpe']:.2f} 最深 {y['mdd']:.0%} 最慘月 {y['m_worst']:.0%}")
allsr = []
for f, a in (('A_tx_trend', 252), ('B_tx_session', 252), ('C_tx_contrarian', 252), ('D_perp_trend', 365), ('E_perp_rank', 365), ('G_perp_contrarian', 365), ('H_tw_factor', 252), ('H2_tw_small', 252), ('I_us_lev', 252), ('K_bili_252', 252), ('K_bili_365', 365)): allsr += [stats.sharpe(r.loc[:'2024'], a) for r in R(f).values()]
b = R('K_bili_365')['BTC RSRS N=24'].loc[:'2024']; print('單一最好 BTC RSRS N=24：考前夏普', round(stats.sharpe(b, 365), 2), 'DSR', round(stats.dsr(b, allsr, 365), 3), '；考試夏普', round(stats.sharpe(R('K_bili_365')['BTC RSRS N=24'].loc['2025':], 365), 2))
for S in (.5, 1, 1.5, 2, 3): L = S; g = S * S / 2; print(f'夏普 {S}：最佳槓桿的波動 {S:.0%}，長期每月最多 {np.exp(g / 12) - 1:.1%}；用一半槓桿 {np.exp(.75 * g / 12) - 1:.1%}')
print('每月 10% 需要的夏普', round((2 * 12 * np.log(1.1)) ** .5, 2), '；年化', round(1.1 ** 12 - 1, 2))

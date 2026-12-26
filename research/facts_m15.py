"""15 分鐘報告要用的數字：時間長短的差別、做多做空分開看、和黃金買了放著比"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats
import t9_m15 as t9
SEG = t9.SEG; TR = ['突破 20', '突破 55', '均線 9/21', '均線 20/50 黃', 'MACD 交叉', 'SuperTrend', '支撐壓力 突破', '布林帶 縮口']; RV = ['支撐壓力 反彈', '斐波那契', '碰下軌', 'MACD 背離', '第一類']
g = t9.load('PAXG').c; d = g.resample('D').last().dropna().pct_change().dropna()
for s, (a, b) in SEG.items(): r = d.loc[a:b]; print('黃金買了放著', s, f"每月 {stats.monthly(r).mean():.1%} 夏普 {stats.sharpe(r):.2f} 最深 {stats.maxdd(r):.0%}")
for tf in ('15min', '1h', '4h'):
    K = pd.read_pickle(engine.DATA / f'm15_{tf}.pkl')
    for nm, grp in (('順勢', TR), ('逆勢', RV), ('纏論三買', ['第三類'])):
        for m in ('黃金', '歐元'):
            q = pd.concat([v for (mm, k), v in K.items() if mm == m and any(x in k for x in grp)]); out = []
            for s, (a, b) in SEG.items(): z = q[(q.t >= a) & (q.t < str(int(b) + 1))]; out.append(f"{s} {z.net.mean() * 1e4:+.1f}(多 {z[z.side == '多'].net.mean() * 1e4:+.1f} 空 {z[z.side == '空'].net.mean() * 1e4:+.1f})")
            print(tf, m, nm, '每筆淨bp', ' '.join(out))
    t = pd.read_csv(engine.RES / f'M_{tf}_exam.csv'); i = t[t.考試筆數 >= 20].考試每月R.idxmax(); print(tf, '考試段每月 R 最高', t.策略[i], t.市場[i], t.考試每月R[i], '；三段每筆都賺的', t[(t.學習淨bp > 0) & (t.驗證淨bp > 0) & (t.考試淨bp > 0) & (t.驗證筆數 >= 30)][['市場', '策略', '學習夏普', '驗證夏普', '考試夏普', '驗證筆數']].round(2).values.tolist())

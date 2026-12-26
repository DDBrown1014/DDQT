"""J 組合：照規則文件「修改紀錄 1」寫死的方法，把通過的策略合起來，再看要幾倍槓桿才到每月 10%。加 --exam 才看考試段"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats
EXAM = '--exam' in sys.argv; FIN = .05   # 超過 1 倍的部分，借錢一年 5%
keep = pd.read_pickle(engine.DATA / 'sleeves.pkl'); idx = pd.date_range('2015-01-06', '2026-11-30'); mk = {}
for (m, n), (r, a, ok) in keep.items():
    if ok: mk.setdefault(m, []).append(r.reindex(idx))
M = pd.DataFrame({m: pd.concat(v, axis=1).mean(axis=1) for m, v in mk.items()})
def combine(M):
    v = (M.fillna(0).rolling(60).std() * 365 ** .5).clip(lower=.05).where(M.rolling(60, min_periods=20).count() >= 20); w = (1 / v).shift(1); w = w.div(w.sum(axis=1), axis=0); return (w * M.fillna(0)).sum(axis=1, min_count=1).iloc[61:], w
def lever(r, L): return r * L - max(0, L - 1) * FIN / 365
PRE = ('2015-01-01', '2024-12-31'); out = []
for nm, X in (('七個市場全部', M), ('不含幣安（台灣可合法操作的）', M.drop(columns=['幣', '幣套利']))):
    r, w = combine(X); pre = r.loc[PRE[0]:PRE[1]]; print(f'\n== {nm}：平均比重', w.mean().round(2).to_dict())
    need = next((L for L in np.arange(1, 60, .25) if (1 + lever(pre, L)).min() > 0 and stats.monthly(lever(pre, L)).mean() >= .10), None)
    for L in [1, 2, 3, 5] + ([need] if need else []):
        x = lever(r, L); a = stats.report(x.loc[PRE[0]:PRE[1]], 365); b = stats.boot(x.loc[PRE[0]:PRE[1]], years=3, ann=365)
        row = dict(組合=nm, 槓桿=L, 考前每月=a['m_mean'], 考前夏普=a['sharpe'], 考前最深跌=a['mdd'], 考前滿10趴的月份=a['m_ge10'], 模擬三年每月中位=b['m_med'], 模擬達到10趴機率=b['p_ge10'], 模擬三年後賠錢機率=b['p_loss'], 模擬跌掉八成機率=b['p_ruin'])
        if EXAM: c = stats.report(x.loc['2025':], 365); row |= dict(考試每月=c['m_mean'], 考試夏普=c['sharpe'], 考試最深跌=c['mdd'], 考試最慘月=c['m_worst'], 考試滿10趴的月份=c['m_ge10'], 考試賺錢的月份=c['m_pos'])
        out.append(row)
    if EXAM: r.to_pickle(engine.DATA / ('port_all.pkl' if '七' in nm else 'port_tw.pkl'))
t = pd.DataFrame(out); t.to_csv(engine.RES / ('portfolio_exam.csv' if EXAM else 'portfolio_before_exam.csv'), index=False, float_format='%.4f'); print(t.round(3).T.to_string())

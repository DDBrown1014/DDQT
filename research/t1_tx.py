"""A 台指期趨勢、B 日夜盤、C 反向狙擊散戶（台股）"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import tx as T, costs, engine
x = T.tx(); p = x.px; print(x[['k', 'open', 'close', 'roo', 'day', 'night', 'gap_pn', 'gap_nd']].iloc[[0, 1, -2, -1]].to_string()); print('換月次數', (x.k != x.k.shift()).sum(), '每日極值', x.roo.min(), x.roo.max())
roll = (x.k != x.k.shift()).astype(float) * 2 * costs.TX   # 換月要平舊倉、建新倉
def sim(pos, start=None): q = pos.reindex(x.index).ffill().shift(1).fillna(0); return engine.run(pos, x.roo, costs.TX) - q.abs() * roll if start is None else sim(pos).loc[start:]
A = engine.Log('A_tx_trend'); A.add('買了放著', sim(pd.Series(1., x.index)))
for ls in ('多空', '只做多'):
    f = (lambda s: s) if ls == '多空' else (lambda s: s.clip(lower=0))
    for n in (10, 20, 40, 60, 120, 200): A.add(f'均線{n} {ls}', sim(f(np.sign(p - p.rolling(n).mean()))))
    for n in (20, 60, 120, 250): A.add(f'過去{n}天報酬 {ls}', sim(f(np.sign(p / p.shift(n) - 1))))
    for n in (20, 55, 100):
        s = pd.Series(np.nan, p.index); s[p >= x.hi.rolling(n).max().shift(1)] = 1; s[p <= x.lo.rolling(n).min().shift(1)] = -1; A.add(f'突破{n} {ls}', sim(f(s.ffill().fillna(0))))
A.save()
B = engine.Log('B_tx_session'); n = x.dropna(subset=['night'])
B.add('只抱夜盤', n.night - 2 * costs.TX); B.add('只抱日盤', n.day - 2 * costs.TX); B.add('收盤抱到隔天開盤', (1 + n.gap_pn) * (1 + n.night) * (1 + n.gap_nd) - 1 - 2 * costs.TX)
B.add('夜盤方向延續到日盤', np.sign(n.night) * n.day - 2 * costs.TX); B.add('夜盤方向反著做日盤', -np.sign(n.night) * n.day - 2 * costs.TX)
B.add('昨天日盤方向延續到夜盤', np.sign(n.day.shift(1)) * n.night - 2 * costs.TX); B.add('昨天日盤反著做夜盤', -np.sign(n.day.shift(1)) * n.night - 2 * costs.TX)
B.save()
if not next(T.F.glob('TaiwanFuturesInstitutionalInvestors*'), None): sys.exit()   # 紙上交易只用到 A，沒抓散戶資料就到這裡
C = engine.Log('C_tx_contrarian'); r = T.retail(); m = T.margin(); print('散戶多空比', r.index[0].date(), r.index[-1].date(), r.describe().round(3).to_dict())
for w in (20, 60, 120):
    z = (r - r.rolling(w).mean()) / r.rolling(w).std()
    for k in (0, 1, 1.5): C.add(f'散戶多空比反著做 {w}天 z>{k}', sim((-np.sign(z)).where(z.abs() > k, 0.), z.first_valid_index()))
C.add('散戶多空比 正就空負就多', sim(-np.sign(r), r.index[0])); C.add('散戶偏空才做多', sim((r < 0).astype(float), r.index[0]))
C.add('對照：同期買了放著', sim(pd.Series(1., x.index), r.index[0]))
for w in (20, 60, 120):
    g = m / m.shift(w) - 1; z = (g - g.rolling(250).mean()) / g.rolling(250).std()
    for k in (0, 1): C.add(f'融資暴增反著做 {w}天 z>{k}', sim((-np.sign(z)).where(z.abs() > k, 0.), z.first_valid_index()))
C.save()
print(x.loc[x.roo.abs() > .1, ['k', 'open', 'close', 'roo']])

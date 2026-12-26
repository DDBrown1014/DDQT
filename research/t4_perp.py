"""D 幣市趨勢、E 強弱排名、F 資金費率"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import perp, costs, engine
O, C, V, FR = perp.panel(); R = C.pct_change(fill_method=None); BIG = ['BTCUSDT', 'ETHUSDT']
print(O.shape, O.index[0].date(), O.index[-1].date(), '各年合約數', O.notna().groupby(O.index.year).any().sum(axis=1).to_dict(), '已下架', int((O.apply(lambda s: s.last_valid_index()) < O.index[-5]).sum()))
cost = pd.Series(costs.PERP_ALT, O.columns); cost[BIG] = costs.PERP_BIG
liq = V.rolling(30, min_periods=20).mean(); age = C.notna().cumsum(); U = (liq >= 1e7) & (age >= 60) & C.notna()   # 近 30 日平均成交 1,000 萬美元以上、上市滿 60 天
rk = liq.where(U).rank(axis=1, ascending=False); vol = R.ewm(span=30, min_periods=20).std() * 365 ** .5
print('每天可選幣數', U.sum(axis=1).groupby(U.index.year).mean().round(0).to_dict())
def trend(n, kind):
    if kind == '均線': return np.sign(C - C.rolling(n, min_periods=n).mean())
    if kind == '報酬': return np.sign(C / C.shift(n) - 1)
    h, l = C.rolling(n, min_periods=n).max().shift(1), C.rolling(n, min_periods=n).min().shift(1); return pd.DataFrame(np.where(C >= h, 1, np.where(C <= l, -1, np.nan)), C.index, C.columns).ffill().where(C.notna())
D = engine.Log('D_perp_trend', 365)
for c in BIG: D.add(f'{c} 買了放著', perp.book(pd.DataFrame({c: 1.}, O.index), cost).loc['2020-02':])
for m, uni in (('BTC ETH', None), ('前20大', 20)):
    for kind, ns in (('均線', (10, 20, 50, 100)), ('報酬', (10, 30, 90)), ('突破', (20, 55))):
        for n in ns:
            for ls in ('多空', '只做多'):
                s = trend(n, kind); s = s.clip(lower=0) if ls == '只做多' else s; k = C.columns.isin(BIG)[None, :] & C.notna() if uni is None else rk <= uni
                w = (s.where(k) * (.4 / vol).clip(upper=1)); w = w.div(k.sum(axis=1).replace(0, np.nan), axis=0).round(3); D.add(f'{m} {kind}{n} {ls}', perp.book(w, cost).loc['2020-02':])
D.save()
E = engine.Log('E_perp_rank', 365)
def rank(name, X, n, step, sign=1):
    x = (X * sign).where(U); a = x.rank(axis=1, ascending=False) <= n; b = x.rank(axis=1) <= n; ok = U.sum(axis=1) >= 4 * n
    w = ((a.astype(float) - b.astype(float)) / (2 * n)).where(ok, 0.); w = w[np.arange(len(w)) % step == 0].reindex(w.index).ffill(); E.add(name, perp.book(w.where(C.notna(), 0), cost).loc['2020-09':])
for n in (7, 14, 30, 90):
    for k in (5, 15): rank(f'追強空弱 {n}天 前後{k}名 每週', C / C.shift(n) - 1, k, 7); rank(f'買弱空強 {n}天 前後{k}名 每週', C / C.shift(n) - 1, k, 7, -1)
for n in (1, 3): rank(f'買弱空強 {n}天 前後15名 每天', C / C.shift(n) - 1, 15, 1, -1)
for k in (5, 15): rank(f'低波動減高波動 前後{k}名 每週', vol, k, 7, -1); rank(f'空高資金費買低資金費 7天 前後{k}名 每週', FR.rolling(7, min_periods=5).mean(), k, 7, -1)
E.save()
F = engine.Log('F_funding', 365)   # 買現貨、空永續：兩邊漲跌抵銷，賺資金費。現貨 1 份＋保證金 0.5 份，所以除以 1.5
sp = pd.read_pickle(engine.DATA / 'binance' / 'spot.pkl').pivot_table(index='date', columns='sym', values='o'); f = FR.fillna(0); Rp = perp.roo()
for c in BIG:
    rs = (sp[c].shift(-1) / sp[c] - 1).reindex(O.index); base = (rs - Rp[c]).where(rs.notna(), 0) + f[c]
    for nm, on in (('一直收', pd.Series(1., O.index)), ('過去7天平均是正的才收', (f[c].rolling(7).mean() > 0).astype(float)), ('過去30天平均年化超過5%才收', (f[c].rolling(30).mean() * 365 > .05).astype(float))):
        p = on.shift(1).fillna(0); F.add(f'{c} {nm}', ((p * base - p.diff().abs().fillna(0) * (costs.PERP_BIG + costs.SPOT)) / 1.5).loc['2020-02':])
F.save()

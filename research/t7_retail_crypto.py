"""G 反向狙擊幣市散戶：散戶多空帳戶比的反方向；另測大戶持倉比的同方向"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import perp, costs, engine
m = pd.read_pickle(engine.DATA / 'binance' / 'metrics.pkl'); m['date'] = pd.to_datetime(m.file_day); print(m.iloc[-1].to_dict())
P = lambda k: m.assign(v=pd.to_numeric(m[k], errors='coerce')).pivot_table(index='date', columns='symbol', values='v')
allr, top = P('count_long_short_ratio'), P('sum_toptrader_long_short_ratio'); O, C, V, FR = perp.panel(); cost = pd.Series(costs.PERP_ALT, O.columns); cost[['BTCUSDT', 'ETHUSDT']] = costs.PERP_BIG
G = engine.Log('G_perp_contrarian', 365); vol = C.pct_change(fill_method=None).ewm(span=30).std() * 365 ** .5
def go(name, sig): k = sig.notna().sum(axis=1).replace(0, np.nan); w = (sig * (.4 / vol[sig.columns]).clip(upper=1)).div(k, axis=0).round(3); G.add(name, perp.book(w, cost).loc[sig.dropna(how='all').index[0]:])
for lab, X, sg in (('散戶帳戶比反著做', allr, -1), ('大戶持倉比跟著做', top, 1), ('散戶減大戶 反著做', np.log(allr) - np.log(top), -1)):
    for w in (14, 30, 90):
        z = (X - X.rolling(w, min_periods=w // 2).mean()) / X.rolling(w, min_periods=w // 2).std()
        for k in (0, 1): go(f'{lab} {w}天 z>{k}', (sg * np.sign(z)).where(z.abs() > k, 0.).where(z.notna()))
G.add('對照：這幾個幣平均抱著', perp.book(allr.notna().astype(float).div(allr.notna().sum(axis=1), axis=0), cost).loc[allr.index[0]:]); G.save()

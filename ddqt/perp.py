"""幣安 USDT 永續合約日線與資金費率，含已下架的合約"""
import functools
import numpy as np, pandas as pd
from .engine import DATA
NOT_COIN = ('USDCUSDT', 'BUSDUSDT', 'TUSDUSDT', 'FDUSDUSDT', 'USTCUSDT', 'BTCDOMUSDT', 'DEFIUSDT', 'BTCSTUSDT', 'EURUSDT', 'USDEUSDT')

@functools.lru_cache
def panel():
    f = DATA / 'perp_panel.pkl'
    if f.exists(): return pd.read_pickle(f)
    d = pd.read_pickle(DATA / 'binance' / 'um_1d.pkl'); d = d[~d.sym.isin(NOT_COIN) & (d.o > 0)]
    d['date'] = pd.to_datetime(np.where(d.t > 1e14, d.t // 1000, d.t), unit='ms').normalize(); d = d.drop_duplicates(['date', 'sym'])
    O, C, V = (d.pivot(index='date', columns='sym', values=k) for k in ('o', 'c', 'qv'))
    q = pd.read_pickle(DATA / 'binance' / 'um_fund.pkl'); q['date'] = pd.to_datetime(np.where(q.t > 1e14, q.t // 1000, q.t) - 1, unit='ms').normalize()   # 00:00 結算的那一筆，算在前一天的持有期間
    FR = q[q.sym.isin(O.columns)].groupby(['date', 'sym']).rate.sum().unstack().reindex(index=O.index, columns=O.columns)
    pd.to_pickle((O, C, V, FR), f); return O, C, V, FR

def roo():
    """t 開盤到 t+1 開盤的報酬。下架那天沒有隔天開盤，用當天收盤"""
    O, C, V, FR = panel(); n = O.shift(-1).where(O.shift(-1).notna(), C); return (n / O - 1)

def book(W, cost):
    """W：收盤後決定的目標比重（多空皆可，每天調回目標）。扣交易成本，並收付資金費（多單付、空單收）。cost：每個幣的單邊成本"""
    O, C, V, FR = panel(); R = roo(); W = W.reindex(index=O.index, columns=O.columns).fillna(0).shift(1).fillna(0).where(R.notna(), 0)
    t = W.diff().abs(); t.iloc[0] = W.iloc[0].abs()
    return (W * R).sum(axis=1) - (W * FR.fillna(0)).sum(axis=1) - (t * cost).sum(axis=1)

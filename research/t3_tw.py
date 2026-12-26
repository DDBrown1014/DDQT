"""H 台股選股：只用股價的因子（月營收在 t6）"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import stocks, costs, engine
O, C, M = stocks.panel(); R = C.pct_change(fill_method=None).clip(-.105, .105); print(O.shape, O.index[0].date(), O.index[-1].date())
liq = M.rolling(20, min_periods=15).mean(); age = C.notna().cumsum(); U = (liq >= 3e7) & (age >= 250) & C.notna()   # 近 20 日平均成交 3,000 萬元以上、掛牌滿一年
P = (1 + R.fillna(0)).cumprod()
F = {'動能12-1月': P.shift(20) / P.shift(250) - 1, '動能6月': P / P.shift(120) - 1, '動能3月': P / P.shift(60) - 1, '離一年高點近': P / P.rolling(250).max(), '低波動': -R.rolling(120, min_periods=100).std(),
     '短期反轉1週': -(P / P.shift(5) - 1), '短期反轉1月': -(P / P.shift(20) - 1), '動能÷波動': (P.shift(5) / P.shift(125) - 1) / R.rolling(120, min_periods=100).std(), '量縮': -(liq / M.rolling(120, min_periods=100).mean())}
idx = O.index; s = idx.to_series()
RB = {'月': s[(s.dt.month != s.shift(-1).dt.month).values][:-1].index, '週': s[(s.dt.to_period('W') != s.shift(-1).dt.to_period('W')).values][:-1].index}   # 最後一列一定會被當成換股日，[:-1] 拿掉的只能是它。用 isocalendar 比，最後一列是空值，會變成刪掉真的換股日
H = engine.Log('H_tw_factor'); tn = {}
def go(name, X, n, rb, mask=None):
    d = RB[rb]; d = d[d >= idx[260]]; x = X.where(U).loc[d]; w = (x.rank(axis=1, ascending=False, method='first') <= n).astype(float); w = w.div(n)
    if mask is not None: w = w.mul(mask.reindex(d).astype(float), axis=0)
    r, tn[name] = stocks.hold(w, O, C, costs.TW_BUY, costs.TW_SELL); H.add(name, r)
if __name__ == '__main__':
    d = RB['月']; d = d[d >= idx[260]]; w = U.loc[d].astype(float); w = w.div(w.sum(axis=1), axis=0); r, _ = stocks.hold(w, O, C, costs.TW_BUY, costs.TW_SELL); H.add('對照：全部平均買', r)
    mk = (1 + r).cumprod().reindex(idx).ffill(); up = mk > mk.rolling(120).mean()
    for k, X in F.items():
        for n in (10, 30):
            for rb in ('月', '週'): go(f'{k} 前{n} 每{rb}', X, n, rb)
    for k in ('動能6月', '離一年高點近', '動能÷波動'): go(f'{k} 前30 每月 大盤站上半年線才買', F[k], 30, '月', up)
    t = H.save(show=False); t['每次換掉'] = t.name.map(tn); print(t.drop(columns='family').round(3).to_string(index=False))

"""O 家族：16 檔美股 ETF 多市場順勢。規則見 docs/01 修改紀錄 9。先用 dl_yahoo.py 下載 yahoo/trend16.pkl"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats, costs
G = {'股票': ['SPY', 'EFA', 'EEM', 'VNQ'], '債券': ['IEF', 'TLT', 'LQD', 'TIP'], '商品': ['GLD', 'SLV', 'USO', 'DBA'], '匯率': ['UUP', 'FXE', 'FXY', 'FXA']}; S = sum(G.values(), []); LB = (21, 63, 126, 252)
def load():
    x = pd.read_pickle(engine.DATA / 'yahoo' / 'trend16.pkl').drop_duplicates(['date', 'sym']); p = {k: x.pivot(index='date', columns='sym', values=k)[S] for k in ('open', 'close', 'adj')}; ok = p['close'].SPY.notna(); C = p['adj'][ok]; O = (p['open'] * p['adj'] / p['close'])[ok]; return O.where(O > 0), C
def weights(C, n, short):
    """每週最後一個交易日收盤的目標比重，中間不動。只用當天以前的資料"""
    v = (C.pct_change(fill_method=None).rolling(60).std() * 252 ** .5).clip(lower=.03); s = np.sign(C / C.shift(n) - 1); s = s if short else s.clip(lower=0); a = 1 / v.where(s.notna()); w = (a.div(a.sum(axis=1), axis=0)).clip(upper=.15) * s
    k = C.index.to_series().dt.to_period('W'); return w.where(k != k.shift(-1)).ffill().fillna(0)   # 最後一列當作週末，只影響最後一天
def run(O, C, n, short):
    w = weights(C, n, short); h = w.shift(1).fillna(0); r = O.shift(-1) / O - 1   # t-1 收盤的決定，t 開盤換好，賺 t 開盤到 t+1 開盤
    chg = (h - h.shift(1).fillna(0)).abs(); return (h * r.fillna(0)).sum(axis=1) - chg.sum(axis=1) * costs.US - h.clip(upper=0).abs().sum(axis=1) * .01 / 252, h, r
def slow(O, C, n, short, days):
    """用迴圈重寫一次來核對：每天只給它看到前一天為止的資料"""
    out = []; old = np.zeros(len(S)); idx = C.index
    for t in range(len(idx) - days, len(idx) - 1):
        P = C.iloc[:t]; wk = [i for i in range(len(P)) if i == len(P) - 1 and (idx[t].isocalendar()[:2] != idx[i].isocalendar()[:2]) or i < len(P) - 1 and idx[i + 1].isocalendar()[:2] != idx[i].isocalendar()[:2]][-1]; Q = P.iloc[:wk + 1]; v = np.maximum(Q.iloc[-61:].pct_change(fill_method=None).iloc[1:].std().to_numpy() * 252 ** .5, .03); s = np.sign(Q.iloc[-1] / Q.iloc[-1 - n] - 1).to_numpy(); s = s if short else np.maximum(s, 0); new = np.minimum(1 / v / (1 / v).sum(), .15) * s
        out.append((new * (O.iloc[t + 1] / O.iloc[t] - 1).to_numpy()).sum() - abs(new - old).sum() * costs.US - np.maximum(-new, 0).sum() * .01 / 252); old = new
    return np.array(out)[1:]
if __name__ == '__main__':
    O, C = load(); print('開始日', C.apply(lambda x: x.first_valid_index()).dt.date.max(), '缺開盤', int((O.isna() & C.notna()).sum().sum())); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 240); rows, keep = [], {}
    for sh in (False, True): f = run(O, C, 63, sh)[0]; assert np.allclose(f.iloc[-120:-1].to_numpy()[1:], slow(O, C, 63, sh, 120), atol=1e-12)
    print('和慢速寫法一樣'); b = (O.SPY.shift(-1) / O.SPY - 1).loc['2008':].fillna(0); eq = pd.concat([(O[g].shift(-1) / O[g] - 1).mean(axis=1) for g in G.values()], axis=1).mean(axis=1).loc['2008':].fillna(0)
    def row(n, r, good=np.nan, avg=np.nan): s = stats.split(r); A, B, E = s['learn'], s['check'], s['exam']; al, t = stats.alpha(r.loc[:'2024'], b, 252); rows.append(dict(策略=n, 學習夏普=A['sharpe'], 驗證夏普=B['sharpe'], 學習每月=A['m_mean'], 驗證每月=B['m_mean'], 學習最深跌=A['mdd'], 驗證最深跌=B['mdd'], 賺錢參數比例=good, 平均投入=avg, 扣SPY每年=al, t值=t, 通過=bool(A['sharpe'] > .3 and B['sharpe'] > .5 and B['sharpe'] > A['sharpe'] / 2 and good > .6), 參考夏普=E['sharpe'], 參考每月=E['m_mean'], 參考最深跌=E['mdd']))
    for sh, n in ((False, '只做多'), (True, '多空都做')):
        Z = {k: run(O, C, k, sh) for k in LB}; X = pd.DataFrame({k: z[0] for k, z in Z.items()}).loc['2008':]; keep[n] = X.mean(axis=1); row(n, keep[n], min((X.loc[i:j].mean() > 0).mean() for i, j in (stats.LEARN, stats.CHECK)), np.mean([z[1].loc['2008':].abs().sum(axis=1).mean() for z in Z.values()]))
        for k in LB: row(f'　{n} {k} 天', X[k])
        g = pd.DataFrame({c: sum((z[1][v] * z[2][v].fillna(0)).sum(axis=1) for z in Z.values()) / 4 for c, v in G.items()}).loc['2008':'2024']; print(n, '各類一年貢獻（扣成本前）', (g.mean() * 252).round(4).to_dict()); y = keep[n]; print('  2009–2024 不含 2008 的夏普', round(stats.sharpe(y.loc['2009':'2024']), 2), {str(q): round(float((1 + v).prod() - 1), 3) for q, v in y.groupby(y.index.year)})
    row('四類平均買了放著', eq); row('SPY 買了放著', b); rows[-1] |= dict(扣SPY每年=np.nan, t值=np.nan); t = pd.DataFrame(rows); t.to_csv(engine.RES / 'O_trend16.csv', index=False, float_format='%.4f'); print(t.round(3).to_string(index=False)); pd.DataFrame(keep).to_pickle(engine.DATA / 'rets' / 'O_trend16.pkl')
    print('和 SPY 的相關（到 2024）', pd.DataFrame(keep).loc[:'2024'].corrwith(b.loc[:'2024']).round(2).to_dict())

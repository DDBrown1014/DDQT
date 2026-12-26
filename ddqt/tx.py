"""台指期：把各月合約接成可以真的交易的每日報酬"""
import json, functools
import numpy as np, pandas as pd
from .engine import DATA
F = DATA / 'finmind'

def raw(name):
    f = next(F.glob(name + '*.json')); return pd.DataFrame(json.loads(f.read_text())['data'])

@functools.lru_cache
def tx():
    f = DATA / 'tx.pkl'   # 算一次要 20 秒，存起來；改了這個函式要刪掉它
    if f.exists(): return pd.read_pickle(f)
    d = raw('TaiwanFuturesDaily_data_id_TX'); d = d[d.contract_date.str.fullmatch(r'\d{6}')]; d['date'] = pd.to_datetime(d.date)
    day = d[d.trading_session == 'position']; day = day[(day.open > 0) & (day.close > 0)]
    O, C, V = (day.pivot_table(index='date', columns='contract_date', values=k) for k in ('open', 'close', 'volume'))
    H, L = (day.pivot_table(index='date', columns='contract_date', values=k) for k in ('max', 'min'))
    n = d[(d.trading_session == 'after_market') & (d.open > 0)]
    NO, NC = (n.pivot_table(index='date', columns='contract_date', values=k).reindex(index=O.index, columns=O.columns) for k in ("open", "close"))
    last = {c: O[c].last_valid_index() for c in O}   # 最後交易日，掛牌時就公告了
    out = []
    for i in range(1, len(O.index) - 1):
        p, t, u = O.index[i - 1], O.index[i], O.index[i + 1]
        ok = [c for c in O if last[c] >= u and V.at[p, c] > 0 and O.at[t, c] > 0 and O.at[u, c] > 0]   # 只用前一天的成交量挑合約，而且明天還沒到期
        if not ok: continue
        c = max(ok, key=lambda k: V.at[p, k])
        out.append(dict(date=t, k=c, roo=O.at[u, c] / O.at[t, c] - 1, open=O.at[t, c], close=C.at[t, c], high=H.at[t, c], low=L.at[t, c], day=C.at[t, c] / O.at[t, c] - 1,
                        night=NC.at[t, c] / NO.at[t, c] - 1 if NO.at[t, c] > 0 else np.nan, gap_pn=NO.at[t, c] / C.at[p, c] - 1 if NO.at[t, c] > 0 else np.nan, gap_nd=O.at[t, c] / NC.at[t, c] - 1 if NC.at[t, c] > 0 else np.nan,
                        rcc=C.at[t, c] / C.at[p, c] - 1 if C.at[p, c] > 0 else np.nan))
    x = pd.DataFrame(out).set_index('date'); x['px'] = (1 + x.rcc.fillna(0)).cumprod()   # 換月已還原的價格，只用來算訊號
    x['hi'], x['lo'] = x.px * x.high / x.close, x.px * x.low / x.close
    x.to_pickle(f); return x

@functools.lru_cache
def retail():
    """小台散戶多空比 =（三大法人空單 − 多單）÷ 全部未平倉。正的代表散戶偏多"""
    i = raw('TaiwanFuturesInstitutionalInvestors_data_id_MTX'); i['date'] = pd.to_datetime(i.date)
    g = i.groupby('date')[['long_open_interest_balance_volume', 'short_open_interest_balance_volume']].sum()
    m = raw('TaiwanFuturesDaily_data_id_MTX'); m = m[(m.trading_session == 'position') & ~m.contract_date.str.contains('/')]; m['date'] = pd.to_datetime(m.date)
    oi = m.groupby('date').open_interest.sum(); oi = oi[oi > 0]
    return ((g.iloc[:, 1] - g.iloc[:, 0]) / oi).dropna()

@functools.lru_cache
def margin():
    m = raw('TaiwanStockTotalMarginPurchaseShortSale'); m = m[m.name == 'MarginPurchaseMoney']; m['date'] = pd.to_datetime(m.date)
    return m.set_index('date').TodayBalance.astype(float).sort_index()

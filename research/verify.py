"""自我驗算：不用 ddqt 的回測核心，直接讀原始資料、用迴圈一天一天算，和主程式的數字比。這不能取代別人來審查"""
import sys, json, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt.engine import DATA
def raw(p): return pd.DataFrame(json.loads(next((DATA / 'finmind').glob(p + '*.json')).read_text())['data'])
R = lambda f, n: pd.read_pickle(DATA / 'rets' / f'{f}.pkl')[n]
sr = lambda r, k: r.mean() / r.std() * k ** .5
d = raw('TaiwanFuturesDaily_data_id_TX'); d = d[(d.trading_session == 'position') & d.contract_date.str.fullmatch(r'\d{6}') & (d.open > 0)].sort_values(['date', 'contract_date'])
days = sorted(d.date.unique()); near = {t: g.iloc[0] for t, g in d.groupby('date')}; book = {(a, b): (o, c) for a, b, o, c in zip(d.date, d.contract_date, d.open, d.close)}
def tx(sig):   # 近月合約，最後交易日當天開盤換月；一天一天模擬
    lastday = d.groupby('contract_date').date.max().to_dict(); pos, k, eq, out = 0., None, 1., []
    for i in range(1, len(days) - 1):
        t, n = days[i], days[i + 1]; c = next((c for c in d[d.date == t].contract_date if lastday[c] >= n), None) if (k is None or lastday[k] < n) else k; new = sig.get(days[i - 1], 0.)
        fee = (abs(new - pos) if c == k else abs(new) + abs(pos)) * .00027; o0, o1 = book[(t, c)][0], book.get((n, c), (np.nan,))[0]; g = (o1 / o0 - 1) if o1 == o1 else 0.; out.append((t, new * g - fee)); pos, k = new, c
    return pd.Series(dict(out)).rename(lambda s: pd.Timestamp(s))
px, adj, prev = [], 1., None   # 換月還原：用同一個合約的收盤算每天漲跌
for i, t in enumerate(days):
    c = near[t].contract_date if (d[d.date == t].contract_date.size == 1 or True) else None
    if i and (days[i - 1], c) in book: adj *= book[(t, c)][1] / book[(days[i - 1], c)][1]
    px.append(adj)
px = pd.Series(px, days); s60 = (px > px.rolling(60).mean()).astype(float).to_dict(); a = tx(s60); b = R('A_tx_trend', '均線60 只做多'); q = slice('1999', '2024')
print(f"台指期 60 日均線只做多：重算夏普 {sr(a[q], 252):.3f}，主程式 {sr(b[q], 252):.3f}；每日報酬相關 {a[q].corr(b[q]):.4f}")
i = raw('TaiwanFuturesInstitutionalInvestors_data_id_MTX').groupby('date')[['long_open_interest_balance_volume', 'short_open_interest_balance_volume']].sum(); m = raw('TaiwanFuturesDaily_data_id_MTX'); m = m[(m.trading_session == 'position') & ~m.contract_date.str.contains('/')].groupby('date').open_interest.sum()
v = ((i.iloc[:, 1] - i.iloc[:, 0]) / m[m > 0]).dropna(); z = (v - v.rolling(20).mean()) / v.rolling(20).std(); f = (-np.sign(z)).reindex(days).ffill().fillna(0).to_dict(); a = tx(f); b = R('C_tx_contrarian', '散戶多空比反著做 20天 z>0'); q = slice(b.index[0], '2024')
print(f"小台散戶多空比反著做 20 天：重算夏普 {sr(a[q], 252):.3f}，主程式 {sr(b[q], 252):.3f}；相關 {a[q].corr(b[q]):.4f}")

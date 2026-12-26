"""紙上交易：把策略的「比重」換成真的買得到的口數和股數，一天一天記帳。

回測假設比重可以無限細分、每天免費調整、不管匯率。真的帳戶做不到，這裡就是量這個差距。
重跑歷史和每天記帳用同一個 step()，才不會兩邊算法不一樣。"""
import json, os
import numpy as np, pandas as pd
from . import costs, engine

# 下面這些在看到任何紙上交易的結果之前就寫死。手續費低消是假設，等 G6 查到官方數字再改
SET = dict(微台每點=10, 不調整的範圍=.20, 台股最小下單=5000, 美股最小下單=20000, 台股最低手續費=20, 美股最低手續費=100, 減半=-.20, 全停=-.30)

def shares(M, lag=1):
    """各市場的比重：過去 60 個日曆日波動的倒數，和 research/portfolio.py 一樣。lag＝用幾天以前的資料"""
    v = (M.fillna(0).rolling(60).std() * 365 ** .5).clip(lower=.05).where(M.rolling(60, min_periods=20).count() >= 20)
    w = (1 / v).shift(lag); return w.div(w.sum(axis=1), axis=0)

def asof(pos, dates):
    """收盤後決定的部位 → 每個交易日開盤要用的部位（只看得到前一天以前的決定）"""
    p = pos.to_frame() if isinstance(pos, pd.Series) else pos; i = p.index.searchsorted(dates, side='left') - 1
    v = np.where((i >= 0)[:, None], np.nan_to_num(p.to_numpy(float))[np.maximum(i, 0)], 0.); return pd.DataFrame(v, dates, p.columns)

def book(names, start, end):
    """回傳：每個標的每天的目標比重 T、回測每天的報酬、各市場比重"""
    dates = pd.date_range(start, end); M, P = {}, {}
    for m, sl in names.items():
        rs, ps = [], []
        for f, params in sl.values():
            r, q = (pd.read_pickle(engine.DATA / d / f'{f}.pkl') for d in ('rets', 'pos')); rs.append(pd.DataFrame({k: r[k] for k in params}).mean(axis=1)); a = 1 / len(params) / len(sl)
            for k in params:
                x = q[k]
                if isinstance(x, pd.DataFrame) and 'sym' in x: x = x[(x.date >= dates[0]) & (x.date <= dates[-1])].pivot_table(index='date', columns='sym', values='w', aggfunc='sum').reindex(dates).fillna(0)
                else: x = asof(x.rename('TX') if isinstance(x, pd.Series) and x.name not in US + ['00631L.TW'] else x, dates)
                ps.append(x * a)
        M[m] = pd.concat([r.reindex(pd.date_range(min(dates[0] - pd.Timedelta(days=200), r.index[0]), dates[-1])) for r in rs], axis=1).mean(axis=1); P[m] = pd.concat(ps).groupby(level=0).sum()
    M = pd.DataFrame(M).loc[dates[0] - pd.Timedelta(days=200):]; w = shares(M); bt = align(w, M).reindex(dates)
    T = pd.concat([P[m].mul(w[m].reindex(dates), axis=0) for m in P]).groupby(level=0).sum().fillna(0); return T, bt, w.reindex(dates), M

US = ['SPY', 'QQQ', 'TQQQ', 'UPRO', 'SOXL', 'EFA', 'EEM', 'TLT', 'GLD', 'IEF', 'DBC']

def step(b, d, S=SET):
    """記一天的帳。b：現金、各標的市值、最高淨值、風控等級。d：當天各標的的漲跌 r、一單位多少錢 px、目標 tg、有沒有開盤 op、漲停買不到 lim、換月 roll"""
    v = b['val'] * (1 + np.where(d['op'], np.nan_to_num(d['r']), 0.)); nav = b['cash'] + v.sum(); peak = max(b['peak'], nav); dd = nav / peak - 1
    lv = min(b['level'], 0. if dd <= S['全停'] else .5 if dd <= S['減半'] else 1.)   # 只會往下降，要使用者自己解除
    want = d['tg'] * nav * lv; tx, us = d['tx'], d['us']; ok = d['op'] & (np.nan_to_num(d['px']) > 0); px = np.where(ok, d['px'], 1.)
    n = np.where(tx, np.round(want / px), np.floor(want / px + 1e-9)); new = n * px; ch = np.where(ok, new - v, 0.)
    big = np.abs(ch) >= np.maximum(np.where(tx, 1., np.where(us, S['美股最小下單'], S['台股最小下單'])), S['不調整的範圍'] * want); go = ok & d.get('go', True) & (np.abs(ch) > 1e-6) & (big | ((new == 0) & (v > 0)) | (lv < b['level'])) & ~(d['lim'] & (ch > 0))
    ch = np.where(go, ch, 0.); fee = np.where(go, np.maximum(np.abs(ch) * np.where(ch > 0, d['buy'], d['sell']), np.where(tx, 0., np.where(us, S['美股最低手續費'], S['台股最低手續費']))), 0.) + np.abs(v) * d['roll']
    v = v + ch; cash = b['cash'] - ch.sum() - fee.sum(); held = np.minimum(v, want).sum() / want.sum() if want.sum() > 0 else np.nan
    return dict(cash=cash, val=v, peak=peak, level=lv), dict(淨值=cash + v.sum(), 投入=v.sum() / nav, 買到的比例=held, 下單筆數=int(go.sum()), 成本=fee.sum(), 週轉=np.abs(ch).sum() / nav, 回落=dd, 風控=lv)

def align(w, M):
    """回測把「今天開盤到下次開盤」記在今天，帳戶要到下次開盤才看得到。每個市場改記到自己的下一個開盤日，兩邊才能比"""
    out = 0.
    for m in M: c = (w[m] * M[m]).loc[M[m].notna()]; out = pd.Series(c.to_numpy()[:-1], c.index[1:]).reindex(M.index).fillna(0) + out
    return out

def opened(cap): return lambda n: dict(cash=float(cap), val=np.zeros(n), peak=float(cap), level=1.)

def feed(T, fx_on=True):
    """每個標的的開盤價、漲跌、有沒有開盤。TX 用微台（一點 10 元），美股換成台幣"""
    from . import tx, stocks
    T = T if 'TX' in T else T.assign(TX=0.); dates, cols = T.index, T.columns; x = tx.tx(); d = pd.read_pickle(engine.DATA / 'yahoo' / 'us.pkl'); d['ao'] = d.open * d.adj / d.close
    r, px, op, lim = (pd.DataFrame(v, dates, cols) for v in (np.nan, np.nan, False, False)); roll = pd.DataFrame(0., dates, cols)
    r['TX'] = x.roo.shift(1).reindex(dates); px['TX'] = (x.open * SET['微台每點']).reindex(dates); op['TX'] = px.TX.notna(); roll['TX'] = ((x.k != x.k.shift()) * 2. * costs.TX).reindex(dates).fillna(0)
    f = d[d.sym == 'TWD=X'].set_index('date').close; f = f[~f.index.duplicated()].reindex(pd.date_range(f.index[0], dates[-1])).ffill().shift(1).reindex(dates)   # 前一天的匯率
    for s in [c for c in cols if c in US or c == '00631L.TW']:
        q = d[(d.sym == s) & (d.open > 0)].drop_duplicates('date').set_index('date'); k = pd.DataFrame(dict(ao=q.ao, o=q.open, f=f.reindex(q.index) if s in US and fx_on else 1.)); g = (k.ao * k.f).pct_change(); usd = f if s in US else 1.
        r[s] = g.reindex(dates); px[s] = q.open.reindex(dates) * usd; op[s] = q.open.reindex(dates).notna() & px[s].notna()
    st = [c for c in cols if c not in US + ['TX', '00631L.TW']]; O, C, _ = stocks.panel(); bad = (C[st].pct_change(fill_method=None).abs() > .105).shift(-1, fill_value=False)
    Rs = (O[st].shift(-1) / O[st] - 1).clip(-.21, .21).mask(bad).fillna(0).shift(1); raw = raw_open(st)
    r[st] = Rs.reindex(dates); px[st] = raw.reindex(index=dates, columns=st); op[st] = px[st].notna() & O[st].reindex(dates).notna(); lim[st] = (O[st] / C[st].shift(1) - 1 >= .09).reindex(dates, fill_value=False)
    tw = np.array([c not in US and c != 'TX' for c in cols]); buy = np.where(cols == 'TX', costs.TX, np.where(tw & (cols != '00631L.TW'), costs.TW_BUY, costs.US)); sell = np.where(tw & (cols != '00631L.TW'), costs.TW_SELL, buy)
    A = {k: v.to_numpy() for k, v in dict(r=r, px=px, op=op, lim=lim, roll=roll, tg=T).items()}; c = dict(tx=cols == 'TX', us=np.isin(cols, US), buy=buy, sell=sell)
    return lambda i: {k: v[i] for k, v in A.items()} | c

def raw_open(st):
    """沒有還原權息的開盤價，算買幾股用。已下市的從 FinMind 補"""
    d = pd.read_pickle(engine.DATA / 'yahoo' / 'tw.pkl'); d = d[['date', 'sym', 'open', 'close']]; d = d[d.sym.str[:4].isin(st)]; d = pd.DataFrame(dict(date=d.date, sym=d.sym.str[:4], o=np.where(d.open > 0, d.open, d.close))); add = [d]
    for s in set(st) - set(d.sym):
        p = engine.DATA / 'finmind' / 'TaiwanStockPrice' / f'{s}.json'
        if p.exists(): q = pd.DataFrame(json.loads(p.read_text())['data']); q = q[q.close > 0]; add.append(pd.DataFrame(dict(date=pd.to_datetime(q.date), sym=s, o=np.where(q.open > 0, q.open, q.close))))
    return pd.concat(add).drop_duplicates(['date', 'sym']).pivot(index='date', columns='sym', values='o')

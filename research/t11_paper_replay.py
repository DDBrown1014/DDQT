"""紙上交易的記帳方式，先用 2015–2024 重跑：真的只能買整口、整股，還有低消和匯率，和回測差多少？考試段不看"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, paper, stats
N = json.loads((pathlib.Path(__file__).parents[1] / '紙上交易' / '名單.json').read_text()); T, bt, w, M = paper.book(N, '2015-04-01', '2024-12-30')
F = {fx: paper.feed(T, fx) for fx in (True, False)}; out = []; S = T.index[[F[True](i)['op'].any() for i in range(len(T))]]; bt = bt.reindex(S); keep = {'回測': bt}
def go(name, cap, fx=True):
    b = paper.opened(cap)(T.shape[1]); L = []
    for i in range(len(T)): b, x = paper.step(b, F[fx](i)); L.append(x)
    L = pd.DataFrame(L, T.index); r = L.淨值.pct_change().fillna(L.淨值.iloc[0] / cap - 1).reindex(S); keep[name] = r; return r, L
def row(name, r, L=None):
    m, mb = stats.monthly(r), stats.monthly(bt); d = m - mb
    out.append(dict(帳戶=name, 每月=m.mean(), 夏普=stats.sharpe(r, len(S) / len(T) * 365), 最深跌=stats.maxdd(r), 每月比回測=d.mean(), 每月差多少=d.abs().mean(), 差超過半趴的月份=(d.abs() > .005).mean(), 每日相關=r.corr(bt), 買到的比例=np.nan if L is None else L.買到的比例.mean(), 每年成本=np.nan if L is None else (L.成本 / L.淨值).sum() / len(L) * 365, 每月下單=np.nan if L is None else L.下單筆數.sum() / len(m), 最高投入=np.nan if L is None else L.投入.max()))
row('回測', bt); w2 = paper.shares(M, 2); row('回測，比重晚一天算', paper.align(w2, M).reindex(S))
for n, c, fx in (('錢無限多，不算匯率', 1e12, False), ('錢無限多，算匯率', 1e12, True), ('1,000 萬', 1e7, True), ('300 萬', 3e6, True), ('100 萬', 1e6, True)): row(n, *go(n, c, fx))
t = pd.DataFrame(out); t.to_csv(engine.RES / 'paper_replay.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); print(t.round(4).to_string(index=False)); pd.to_pickle(keep, engine.DATA / 'paper_replay.pkl')

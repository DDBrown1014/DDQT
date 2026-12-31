"""自動化帳戶重跑 2015/4–2024/12（docs/01 第 20 條）。只檢查程式，不選策略，2025 年以後不看。
一、委託清單直接用開盤價算：要和原本的算法一樣。二、用前一天「開盤」的舊價格算股數：差多少（實際用前一天收盤，會比這裡準）"""
import sys, pathlib, json, tempfile; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest import mock
from ddqt import engine, paper, stats
from auto.five import Five, RULE, SCALE, rows
LIM = paper.SET | dict(減半=RULE.dd_half, 全停=RULE.dd_stop); WIDE = replace(RULE, day_loss=-1., max_orders=10 ** 6, per_symbol=9., gross=9., band=9.)
def go(a):
    name, cap, mode = a; N = json.loads((pathlib.Path(__file__).parents[1] / '紙上交易' / '名單.json').read_text()); T, bt, *_ = paper.book(N, '2015-04-01', '2024-12-30'); T = T.loc[:, T.max() > 0]; T = T if 'TX' in T else T.assign(TX=0.); F = paper.feed(T); C = T.columns; us = np.isin(C, paper.US); out, hit, why = [], Counter(), Counter(); last = np.full(len(C), np.nan)
    if mode == '原本的算法':
        b = paper.opened(cap)(len(C))
        for i in range(len(T)): f = F(i); b, x = paper.step(b, f | dict(tg=f['tg'] * SCALE), LIM); out.append((x['淨值'], x['下單筆數'], x['成本'], f['op'].any()))
    else:
        def log(what, level='', **k):
            if level == '警報': hit[what] += 1; [why.update([w]) for w in k.get('why', []) if isinstance(k.get('why'), list)]
        with tempfile.TemporaryDirectory() as t, mock.patch('auto.five.save', lambda *a: 0), mock.patch('auto.orders.save', lambda *a: 0), mock.patch('auto.broker.save', lambda *a: 0):   # 重跑十年不用每一步寫硬碟
            b = Five(t, cap, log, risk=WIDE if mode == '用開盤價算股數' else RULE)
            for i, d in enumerate(T.index):
                f = F(i); day = str(d.date()); e = rows(f, C); tg = dict(zip(C, f['tg'])); p = e if mode == '用開盤價算股數' else {c: dict(px=last[j], r=0.) for j, c in enumerate(C) if last[j] > 0}
                for m, k in (('台灣', ~us), ('美國', us)):
                    if f['op'][k].any(): b.prepare(day, m, {c: v for c, v, z in zip(C, f['tg'], k) if z and v > 0}, p)
                x = b.execute(day, e); hit['對不上'] += x['對帳'] != '一致'; hit['成交'] += x['成交']; hit['沒成交'] += x['沒成交']; hit['最多一天幾張'] = max(hit['最多一天幾張'], x['委託']); out.append((x['淨值'], x['成交'], x['成本'], f['op'].any())); last = np.where(f['op'], f['px'], last)
            q, c = b.replay(); assert abs(c - b.b.cash()) < 1 and all(abs(q.get(k, 0) - v) < 1e-6 for k, v in b.b.positions().items())   # 十年的訂單從頭加一次，部位和現金都要對
    r = pd.DataFrame(out, T.index, ['淨值', '筆數', '成本', '開盤']); return name, cap, mode, r, bt, dict(hit), dict(why)
if __name__ == '__main__':
    J = [(f'{c // 10000} 萬', c, m) for c in (3_000_000, 1_000_000) for m in ('用舊價格算股數', '用開盤價算股數', '原本的算法')]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(go, J))
    base = {(a, m): r for a, c, m, r, *_ in R}; res = []
    for a, c, m, r, bt, hit, why in R:
        k = r.開盤; y = r.淨值[k].pct_change().fillna(r.淨值[k].iloc[0] / c - 1); z = base[a, '原本的算法'].淨值; g = (r.淨值 / z - 1); q = (r.淨值 / r.淨值.shift(63) - z / z.shift(63)).abs(); res.append(dict(帳戶=a, 算法=m, 每月=stats.monthly(y).mean(), 一年=(r.淨值.iloc[-1] / c) ** (365 / len(r)) - 1, 最深跌=stats.maxdd(y), 每月幾筆=r.筆數.sum() / len(r) * 30.4, 成本占比=r.成本.sum() / r.淨值.mean() / (len(r) / 365), 淨值最多差=g.abs().max(), 三個月最多差=q.max(), 三個月差超過半趴=(q > .005).mean())); print(a, m, hit, why)
    b7 = (bt * SCALE)[R[0][3].開盤]; res.append(dict(帳戶='', 算法='回測放七成', 每月=stats.monthly(b7).mean(), 一年=(1 + b7).prod() ** (365 / len(bt)) - 1, 最深跌=stats.maxdd(b7))); t = pd.DataFrame(res); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 220); t.to_csv(engine.RES / 'auto_replay.csv', index=False, float_format='%.6f'); print(t.round(5).to_string(index=False))

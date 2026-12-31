"""自動化模組：先用人工價格確認規則和寫的一樣，再確認看不到未來"""
import sys, pathlib, unittest; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parents[1] / 'research')]
import numpy as np, pandas as pd
from dataclasses import replace
from auto.config import Strategy, Risk, Cost
from auto.strategy import Pos, features, decide, size, stop_price
import t27_pullback as W
S, R = Strategy(), Risk(); FREE = Cost(0, 0, 0, 0)
def fake(seed, n=900, sym=('SPY', 'EEM', '0050.TW')):
    out = {}
    for i, k in enumerate(sym):
        g = np.random.default_rng(seed + i); c = 100 * np.exp(np.cumsum(g.normal(.0005, .011, n))); o = np.r_[100., c[:-1]] * np.exp(g.normal(0, .003, n)); w = np.exp(np.abs(g.normal(0, .004, (2, n)))); out[k] = pd.DataFrame(dict(open=o, high=np.maximum(o, c) * w[0], low=np.minimum(o, c) / w[1], close=c), pd.bdate_range('2015-01-01', periods=n))
    return out
class 規則(unittest.TestCase):
    def test_三格買滿又停損_剛好賠百分之一(s):
        for a in (.5, 1., 2.): u = size(1e6, 100., a, S, replace(R, per_symbol=99.)); p = Pos(3, u, 100., 100 - 2 * a, a); s.assertAlmostEqual(sum((100 - i * a - stop_price(p, S)) * u for i in range(3)), 1e4)
    def test_單一標的不超過三成(s): s.assertAlmostEqual(size(1e6, 100., .01, S, R) * 3 * 100, 3e5)
    def test_買賣條件(s):
        f = pd.Series({'close': 95., 'trend': 90., 'up': True, 'mean': 100., 'z': -1.6, 'atr': 1., 'ready': True}); g = lambda **k: pd.Series(f.to_dict() | {q.replace('_', ''): v for q, v in k.items()}); h = Pos(1, 10., 96.5, 96.5, 1.)
        s.assertEqual(decide(Pos(), f, S)[0], '買'); s.assertIsNone(decide(Pos(), g(z=-1.4), S)); s.assertIsNone(decide(Pos(), g(up=False), S)); s.assertIsNone(decide(Pos(), g(atr=3.), S)); s.assertIsNone(decide(Pos(wait=True), f, S)); s.assertIsNone(decide(Pos(), g(ready=False), S))
        s.assertEqual(decide(h, f, S), ('買', '補第 2 格')); s.assertIsNone(decide(h, g(close=95.6), S)); s.assertIsNone(decide(replace(h, lots=3), f, S)); s.assertEqual(decide(h, g(close=100.), S)[1], '回到均線，獲利了結'); s.assertEqual(decide(h, g(close=89.), S)[1], '跌破長期均線'); s.assertEqual(decide(replace(h, days=10), f, S)[1], '抱太久')
class 回測(unittest.TestCase):
    def test_看不到未來_把後面的資料換掉前面一個數字都不變(s):
        D = fake(3); cut = D['SPY'].index[700]; E = {k: d.copy() for k, d in D.items()}; F = fake(99)
        for k in E: E[k].loc[E[k].index > cut] = F[k].loc[F[k].index > cut]
        a, b = (W.simulate(x, S, R)[0].loc[:cut] for x in (D, E)); np.testing.assert_array_equal(a, b); s.assertGreater((a != 0).sum(), 100)
    def test_每天的淨值和逐筆損益對得起來(s):   # 找每一個空手的日子，淨值的變化要剛好等於到那天為止每一筆的賺賠
        for seed in range(4):
            r, t, e, _ = W.simulate(fake(seed), S, R); v = (1 + r).cumprod(); b = v.shift(fill_value=1.); s.assertGreater(len(t), 15); s.assertLessEqual(e.max(), 1.02); t['錢'] = t.損益 * b.reindex(t.進場).to_numpy(); z = [d for d in e.index[(e.abs() < 1e-9)] if d > t.出場.min()]; s.assertGreater(len(z), 50)
            for d in z: s.assertAlmostEqual(v[d] - 1, t.錢[t.出場 <= d].sum(), 9)
    def test_成本越高賺越少(s):
        D = fake(5); f = lambda c: (1 + W.simulate(D, S, R, cost=c)[0]).prod(); s.assertGreater(f(0), f(1)); s.assertGreater(f(1), f(2))
    def test_停損_跳空用開盤價_沒跳空用停損價(s):
        D = fake(1); r, t, *_ = W.simulate(D, S, R, FREE); q = t[t.原因 == '停損']; s.assertGreater(len(q), 0); s.assertGreater(t.損益.min(), -.02)
        d = fake(1, sym=('SPY',)); r, t, *_ = W.simulate(d, S, R, FREE); k = t.iloc[0]; x = d['SPY']; i = x.index.get_loc(k.進場); x.iloc[i + 1] = [50., 51., 49., 50.]; r2, t2, *_ = W.simulate(d, S, R, FREE); s.assertAlmostEqual(t2.iloc[0].報酬, 50 / x.open.iloc[i] - 1); s.assertEqual(t2.iloc[0].原因, '停損')
if __name__ == '__main__': unittest.main()

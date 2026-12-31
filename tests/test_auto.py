"""自動化模組：先用人工價格確認規則和寫的一樣，再確認看不到未來"""
import sys, pathlib, unittest; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parents[1] / 'research')]
import numpy as np, pandas as pd
from dataclasses import replace
from auto.config import Strategy, Risk, Cost
from auto.strategy import Pos, features, decide, size, stop_price
import t27_pullback as W
import json, tempfile
from unittest import mock
from auto import data, risk
from auto.broker import Paper, Order, Lost, Rejected, Live
from auto.orders import Orders
from auto.run import Bot
SEEDS = 1, 5   # 挑過的人工價格：合起來每一種出場、買滿三格、減半和鎖住都會走到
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
    def test_指標看不到未來_連一天都不行(s):
        d = fake(3)['SPY']; e = d.copy(); e.iloc[701:] = fake(99)['SPY'].iloc[701:]; a, b = features(d, S), features(e, S); pd.testing.assert_frame_equal(a.iloc[:701], b.iloc[:701]); s.assertFalse(np.allclose(a['mean'].iloc[701:], b['mean'].iloc[701:]))
        for i in (400, 555, 701): pd.testing.assert_series_equal(features(d.iloc[:i], S).iloc[-1], a.iloc[i - 1])   # 只給到那一天，和給全部，那一天的指標要一樣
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
def quiet(*a, **k): pass
class Crash(Exception): pass
def replay(D, seed=None, risk_=replace(R, day_loss=-1.)):
    """讓自動化程式一天一天走完。seed 有給：每一步隨機斷線，還會在送單和存檔的前後隨機當機重開"""
    g = np.random.default_rng(seed or 0); n = dict(斷線=0, 當機=0)
    def fault(step, o):
        if seed is None: return
        u = g.random()
        if u < .12: n['斷線'] += 1; raise Lost(step)
        if u < .20: n['當機'] += 1; raise Crash(step)
    from auto.broker import save as real
    def saving(p, x):
        u = g.random() if seed is not None else 1.
        if u < .04: n['當機'] += 1; raise Crash('存檔前')
        real(p, x)
        if u > .96 and seed is not None: n['當機'] += 1; raise Crash('存檔後')
    with tempfile.TemporaryDirectory() as t, mock.patch('auto.run.save', saving), mock.patch('auto.orders.save', saving):
        bk = Paper(t, 1e6, Cost(min_fee={'US': 0., 'TW': 0.}), fault); new = lambda: Bot(t, bk, quiet, S, risk_, wait=quiet); b = new(); nav = {}
        def do(f):
            nonlocal b
            for _ in range(60):
                try: return f()
                except (Crash, Lost): b = new()   # 整個程式重開，只靠存檔接著做
            raise AssertionError('一直做不完')
        for d in sorted(set().union(*[x.index for x in D.values()]))[200:]:   # 前 200 天指標還沒好，不會有動作
            T = {k: x.loc[d] for k, x in D.items() if d in x.index}; bk.price = {k: x.open for k, x in T.items()}; day = str(d.date()); do(lambda: b.open_(day, bk.price))
            for k, x in T.items():
                p = b.pos.get(k, Pos())
                if p.lots and x.low <= stop_price(p, S): bk.price = {k: min(x.open, stop_price(p, S))}; do(lambda: b.intraday(day, k, bk.price[k]))
            do(lambda: b.close_(day, {k: D[k].loc[:d] for k in T})); nav[d] = b.x['nav']
        return pd.Series(nav), n, len(bk.x['orders'])
class 自動化(unittest.TestCase):
    def test_一天一天跑和回測一樣_斷線當機也一樣(s):
        why = set()
        for seed, rk in ((SEEDS[0], R), (SEEDS[1], replace(R, dd_half=-.003, dd_stop=-.012))):   # 第二組故意把回落上限設很小，才會走到減半和鎖住
            D = fake(seed, 700); r, t, _, lock = W.simulate(D, S, rk); why |= set(t.原因); want = (1e6 * (1 + r).cumprod()).iloc[200:]; rk = replace(rk, day_loss=-1.); a, _, k = replay(D, None, rk); np.testing.assert_allclose(a, want, rtol=1e-9); s.assertEqual(lock, rk.dd_stop == -.012)
            b, n, m = replay(D, 1, rk); np.testing.assert_allclose(b, want, rtol=1e-9); s.assertEqual(m, k); s.assertGreater(min(n.values()), 5)
        s.assertEqual(why, {'停損', '回到均線，獲利了結', '抱太久', '跌破長期均線', '帳戶跌太多，全部出清'})   # 每一種出場都要真的走過，不然等於沒測
    def test_送出後斷線_不會買兩次(s):
        with tempfile.TemporaryDirectory() as t:
            hit = []; f = lambda a, o: (hit.append(1), (_ for _ in ()).throw(Lost()))[1] if a == '送出後' and not hit else None
            b = Paper(t, 1e6, FREE, f); b.price = {'SPY': 100.}; o = Orders(b, t, quiet, wait=quiet); x = Order('a', 'SPY', '買', 10., 100., ''); o.send(x); o.send(x); s.assertEqual(b.positions(), {'SPY': 10.})
    def test_一直斷線就停下來發警報_重開只查不重送(s):
        with tempfile.TemporaryDirectory() as t:
            up = []; f = lambda a, o: None if up else (_ for _ in ()).throw(Lost()); w = []; b = Paper(t, 1e6, FREE, f); b.price = {'SPY': 100.}; o = Orders(b, t, lambda m, l='', **k: w.append(l), wait=quiet)
            with s.assertRaises(Lost): o.send(Order('a', 'SPY', '買', 10., 100., ''))
            s.assertIn('警報', w); up.append(1); o2 = Orders(b, t, quiet, wait=quiet); s.assertEqual(o2.unsure(), ['a']); s.assertIsNone(o2.lookup('a')); s.assertEqual(b.positions(), {}); s.assertEqual(o2.unsure(), [])
    def test_券商拒絕就不重送(s):
        with tempfile.TemporaryDirectory() as t:
            n = []; f = lambda a, o: (n.append(1), (_ for _ in ()).throw(Rejected('餘額不足')))[1] if a == '送出前' else None; o = Orders(Paper(t, 1e6, FREE, f), t, quiet, wait=quiet); x = Order('a', 'SPY', '買', 1., 100., ''); s.assertIsNone(o.send(x)); s.assertIsNone(o.send(x)); s.assertEqual(len(n), 1)
    def test_風控每一條都擋得住(s):
        B = lambda **k: risk.Book(**dict(nav=1e6, peak=1e6, day_start=1e6, hold={'SPY': 100.}, price={'SPY': 100., 'QQQ': 100.}) | k); buy, sell = Order('a', 'SPY', '買', 100., 100., ''), Order('b', 'SPY', '賣', 100., 100., ''); s.assertEqual(risk.check(buy, B(), R), []); s.assertEqual(risk.check(sell, B(), R), [])
        for k in (dict(killed=True), dict(matched=False), dict(fresh=False), dict(locked=True), dict(nav=8.4e5, day_start=8.4e5), dict(day_start=1.04e6), dict(sent=12), dict(price={'SPY': 106.}), dict(price={}), dict(hold={'SPY': 3600.}), dict(hold={'QQQ': 10450.})): s.assertEqual(len(risk.check(buy, B(**k), R)), 1, k)
        for k in (dict(fresh=False), dict(locked=True), dict(day_start=1.04e6), dict(sent=12), dict(price={'SPY': 80.})): s.assertEqual(risk.check(sell, B(**k), R), [], k)   # 減少風險的賣單不能被這些擋住
        for k in (dict(killed=True), dict(matched=False), dict(hold={'SPY': 99.})): s.assertEqual(len(risk.check(sell, B(**k), R)), 1, k)
    def test_資料有問題就說出來(s):
        d = fake(1, 300, ('SPY',))['SPY']; L = d.index[-1]; s.assertEqual(data.problems(d, L), []); s.assertTrue(data.problems(d.iloc[:-1], L)); s.assertTrue(data.problems(d.tail(100), L)); s.assertTrue(data.problems(None, L))
        for c, v in (('close', np.nan), ('open', 0.), ('high', 1.), ('close', d.close.iloc[-5] * .5)): e = d.copy(); e.loc[e.index[-5], c] = v; s.assertTrue(data.problems(e, L), c)
        n = []; s.assertRaises(ValueError, data.yahoo, 'SPY', get=lambda u: (n.append(u), '壞掉')[1], wait=quiet); s.assertEqual(len(n), 4)
    def test_除息後停損價跟著調整_部分成交照實記_部位對不上就全停(s):
        with tempfile.TemporaryDirectory() as t:
            D = fake(2, 620, ('SPY',)); d = D['SPY']; bk = Paper(t, 1e6, FREE); b = Bot(t, bk, quiet, S, R, wait=quiet); i = 230
            while not b.pos.get('SPY', Pos()).lots: x = d.iloc[i]; bk.price = {'SPY': x.open}; b.open_(str(d.index[i].date()), bk.price); b.close_(str(d.index[i].date()), {'SPY': d.iloc[:i + 1]}); i += 1
            p = b.pos['SPY']; a = p.first, p.atr; e = d.iloc[:i + 1].copy(); e.iloc[:-1] *= .99; b.close_(str(e.index[-1].date()), {'SPY': e}); s.assertAlmostEqual(p.first, a[0] * .99); s.assertAlmostEqual(p.atr, a[1] * .99)
            q = b.x['qty']['SPY']; f = dict(filled=q / 2, price=100.); o = Order('半', 'SPY', '賣', q, 100., '停損'); b.o.mark(o, '成交', fill=f); b.fill(o, f); s.assertAlmostEqual(b.x['qty']['SPY'], q / 2); s.assertTrue(b.pos['SPY'].lots); s.assertFalse(b.book('x', {}).matched); b.go(replace(o, id='再賣', qty=q / 2), 'x', {'SPY': 100.}); s.assertEqual(bk.positions()['SPY'], q)
    def test_真的券商還不能用(s): s.assertRaises(NotImplementedError, Live)
if __name__ == '__main__': unittest.main()

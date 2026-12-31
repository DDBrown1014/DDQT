"""五市場順勢接上自動化程式（docs/01 第 20 條）。用人工價格，和原本紙上交易的算法（ddqt/paper.py）比"""
import sys, pathlib, unittest, tempfile, json; sys.path[:0] = [str(pathlib.Path(__file__).parents[1])]
from dataclasses import replace
from unittest import mock
import numpy as np
from ddqt import paper, costs
from auto import broker
from auto.broker import Lost
from auto.five import Five, RULE, SCALE, rows
COL = np.array(['TX', '00631L.TW', 'SPY', 'TLT', '1101', '2330', '6488']); US = np.isin(COL, paper.US); TX = COL == 'TX'; WIDE = replace(RULE, day_loss=-1., max_orders=10 ** 6, per_symbol=9., gross=9., band=9.)
def quiet(*a, **k): pass
class Crash(Exception): pass
def world(seed, n=250, vol=.015):
    """每天的開盤價、漲跌、有沒有開盤、漲停、換月。沒有除息，所以價格的變化就是報酬"""
    g = np.random.default_rng(seed); px = np.array([380000., 25., 24000., 2600., 45., 1100., 310.]) * np.exp(np.cumsum(g.normal(0, vol, (n, 7)), 0)); op = np.ones((n, 7), bool); op[:, US] &= (g.random(n) > .06)[:, None]; op[:, ~US] &= (g.random(n) > .06)[:, None]; op[:, 4:] &= g.random((n, 3)) > .03; op[0] = True
    last = px[0].copy(); r = np.full((n, 7), np.nan)
    for i in range(1, n): r[i, op[i]] = px[i, op[i]] / last[op[i]] - 1; last[op[i]] = px[i, op[i]]
    r[0] = 0.; w = np.repeat(g.dirichlet(np.ones(8), n // 5 + 1)[:, :7] * [1, .5, .6, .8, .2, .2, .2], 5, 0)[:n] * (np.repeat(g.random((n // 5 + 1, 7)) > .2, 5, 0)[:n]); buy = np.where(TX, costs.TX, np.where(US | (COL == '00631L.TW'), costs.US, costs.TW_BUY)); sell = np.where(TX | US | (COL == '00631L.TW'), buy, costs.TW_SELL)
    return [dict(r=r[i], px=np.where(op[i], px[i], np.nan), op=op[i], lim=op[i] & ~US & ~TX & (g.random(7) < .05), roll=np.where(TX & op[i] & (i % 21 == 20), 2 * costs.TX, 0.), tg=w[i], tx=TX, us=US, buy=buy, sell=sell) for i in range(n)]
def days(n): return [str(d)[:10] for d in np.arange('2026-01-01', n, dtype='datetime64[D]')]
def old(W, cap, S):
    b = paper.opened(cap)(7); out = []
    for d in W: b, x = paper.step(b, d | dict(tg=d['tg'] * SCALE), S); out.append(x['淨值'])
    return np.array(out)
def new(W, cap, rk, seed=None):
    g = np.random.default_rng(seed or 0); n = dict(斷線=0, 當機=0); real = broker.save
    def fault(step, o):
        u = g.random() if seed else 1.
        if u < .10: n['斷線'] += 1; raise Lost(step)
        if u < .16: n['當機'] += 1; raise Crash(step)
    def saving(p, x):
        u = g.random() if seed else .5
        if u < .03: n['當機'] += 1; raise Crash('存檔前')
        real(p, x) if seed else None
        if u > .97: n['當機'] += 1; raise Crash('存檔後')
    with tempfile.TemporaryDirectory() as t, mock.patch('auto.five.save', saving), mock.patch('auto.orders.save', saving), mock.patch('auto.broker.save', real if seed else quiet):
        load = lambda: Five(t, cap, quiet, risk=rk, fault=fault, wait=quiet); b = load(); out = []
        def do(f):
            nonlocal b
            for _ in range(80):
                try: return f()
                except (Crash, Lost): b = load()
            raise AssertionError('一直做不完')
        for day, d in zip(days(len(W)), W):
            f = rows(d, COL); tg = dict(zip(COL, d['tg'])); do(lambda: [b.prepare(day, m, {k: v for k, v in tg.items() if (k in paper.US) == (m == '美國')}, f) for m in ('台灣', '美國')]); do(lambda: b.execute(day, f)); out.append(b.x['nav']); assert b.matched()
        return np.array(out), n, len(b.b.x['orders'])
class 五市場(unittest.TestCase):
    def test_和原本的紙上交易一毛不差(s):
        for seed, cap in ((1, 1e6), (2, 3e6), (3, 1e7)): W = world(seed, 200); a, b = old(W, cap, paper.SET | dict(減半=-.15, 全停=-.18)), new(W, cap, WIDE); np.testing.assert_allclose(b[0], a, rtol=1e-9); s.assertGreater(b[2], 60)
    def test_減半和全停也一樣(s):
        W = world(63, 200, .03); S = paper.SET | dict(減半=-.05, 全停=-.09); a, b = old(W, 3e6, S), new(W, 3e6, replace(WIDE, dd_half=-.05, dd_stop=-.09)); np.testing.assert_allclose(b[0], a, rtol=1e-9); s.assertEqual(len(set(b[0][-20:])), 1)   # 全部賣掉以後，淨值就不再動
    def test_一直斷線當機_結果還是一樣_沒有多送一張單(s):
        W = world(2, 100); a = new(W, 3e6, WIDE)
        for seed in (1, 2): b = new(W, 3e6, WIDE, seed); np.testing.assert_allclose(b[0], a[0], rtol=1e-12); s.assertEqual(a[2], b[2]); s.assertGreater(min(b[1].values()), 10)
    def one(s, t, **k): return Five(t, 1e6, k.pop('log', quiet), wait=quiet, **k)
    F = staticmethod(lambda px, r=0., **k: {'SPY': dict(px=px, r=r, op=True, lim=False, roll=0.) | k})
    def test_除息變成現金_分割改股數_淨值都不會跳(s):
        with tempfile.TemporaryDirectory() as t:
            b = s.one(t); b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); b.execute('2026-01-01', s.F(1000.)); q = b.b.positions()['SPY']; s.assertEqual(q, 210.); n, c = b.x['nav'], b.b.cash()
            b.execute('2026-01-02', s.F(980., 0.)); s.assertAlmostEqual(b.x['nav'], n); s.assertAlmostEqual(b.b.cash() - c, q * 20); s.assertEqual(b.b.positions()['SPY'], q)
            b.execute('2026-01-05', s.F(98., 0.)); s.assertAlmostEqual(b.x['nav'], n); s.assertEqual(b.b.positions()['SPY'], q * 10); s.assertTrue(b.matched()); s.assertTrue(s.one(t).matched())   # 重新載入，從訂單紀錄重算也要一樣
    def test_清單存了就不改_做過的日子不再做(s):
        with tempfile.TemporaryDirectory() as t:
            b = s.one(t); a = b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); s.assertEqual(b.prepare('2026-01-01', '美國', {'SPY': .1}, s.F(500.)), a); b.execute('2026-01-01', s.F(1010.)); s.assertIsNone(b.execute('2026-01-01', s.F(900.))); x = b.b.x['orders']['2026-01-01-SPY']; s.assertEqual((x['filled'], x['price']), (210., 1010.))   # 股數用前一天價格算，成交用開盤價
    def test_減半時兩個市場都要減_金額再小也一樣(s):
        f = lambda r: {'00631L.TW': dict(px=25. * (1 + r), r=r, op=True, lim=False, roll=0.), 'TLT': dict(px=2600., r=0., op=True, lim=False, roll=0.)}
        with tempfile.TemporaryDirectory() as t:
            b = s.one(t, scale=1.); b.prepare('2026-01-01', '台灣', {'00631L.TW': .4}, f(0.)); b.prepare('2026-01-01', '美國', {'TLT': .03}, f(0.)); b.execute('2026-01-01', f(0.)); s.assertEqual(b.b.positions()['TLT'], 11.)
            x = f(-.4); s.assertEqual(b.prepare('2026-01-02', '台灣', {'00631L.TW': .4}, x)[0]['side'], '賣'); w = b.prepare('2026-01-02', '美國', {'TLT': .03}, x); s.assertEqual((b.x['level'], w[0]['side'], w[0]['qty']), (.5, '賣', 7.))   # 這筆不到 2 萬元，平常不會動，減半時一定要減
            b.execute('2026-01-02', x); x = f(0.); x['00631L.TW']['px'] = 15.; s.assertEqual(b.prepare('2026-01-05', '美國', {'TLT': .03}, x), [])   # 只強制一次
    def test_連續五天沒開盤會發警報_只發一次(s):
        with tempfile.TemporaryDirectory() as t:
            w = []; b = s.one(t, log=lambda m, l='', **k: w.append(m) if l == '警報' else None); b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); b.execute('2026-01-01', s.F(1000.)); q = {'TLT': dict(px=50., r=0., op=True, lim=False, roll=0.)}
            for i in range(2, 10): b.execute(f'2026-01-0{i}', q); s.assertEqual(len(w), int(i >= 6)); s.assertAlmostEqual(b.x['nav'], 1e6 - 210000 * costs.US)
    def test_沒有清單就不下單(s):
        with tempfile.TemporaryDirectory() as t: b = s.one(t); r = b.execute('2026-01-01', s.F(1000.)); s.assertEqual((r['委託'], r['成交'], r['淨值']), (0, 0, 1e6))
    def test_開盤漲太多或漲停就放棄_緊急開關全停_賣單不受跳空限制(s):
        for f, k in ((s.F(1051.), '擋下'), (s.F(1000., lim=True), '沒成交'), (s.F(1000., op=False), '沒成交')):
            with tempfile.TemporaryDirectory() as t: b = s.one(t); b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); r = b.execute('2026-01-01', f); s.assertEqual((r[k], r['成交'], r['淨值']), (1, 0, 1e6))
        with tempfile.TemporaryDirectory() as t:
            b = s.one(t); b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); b.execute('2026-01-01', s.F(1000.)); b.prepare('2026-01-02', '美國', {}, s.F(1000.)); p = pathlib.Path(t) / 'STOP'; p.touch(); b.log = quiet
            s.assertEqual(b.execute('2026-01-02', s.F(880., -.12))['擋下'], 1); p.unlink(); b.prepare('2026-01-05', '美國', {}, s.F(880.)); s.assertEqual(b.execute('2026-01-05', s.F(800., -.0909))['成交'], 1); s.assertEqual(b.b.positions(), {})
    def test_和券商對不上就不下單而且發警報(s):
        with tempfile.TemporaryDirectory() as t:
            w = []; b = s.one(t, log=lambda m, l='', **k: w.append((l, m))); b.prepare('2026-01-01', '美國', {'SPY': .3}, s.F(1000.)); b.b.x['hold']['QQQ'] = 5.; b.x['mark']['QQQ'] = 1.; r = b.execute('2026-01-01', s.F(1000.)); s.assertEqual((r['成交'], r['擋下'], r['對帳']), (0, 1, '對不上')); s.assertIn(('警報', '部位或現金對不上，今天全部不下單'), w)
class 下一個開盤的參考價(unittest.TestCase):
    def setUp(s):
        sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'research')); a, sys.argv = sys.argv, ['test']; import paper_auto, pandas as pd; sys.argv = a; s.g = paper_auto.guess; s.x = pd.DataFrame(dict(open=[38000., 38500.], close=[38400., 38885.]), pd.to_datetime(['2026-12-29', '2026-12-30'])); s.d = s.x.index[-1]; s.px = lambda v: dict(px=v, r=0.)
    def test_台指期用最後收盤補上(s): f = s.g({'2330': s.px(1000.), 'SPY': s.px(1.)}, {'SPY': s.px(24000.)}, s.x, s.d, {'SPY'}, {'TX', 'SPY', '2330'}); s.assertEqual((f['TX']['px'], round(f['TX']['r'], 6), f['SPY']['px']), (388850., .01, 24000.))
    def test_重要的標的沒價格就整份不出_個股停牌不擋(s):
        s.assertRaises(SystemExit, s.g, {}, {'SPY': s.px(1.)}, s.x, s.x.index[0], {'SPY'}, {'TX'}); s.assertRaises(SystemExit, s.g, {}, {}, s.x, s.d, {'SPY'}, {'SPY'}); s.assertRaises(SystemExit, s.g, {}, {}, s.x, s.d, {'SPY'}, {'00631L.TW'}); s.g({}, {}, s.x, s.d, {'SPY'}, {'2330', 'TX'})
if __name__ == '__main__': unittest.main()

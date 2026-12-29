"""修正版逐筆模擬（docs/01 第 17 條）：先用人工價格確認行為，再和舊版互相核對"""
import sys, pathlib, unittest; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parents[1] / 'research')]
import numpy as np, pandas as pd
from ddqt import bars, intraday as D
from ddqt.grid import grid
def go(rows, hold, a=0, b=None, stop=98., tgt=104.):
    o, h, l, c = np.array(rows, float).T.copy(); n = len(o); e, x, g, k, w = bars.trades(o, h, l, c, np.arange(n) == 0, np.full(n, stop), np.full(n, tgt), hold, a, b or n); return (int(x[0]), round(float(o[e[0]] * (1 + g[0])), 6), int(w[0]), round(float(k[0]), 6)) if len(e) else None
Q = (100, 100, 100, 100)
class T(unittest.TestCase):
    def test_抱滿就在那根收盤出場_下一根怎麼走都沒關係(s):
        s.assertEqual(go([Q, Q, (100, 101, 97, 101), Q], 1), (1, 100., 2, .02)); s.assertEqual(go([Q, Q, (100, 101, 97, 101), Q], 2)[:3], (2, 98., 0))
        s.assertEqual(go([Q] * 97 + [(100, 101, 97, 101), Q], 96)[:3], (96, 100., 2)); s.assertEqual(go([Q, Q, (96, 101, 95, 100), Q], 2)[:3], (2, 96., 0)); s.assertEqual(go([Q, (100, 105, 97, 100), Q], 1)[:3], (1, 98., 0))
    def test_段末一定平掉_看不到後面(s):
        s.assertEqual(go([Q, Q, (100, 101, 99, 101), (90, 90, 80, 80), Q], 96, 0, 3)[:3], (2, 101., 3)); s.assertIsNone(go([Q, Q, Q], 96, 0, 1))
    def test_原價出場也算得出風險(s): s.assertEqual(go([Q, Q, Q], 1)[3], .02)
    def test_沒有抱到期的_和舊版一模一樣(s):
        rng = np.random.default_rng(5); n = 4000; c = 100 * np.exp(np.cumsum(rng.normal(0, .003, n))); o = np.r_[100., c[:-1]]; h, l = np.maximum(o, c) * 1.001, np.minimum(o, c) * .999; sg = rng.random(n) < .05
        a, b = D.trades(o, h, l, c, sg, c * .99, c * 1.01, 4000), bars.trades(o, h, l, c, sg, c * .99, c * 1.01, 4000, 0, n); s.assertGreater(len(a[0]), 60)
        for i, j in ((0, 0), (1, 1), (2, 2)): np.testing.assert_allclose(a[i], b[j])
        np.testing.assert_allclose(a[3], b[2] / b[3])
    def test_網格重寫的權益和舊版一樣_配對淨利加浮動損益等於總損益(s):
        rng = np.random.default_rng(8); k = 0
        for mode in (1, 0, -1):
            for stop in (1, 0):
                for L in (1., 3., 10.):
                    p = 100 * np.exp(np.cumsum(np.r_[0, rng.normal(0, .012, 500)])); o, c = p[:-1], p[1:]; a = (o, np.maximum(o, c), np.minimum(o, c), c, np.full(500, 1e-5)); e, dead, won, f, _ = grid(*a, np.arange(500), .2, .01, L, mode, stop, .0002, .0008, 0., 0.); E, d, net, n, old = bars.pairs(*a, .2, .01, L, mode, stop, .0002, .0008)
                    s.assertEqual(dead, d); np.testing.assert_allclose([e[-1], won], [E, old], atol=1e-9); k += n
        s.assertGreater(k, 100)
    def test_中性網格第一次上漲只是開空_還沒有賺(s):
        f = lambda p: bars.pairs(*(lambda o, c: (o, np.maximum(o, c), np.minimum(o, c), c, np.zeros(len(c))))(np.r_[100., p[:-1]], np.array(p)), .2, .01, 3., 0, 0, .0002, .0008); a, b = f([100.574]), f([100.574, 99.57]); s.assertEqual((a[3], b[3]), (0, 1)); s.assertGreater(a[4], 0); s.assertLess(a[0], 1); s.assertEqual(a[2], 0); np.testing.assert_allclose(b[0] - 1, b[2])
if __name__ == '__main__': unittest.main()

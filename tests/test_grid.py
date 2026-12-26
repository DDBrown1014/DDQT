"""網格核心：用一張一張掛單的慢速寫法核對，再測爆倉和停損"""
import sys, pathlib, unittest; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from ddqt.grid import grid, martin
def bars(p): p = np.asarray(p, float); o, c = p[:-1], p[1:]; return o, np.maximum(o, c), np.minimum(o, c), c, np.zeros(len(o)), np.arange(len(o))
def slow(p, R, g, L, mode, mk, tk):
    """真的維護一疊買單和賣單。每條線最多一張單，成交後在相鄰的線掛反向單"""
    N = max(2, round(np.log((1 + R) / (1 - R)) / np.log(1 + g))); ln = p[0] * (1 - R) * (1 + g) ** np.arange(N + 1); s = round(np.log(1 / (1 - R)) / np.log(1 + g)); q = L / (N * p[0]); buy, sell = set(range(s)), set(range(s + 1, N + 1))
    pos = q * (N - s) if mode == 1 else -q * s if mode == -1 else 0.; cash = 1 - pos * p[0] - abs(pos) * p[0] * tk; out = []
    for a, b in zip(p[:-1], p[1:]):
        if b >= a:
            for j in range(N + 1):
                if j in sell and a <= ln[j] <= b: sell.remove(j); buy.add(j - 1); pos -= q; cash += q * ln[j] * (1 - mk)
        else:
            for j in range(N, -1, -1):
                if j in buy and b <= ln[j] <= a: buy.remove(j); sell.add(j + 1); pos += q; cash -= q * ln[j] * (1 + mk)
        out.append(cash + pos * b)
    return np.array(out)
class T(unittest.TestCase):
    def test_和慢速寫法一樣(self):
        rng = np.random.default_rng(3); n = 0
        for mode in (1, 0, -1):
            for _ in range(12):
                p = 100 * np.exp(np.cumsum(np.r_[0, rng.normal(0, .006, 300)])); 
                if (mode == 1 and p.max() > 125) or (mode == -1 and p.min() < 75): continue   # 全部賣光後會重開，慢速寫法沒做這段
                e, dead, *_ = grid(*bars(p), .3, .01, 1., mode, 0, .0002, .0008, 0., 0.); np.testing.assert_allclose(e, slow(p, .3, .01, 1., mode, .0002, .0008), rtol=1e-9); n += 1
        self.assertGreater(n, 20)
    def test_來回震盪賺的等於格數乘間距(self):
        p = np.r_[100., np.tile([102.02, 99.98], 50)]; e, d, won, f, _ = grid(*bars(p), .1, .01, 1., 0, 0, 0., 0., 0., 0.); ln = 90 * 1.01 ** np.arange(21); self.assertAlmostEqual(e[-1], 1 + 50 * (ln[12] - ln[11]) / (20 * 100), 9); self.assertEqual((d, f), (-1, 100))
    def test_一路跌_十倍做多會爆倉_停損的會少賠(self):
        p = np.linspace(100, 60, 400); self.assertGreater(grid(*bars(p), .3, .01, 10., 1, 0, 0., 0., 0., 0.)[1], 0); e, d, *_ = grid(*bars(p), .1, .01, 1., 1, 1, 0., 0., 0., 0.); self.assertTrue(d == -1 and .5 < e[-1] < 1)
    def test_一倍做多不會爆倉_最多賠到跌幅(self):
        p = np.linspace(100, 40, 400); e, d, *_ = grid(*bars(p), .3, .01, 1., 1, 0, 0., 0., 0., 0.); self.assertEqual(d, -1); self.assertGreater(e[-1], .4)
    def test_資金費有扣(self):
        o, h, l, c, f, y = bars(np.full(101, 100.)); e, *_ = grid(o, h, l, c, f + .0001, y, .1, .01, 1., 1, 0, 0., 0., 0., 0.); self.assertLess(e[-1], 1 - .004)
    def test_馬丁(self):
        e, d, w = martin(*bars(np.r_[100., np.tile([97.9, 102.], 30)]), .01, 2., 1., 0., 0., 0.); self.assertGreater(e[-1], 1); self.assertGreater(w, 20)
        self.assertGreater(martin(*bars(np.linspace(100, 70, 200)), .01, 2., 10., 0., 0., 0.)[1], 0); e, d, w = martin(*bars(np.linspace(100, 50, 200)), .01, 2., 1., 0., 0., 0.); self.assertEqual((d, w), (-1, 0)); self.assertAlmostEqual(e[-1], sum(2 ** k * .5 / .99 ** k for k in range(7)) / 127, 6)
if __name__ == '__main__': unittest.main()

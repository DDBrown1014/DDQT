"""多週期事件（docs/01 第 18 條）：切掉後面的資料，前面的事件不能變；大週期沒收完的 K 棒不能用"""
import sys, pathlib, unittest; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parents[1] / 'research')]
import numpy as np, pandas as pd
from ddqt import multi
rng = np.random.default_rng(4); n = 40000; c = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * .001)); o = np.r_[100., c[:-1]]; d = pd.DataFrame(dict(o=o, h=np.maximum(o, c) * (1 + abs(rng.normal(0, 4e-4, n))), l=np.minimum(o, c) * (1 - abs(rng.normal(0, 4e-4, n))), c=c), pd.date_range('2021-01-01', periods=n, freq='15min'))
class T(unittest.TestCase):
    def test_大週期收完才看得到(s):
        b = multi.up(d, '4h'); j = multi.asof(d, b, '4h'); t = lambda x: j[d.index.get_loc(pd.Timestamp(x))]; s.assertEqual([t('2021-01-01 03:30'), t('2021-01-01 03:45'), t('2021-01-01 07:30'), t('2021-01-01 07:45')], [-1, 0, 0, 1])
        x = d.copy(); x.iloc[d.index.get_loc(pd.Timestamp('2021-01-03 11:45')), 3] *= 1.5; q = multi.up(x, '4h'); s.assertTrue((b.c.iloc[:14] == q.c.iloc[:14]).all()); s.assertEqual(multi.asof(d, b, '4h')[d.index.get_loc(pd.Timestamp('2021-01-03 11:30'))], 13)
    def test_沒有偷看未來(s):
        for tf in ('1h', '4h'):
            for sg in (1, -1):
                f, _ = multi.events(d, tf, sg)
                for cut in (17003, 31111):
                    p, _ = multi.events(d.iloc[:cut], tf, sg); w = 20 * {'1h': 4, '4h': 16}[tf] + 40; a, b = (x[(x.i > 2000) & (x.i < cut - w)].reset_index(drop=True) for x in (f, p)); s.assertGreater(len(a), 5); pd.testing.assert_frame_equal(a, b)
    def test_事件自己說得通(s):
        e, (o, h, l, c) = multi.events(d, '1h', 1); s.assertTrue((c[e.i] > e.U).all() and (e.U > e.D).all()); q = e[e.res == 1]; s.assertGreater(len(q), 5); s.assertTrue(all(l[a + 1:b + 1].min() > u for a, b, u in zip(q.i, q.k, q.U))); q = e[e.res == 0]; s.assertTrue((l[q.k] <= q.U).all())
    def test_人工例子_103到110的區間(s):
        x = np.interp(np.arange(29), np.arange(8) * 4, [100, 115, 103, 110, 100, 120, 112, 118]); u, w = multi.center(x, x); s.assertEqual((u[18], w[18]), (110, 103)); u, w = multi.center(x[4:], x[4:]); s.assertTrue(np.isnan(u[:13]).all())
class 進出場(unittest.TestCase):
    def test_和修正版逐筆模擬一樣(s):
        from t26_third import play; from ddqt import bars
        o, h, l, c = (d[k].to_numpy() for k in 'ohlc'); e = np.arange(50, 39000, 700); st, tg = c[e - 1] * .985, c[e - 1] * 1.02; b = np.full(len(e), 30000); g, x, w = play(o, h, l, c, e, st, tg, 480, b)
        for i, k in enumerate(e):
            sg = np.zeros(n, bool); sg[k - 1] = True; S, T_ = np.full(n, st[i]), np.full(n, tg[i]); r = bars.trades(o, h, l, c, sg, S, T_, 480, 0, 30000)
            if not len(r[0]): s.assertEqual(w[i], 0); continue
            s.assertEqual((x[i], w[i]), (r[1][0], [1, 2, 3, 3][r[4][0]])); s.assertAlmostEqual(g[i], r[2][0])
        s.assertEqual(set(w), {0, 1, 2, 3})
if __name__ == '__main__': unittest.main()

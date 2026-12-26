"""15 分鐘訊號：把後面的資料切掉，前面的訊號不能改變；改變就代表偷看了未來"""
import sys, pathlib, unittest; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import intraday as D
rng = np.random.default_rng(3); n = 6000; c = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * .0008)); o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 1e-4, n)); h = np.maximum(o, c) * (1 + abs(rng.normal(0, 6e-4, n))); l = np.minimum(o, c) * (1 - abs(rng.normal(0, 6e-4, n))); tm = pd.date_range('2024-01-01', periods=n, freq='15min')
class T(unittest.TestCase):
    def test_no_lookahead(s):
        full = D.signals(o, h, l, c, tm)
        for cut in (3000, 4321, 5555):
            part = D.signals(o[:cut], h[:cut], l[:cut], c[:cut], tm[:cut])
            for k in full:
                a, b = full[k][0][:cut], part[k][0]; s.assertTrue((a == b).all(), f'{k} 切在 {cut} 之後訊號變了：{np.flatnonzero(a != b)[-5:]}'); on = b.astype(bool); np.testing.assert_allclose(np.asarray(full[k][1])[:cut][on], np.asarray(part[k][1])[on], err_msg=k)
        s.assertGreater(min(int(v[0].sum()) for k, v in full.items() if '和諧' not in k and '頭肩' not in k), 3)   # 每一種都真的有訊號
    def test_trade(s):   # 同一根同時碰到停損停利，算停損；跳空用開盤價
        o_, h_, l_, c_ = (np.array(x, float) for x in ([100, 100, 100, 100, 100], [100, 103, 100, 100, 100], [100, 98, 100, 100, 100], [100, 100, 100, 100, 100])); sg = np.array([True, False, False, False, False])
        s.assertAlmostEqual(D.trades(o_, h_, l_, c_, sg, np.full(5, 99.), np.full(5, 102.), 96)[3][0], -1.); l_[1] = 99.5; s.assertAlmostEqual(D.trades(o_, h_, l_, c_, sg, np.full(5, 99.), np.full(5, 102.), 96)[3][0], 2.)
        o2, l2, h2 = o_.copy(), np.array([100, 99.5, 90, 90, 90.]), np.array([100, 100, 91, 91, 91.]); o2[2] = 90; s.assertAlmostEqual(D.trades(o2, h2, l2, c_, sg, np.full(5, 99.), np.full(5, 102.), 96)[3][0], -10.)
if __name__ == '__main__': unittest.main()

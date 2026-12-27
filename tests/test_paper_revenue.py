"""月營收的紙上交易：什麼時候換股、臨時休市、下市、停損"""
import sys, pathlib, unittest; R = pathlib.Path(__file__).parents[1]; sys.path[:0] = [str(R), str(R / 'research')]; sys.argv = ['test']
import numpy as np, pandas as pd
import paper_revenue as pr
from ddqt import paper
T = pd.Timestamp; CH = {T('2027-02-08'), T('2027-02-09'), T('2027-02-10'), T('2027-02-11'), T('2027-02-12')}
def day(r, px): n = len(px); z = np.zeros(n); f = np.zeros(n, bool); return dict(r=np.array(r, float), px=np.array(px, float), op=~f, lim=f, roll=z, tx=f, us=f, buy=z, sell=z)
class 換股日(unittest.TestCase):
    def test_11日以後第一個交易日才決定(self):
        self.assertFalse(pr.due(T('2027-01-08'), set(), {})); self.assertTrue(pr.due(T('2027-01-11'), set(), {})); self.assertTrue(pr.due(T('2027-01-20'), set(), {})); self.assertFalse(pr.due(T('2027-01-21'), set(), {}))
    def test_遇到連假往後延(self): self.assertEqual(pr.window(T('2027-02-05'), CH)[0], T('2027-02-15')); self.assertFalse(pr.due(T('2027-02-05'), CH, {}))
    def test_一個月只決定一次(self): self.assertFalse(pr.due(T('2027-01-12'), set(), {T('2027-01-12'): 0})); self.assertTrue(pr.due(T('2027-02-15'), CH, {T('2027-01-12'): 0}))
    def test_臨時休市就留到下一個開盤日(self):
        d = pd.date_range('2027-01-11', '2027-01-15'); self.assertEqual(pr.carry({d[1]: 0}, d, [1, 0, 0, 1, 1]), {d[3]: d[1]}); self.assertEqual(pr.carry({d[1]: 0}, d, [1, 1, 1, 1, 1]), {d[1]: d[1]}); self.assertEqual(pr.carry({d[1]: 0}, d, [1, 0, 0, 0, 0]), {})
    def test_沒換股的月份要註明(self):
        k = {T('2027-01-12'): 0}; self.assertEqual(pr.note(T('2027-01-25'), set(), k), ''); self.assertIn('沒有換股', pr.note(T('2027-02-22'), set(), k)); self.assertEqual(pr.note(T('2027-02-16'), set(), k), ''); self.assertEqual(pr.note(T('2027-02-22'), set(), k | {T('2027-02-12'): 0}), '')
class 記帳(unittest.TestCase):
    def test_沒決定的日子不換股_跌破兩成當天就減半(self):
        b, _ = pr.book(paper.opened(1e6)(1), day([0], [100]), np.array([1.])); self.assertGreater(b['val'][0], 9e5)
        c, x = pr.book(b, day([-.1], [90]), None); self.assertEqual((x['下單筆數'], x['風控']), (0, 1.)); c, x = pr.book(c, day([-.15], [76.5]), None); self.assertEqual(x['風控'], .5); self.assertAlmostEqual(x['投入'], .5, 1)
        e, x = pr.book(c, day([0], [76.5]), None); self.assertEqual(x['下單筆數'], 0); e, x = pr.book(e, day([-.3], [53.5]), None); self.assertEqual((x['風控'], x['投入']), (0., 0.))
    def test_下市和長期停牌(self):
        i = pd.bdate_range('2027-01-01', periods=40); O = pd.DataFrame({'甲': 1., '乙': [1.] * 15 + [np.nan] * 25, '丙': [1.] * 30 + [np.nan] * 10}, i); self.assertEqual(pr.gone(O, ['甲', '乙', '丙', '丁'], i[-1]), {'乙', '丁'}); self.assertEqual(pr.gone(O, ['甲', '乙'], i[20]), set())
class 比較(unittest.TestCase):
    def test_第一天開盤才買_不會算到買之前的漲跌(self):
        i = pd.bdate_range('2027-01-04', periods=10); O = pd.DataFrame({'甲': np.r_[np.full(3, 100.), 105., 107.1, np.full(5, 107.1)]}, i); d = pd.DataFrame({'目標比重': [1.], '平均買比重': [1.]}, ['甲']); us = pd.DataFrame(dict(sym='0050.TW', date=i, open=np.arange(100., 110.), close=1., adj=1.))
        g = pr.compare({i[3]: d}, O, O, us); self.assertEqual(g.index[0], i[4]); self.assertAlmostEqual((1 + g.回測).prod(), 1.02 - .00186, 3); self.assertAlmostEqual((1 + g['0050']).prod(), 109 / 103, 6)
if __name__ == '__main__': unittest.main()

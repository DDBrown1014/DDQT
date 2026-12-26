"""最重要的測試：回測有沒有偷看未來。做法是給它「已經知道明天」的訊號，看它是不是真的只吃得到規則允許的那一段。執行：python -m unittest discover tests"""
import sys, pathlib, unittest; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats, stocks
D = pd.date_range('2020-01-01', periods=300); rng = np.random.default_rng(1)
class T(unittest.TestCase):
    def test_timing(s):   # 第 t 天的訊號，只能吃到 t+1 開盤以後
        r = pd.Series(0., D); r.iloc[10] = .1   # 只有第 10 天開盤到第 11 天開盤漲 10%
        for sig, want in ((8, 0), (9, .1), (10, 0)):
            p = pd.Series(0., D); p.iloc[sig] = 1; s.assertAlmostEqual(engine.run(p, r, 0).sum(), want)
    def test_cost(s):   # 買進再賣出，付兩次
        p = pd.Series(0., D); p.iloc[5:20] = 1; s.assertAlmostEqual(engine.run(p, pd.Series(0., D), .001).sum(), -.002)
        p = pd.Series(1., D); p.iloc[100:] = -1; s.assertAlmostEqual(engine.run(p, pd.Series(0., D), .001).sum(), -.003)   # 多翻空付兩倍
    def test_random_signal_loses_cost(s):   # 亂猜的訊號，平均應該賠掉成本，不會賺
        x = []
        for i in range(200): r = pd.Series(rng.normal(0, .01, 300), D); p = pd.Series(rng.choice([-1., 1.], 300), D); x.append(engine.run(p, r, .001).mean())
        s.assertAlmostEqual(np.mean(x), -.001, delta=.0002)
    def test_same_day_signal_is_not_profitable(s):   # 用當天漲跌當訊號，在隨機資料上不能賺
        r = pd.Series(rng.normal(0, .01, 3000), pd.date_range('2010', periods=3000)); s.assertLess(abs(stats.sharpe(engine.run(np.sign(r), r, 0))), 1.)
    def test_hold(s):   # 股票版：t 收盤選股、t+1 開盤買
        O = pd.DataFrame(100., D, ['a', 'b']); O.iloc[51:, 0] = 110.; C = O.copy(); W = pd.DataFrame({'a': [1.], 'b': [0.]}, [D[49]]); r, _ = stocks.hold(W, O, C, 0, 0); s.assertAlmostEqual((1 + r).prod(), 1.1)
        W.index = [D[50]]; r, _ = stocks.hold(W, O, C, 0, 0); s.assertAlmostEqual((1 + r).prod(), 1.0)
    def test_stats(s):
        r = pd.Series([.1, -.5, .2], pd.date_range('2020', periods=3)); s.assertAlmostEqual(stats.maxdd(r), -.5); s.assertAlmostEqual(stats.ppf(.975), 1.96, places=2)
        g = pd.Series(rng.normal(.0008, .01, 2000), pd.date_range('2010', periods=2000)); s.assertGreater(stats.dsr(g, [0.1, .2]), stats.dsr(g, list(rng.normal(0, 1, 500))))   # 試越多次，扣越多
if __name__ == '__main__': unittest.main()

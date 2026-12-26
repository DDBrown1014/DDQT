"""美股選股記帳：和一股一股買賣的寫法核對"""
import sys, pathlib, unittest; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt.us import hold, top
def slow(W, O, cost):
    """真的拿著現金和股數。沒價格的股票，在消失那天用最後一個價格換成現金（不收手續費）"""
    idx = O.index; cash, q, last, out = 1., {}, {}, []; due = {idx[idx.get_loc(t) + 1]: t for t in W.index if idx.get_loc(t) + 1 < len(idx)}; prev = None
    for d in idx:
        p = O.loc[d]
        for s in list(q):
            if np.isnan(p[s]): cash += q.pop(s) * last[s]
            else: last[s] = p[s]
        v = cash + sum(n * p[s] for s, n in q.items())
        if prev is not None: out.append(v / prev - 1)
        prev = v
        if d in due:
            w = W.loc[due[d]]; w = w[(w > 0) & p.notna()]; old = {s: n * p[s] / v for s, n in q.items()}; fee = sum(abs(w.get(s, 0) - old.get(s, 0)) for s in set(old) | set(w.index)) * cost; q = {s: x * v * (1 - fee) / p[s] for s, x in w.items()}; last |= {s: p[s] for s in w.index}; cash = v * (1 - fee) * (1 - w.sum())
    return pd.Series(out, idx[:-1])
class T(unittest.TestCase):
    def test_和慢速寫法一樣_含下市(self):
        g = np.random.default_rng(5); idx = pd.bdate_range('2020-01-01', periods=260); O = pd.DataFrame(100 * np.exp(np.cumsum(g.normal(0, .02, (260, 30)), 0)), idx, [f's{i}' for i in range(30)])
        O.iloc[70:, 3] = np.nan; O.iloc[131:, 9] = np.nan; O.iloc[:50, 20] = np.nan
        d = idx.to_series().groupby(idx.to_period('M')).last().iloc[1:-1]; W = top(pd.DataFrame(g.normal(size=(len(d), 30)), pd.DatetimeIndex(d), O.columns).where(O.loc[d].notna()), 8); r, tn = hold(W, O, .0012); s = slow(W, O, .0012).reindex(r.index); np.testing.assert_allclose(r, s, atol=1e-12); self.assertTrue(.5 < tn < 1)
    def test_知道答案的訊號只賺得到隔天開盤以後(self):
        idx = pd.bdate_range('2020-01-01', periods=60); O = pd.DataFrame(100., idx, ['a', 'b']); O.loc[idx[30]:, 'a'] = 200.   # a 在第 30 天開盤跳一倍
        for k, want in ((29, 0.), (28, 1.)): W = pd.DataFrame([[1., 0.]], [idx[k]], ['a', 'b']); self.assertAlmostEqual((1 + hold(W, O, 0.)[0]).prod() - 1, want, 9)
if __name__ == '__main__': unittest.main()

"""紙上交易：記帳、日曆、偷看未來、重複執行"""
import sys, pathlib, unittest, datetime as dt; R = pathlib.Path(__file__).parents[1]; sys.path[:0] = [str(R), str(R / 'research')]; sys.argv = ['test']
import numpy as np, pandas as pd
from ddqt import paper
import paper_daily as pdl
def day(r, px, tg, **k):
    n = len(px); z = np.zeros(n); d = dict(r=np.array(r, float), px=np.array(px, float), tg=np.array(tg, float), op=np.ones(n, bool), lim=np.zeros(n, bool), roll=z, tx=np.zeros(n, bool), us=np.zeros(n, bool), buy=z, sell=z)
    return d | {a: np.array(b) for a, b in k.items()}
FREE = paper.SET | dict(台股最低手續費=0, 台股最小下單=0, 不調整的範圍=0)
class 記帳(unittest.TestCase):
    def test_理想帳戶等於比重乘漲跌(self):
        rng = np.random.default_rng(1); b = paper.opened(1e12)(3); w = rng.dirichlet(np.ones(4), 60)[:, :3]; r = rng.normal(0, .01, (60, 3)); g = 1.
        for i in range(60): b, x = paper.step(b, day(r[i], [100, 50, 20], w[i]), FREE); g *= 1 + (w[i - 1] @ r[i] if i else 0); self.assertAlmostEqual(x['淨值'] / 1e12, g, 6)
    def test_只買整股而且不會超過現金(self):
        b, x = paper.step(paper.opened(1e6)(2), day([0, 0], [333, 1700], [.5, .5])); n = b['val'] / [333, 1700]; self.assertTrue(np.allclose(n, np.round(n)) and b['cash'] >= -100 and (n > 0).all())
    def test_漲停買不到_但可以賣(self):
        b, _ = paper.step(paper.opened(1e6)(1), day([0], [100], [.5], lim=[True])); self.assertEqual(b['val'][0], 0)
        b, _ = paper.step(paper.opened(1e6)(1), day([0], [100], [.5])); b, _ = paper.step(b, day([0], [100], [0.], lim=[True])); self.assertEqual(b['val'][0], 0)
    def test_沒有決定或沒開盤就不換股(self):
        b, _ = paper.step(paper.opened(1e6)(1), day([0], [100], [.5])); v = b['val'][0]
        for k in (dict(go=[False]), dict(op=[False])): self.assertEqual(paper.step(b, day([0], [100], [0.], **k))[0]['val'][0], v)
    def test_跌兩成減半_跌三成全停_不會自己恢復(self):
        b, _ = paper.step(paper.opened(1e6)(1), day([0], [100], [1.])); b, x = paper.step(b, day([-.21], [79], [1.])); self.assertEqual(x['風控'], .5); self.assertAlmostEqual(x['投入'], .5, 1)
        b, x = paper.step(b, day([.6], [126], [1.])); self.assertEqual(x['風控'], .5); b, x = paper.step(b, day([-.7], [38], [1.])); self.assertEqual((x['風控'], x['投入']), (0., 0.))
    def test_部位只看得到前一天以前的決定(self):
        p = pd.Series([1., 2., 3.], pd.to_datetime(['2026-01-05', '2026-01-06', '2026-01-08'])); self.assertEqual(paper.asof(p, pd.to_datetime(['2026-01-05', '2026-01-06', '2026-01-08', '2026-01-09'])).iloc[:, 0].tolist(), [0, 1, 2, 3])
class 日曆(unittest.TestCase):
    closed = {pd.Timestamp('2026-12-25'), pd.Timestamp('2027-01-01')}
    def at(self, s, tz='Asia/Taipei', h=14, m=30): a, b, c, busy = pdl.clock(dt.datetime.fromisoformat(s), self.closed, tz, h, m); return str(a.date()), str(b.date()), busy
    def test_台灣(self):
        self.assertEqual(self.at('2026-12-27T03:40+08:00'), ('2026-12-24', '2026-12-28', False)); self.assertEqual(self.at('2026-12-29T07:00+08:00'), ('2026-12-28', '2026-12-29', False))
        self.assertEqual(self.at('2026-12-29T10:00+08:00'), ('2026-12-28', '2026-12-30', True)); self.assertEqual(self.at('2026-12-29T08:20+08:00')[1:], ('2026-12-29', False)); self.assertEqual(self.at('2026-12-31T15:00+08:00'), ('2026-12-31', '2027-01-04', False))
    def test_美國收盤後的台灣早上(self): self.assertEqual(self.at('2026-12-29T07:00+08:00', 'America/New_York', 16), ('2026-12-28', '2026-12-29', False))
    def test_美股休市日(self):
        d = {str(x.date()) for x in pdl.NYSE().holidays('2026-01-01', '2027-12-31')}
        self.assertEqual(d, {'2026-01-01', '2026-01-19', '2026-02-16', '2026-04-03', '2026-05-25', '2026-06-19', '2026-07-03', '2026-09-07', '2026-11-26', '2026-12-25', '2027-01-01', '2027-01-18', '2027-02-15', '2027-03-26', '2027-05-31', '2027-06-18', '2027-07-05', '2027-09-06', '2027-11-25', '2027-12-24'})
    def test_台股休市日_不把開始交易日當休市(self): self.assertEqual({str(x.date()) for x in pdl.tw_closed([dict(Date='1160101', Name='開國紀念日'), dict(Date='1160104', Name='國曆新年開始交易日'), dict(Date='1160202', Name='市場無交易，僅辦理結算交割作業。')])}, {'2027-01-01', '2027-02-02'})
class 時間和缺資料(unittest.TestCase):
    def go(self, s):
        n = dt.datetime.fromisoformat(s); u = set(pdl.NYSE().holidays('2026-01-01', '2027-12-31')); return pdl.ready(pdl.clock(n, 日曆.closed, 'Asia/Taipei', 14, 30), pdl.clock(n, u, 'America/New_York', 16, 30), u)
    def test_美股收盤後才能決定台股(self):
        self.assertEqual(self.go('2026-12-29T01:11+08:00'), (False, False)); self.assertEqual(self.go('2026-12-29T05:41+08:00'), (True, True)); self.assertEqual(self.go('2026-12-29T08:20+08:00'), (True, True))
        self.assertEqual(self.go('2026-12-29T09:42+08:00'), (False, True)); self.assertEqual(self.go('2026-12-29T15:00+08:00'), (False, True)); self.assertEqual(self.go('2026-12-26T06:00+08:00'), (True, True)); self.assertEqual(self.go('2027-07-06T04:45+08:00')[0], True)
    def test_加權指數用官方資料補_接不起來就不補(self):
        d = pd.DataFrame(dict(date=pd.to_datetime(['2026-12-24', '2026-12-28']), sym=['^TWII', 'SPY'], close=[38040.02, 700.])); r = [dict(Date='1151228', TAIEX='37870.34', Change='-169.68'), dict(Date='1151224', TAIEX='38040.02', Change='768.89'), dict(Date='1151229', TAIEX='37900', Change='29.66')]
        x = pdl.fill_index(d, r, pd.Timestamp('2026-12-28')); x = x[x.sym == '^TWII']; self.assertEqual((len(x), x.close.iloc[-1]), (2, 37870.34)); self.assertEqual(len(pdl.fill_index(d, r[1:], pd.Timestamp('2026-12-29'))), 2)
class 補ETF(unittest.TestCase):
    def test_日期和前一天都對得上才補(self):
        d = pd.DataFrame(dict(date=pd.to_datetime(['2026-12-28'] * 2), sym=['00631L.TW', '0050.TW'], close=[23.16, 88.85])); t = pd.Timestamp('2026-12-29'); r = lambda c, x, g, day='1151229': dict(Date=day, Code=c, OpeningPrice='23.72', HighestPrice='24.55', LowestPrice='23.55', ClosingPrice=x, Change=g, TradeVolume='100')
        x = pdl.fill_etf(d, [r('00631L', '24.34', '1.1800'), r('0050', '90.80', '1.9500')], t); self.assertEqual(len(x), 4); self.assertEqual(x[(x.sym == '00631L.TW')].close.iloc[-1], 24.34)
        for bad in (r('00631L', '24.34', '0.50'), r('00631L', '24.34', '1.1800', '1151228'), r('00631L', '--', '1.1800'), r('2330', '24.34', '1.1800')): self.assertEqual(len(pdl.fill_etf(d, [bad], t)), 2)
        self.assertEqual(len(pdl.fill_etf(x, [r('00631L', '24.34', '1.1800')], t)), 4)
class 重複執行(unittest.TestCase):
    def test_做過就跳過_有新的一天就要跑(self):
        import json, tempfile, unittest.mock as um
        with tempfile.TemporaryDirectory() as t, um.patch.object(pdl, 'OUT', pathlib.Path(t)):
            o = pathlib.Path(t); go = lambda s: pdl.done(dt.datetime.fromisoformat(s)); (o / '決定').mkdir(); self.assertFalse(go('2026-12-28T05:41+08:00'))
            (o / '休市日.json').write_text('["2026-12-25"]'); (o / '帳戶.json').write_text(json.dumps({'甲': {'日期': '2026-12-27'}})); self.assertFalse(go('2026-12-28T05:41+08:00'))
            for m in ('台灣', '美國'): (o / '決定' / f'{m}-2026-12-28.csv').write_text('')
            self.assertTrue(go('2026-12-28T05:41+08:00')); self.assertFalse(go('2026-12-29T05:41+08:00'))
            for m in ('台灣', '美國'): (o / '決定' / f'{m}-2026-12-29.csv').write_text('')
            self.assertFalse(go('2026-12-29T06:27+08:00')); (o / '帳戶.json').write_text(json.dumps({'甲': {'日期': '2026-12-28'}})); self.assertTrue(go('2026-12-29T06:27+08:00'))
class 換股日(unittest.TestCase):
    def test_最後一次每週換股不能被丟掉(self):
        s = pd.Series(pd.to_datetime(['2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15'])); s.index = s; k = s[(s.dt.to_period('W') != s.shift(-1).dt.to_period('W')).values][:-1].index
        self.assertEqual([str(x.date()) for x in k], ['2026-12-11']); self.assertIn("s.dt.to_period('W') != s.shift(-1).dt.to_period('W')", (R / 'research' / 't3_tw.py').read_text())
if __name__ == '__main__': unittest.main()

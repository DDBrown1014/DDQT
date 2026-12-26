"""標普 500 歷年成分股：維基百科 2026/8/10 那一版的名單和異動表，往回推到每個月底。
用法：python dl_sp500.py <資料夾>。只需要兩頁：old.html（oldid=1368675864，最後一個還有異動表的版本）、wiki.html（現在的版本）。
維基百科會限制請求次數，被拒絕（429）就等一分鐘以上再試，不要改快。輸出 members.pkl（列＝月底，欄＝Yahoo 代號，值＝在不在名單）和 tickers.txt"""
import sys, io, time, pathlib, urllib.request, urllib.error
import pandas as pd
D = pathlib.Path(sys.argv[1]); D.mkdir(parents=True, exist_ok=True); W = 'https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies'
# 改名或換代號，公司是同一家（舊代號 → 現在 Yahoo 用的代號）。只列查得到異動表對不起來的
NAME = dict(FB='META', KORS='CPRI', DLPH='APTV', JOYG='JOY', PCLN='BKNG', HRS='LHX', COG='CTRA', JEC='J', TSO='ANDV', LUK='JEF', SATS='ECHO')
# 同一個代號前後是不同公司，要看日期
DATED = {('2014-05-01', 'UA'): 'UAA', ('2010-11-17', 'IR'): 'TT', ('2015-03-23', 'AGN'): 'AGN.old', ('2005-11-18', 'T'): 'T.old'}
def page(f, u):
    for i in range(12):
        if (D / f).exists(): return pd.read_html(io.StringIO((D / f).read_text()))
        try: (D / f).write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'research-script/1.0'}), timeout=60).read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503): raise
            time.sleep(75)
    raise SystemExit('一直被要求慢一點，先停')
y = lambda s: str(s).strip().replace('.', '-')
fix = lambda d, s: DATED.get((str(d.date()), y(s)), NAME.get(y(s), y(s)))
def build(verbose=True):
    t = page('old.html', W + '&oldid=1368675864'); now = page('wiki.html', W)[0]; c = t[1].copy(); c.columns = ['date', 'add', 'addn', 'rem', 'remn', 'why'][:c.shape[1]]; c['date'] = pd.to_datetime(c.date, errors='coerce'); c = c.dropna(subset=['date']).sort_values('date', ascending=False, kind='stable')
    S = {y(s) for s in t[0].iloc[:, 0]}; bad = []; out = {}; ch = [(d, g) for d, g in c.groupby('date', sort=False)]; i = 0
    for m in pd.date_range('2004-12-31', '2026-07-31', freq='ME')[::-1]:   # 往回推：把那天之後加入的拿掉、之後剔除的放回來
        while i < len(ch) and ch[i][0] > m:
            d, g = ch[i]; i += 1
            for a, n in g.loc[g['add'].notna(), ['add', 'addn']].itertuples(index=False):
                a = fix(d, a)
                if a in S: S.remove(a)
                else: bad.append((str(d.date()), '加入，但往回推時不在名單', a, n))
            for r, n in g.loc[g.rem.notna(), ['rem', 'remn']].itertuples(index=False):
                r = fix(d, r)
                if r in S: bad.append((str(d.date()), '剔除，但往回推時還在名單', r, n))
                S.add(r)
        out[m] = dict.fromkeys(S, True)
    out[pd.Timestamp('2026-12-26')] = dict.fromkeys((y(s) for s in now.iloc[:, 0]), True); M = pd.DataFrame(out).T.sort_index().notna(); return M, bad, c
if __name__ == '__main__':
    M, bad, c = build(); M.to_pickle(D / 'members.pkl'); (D / 'tickers.txt').write_text('\n'.join(sorted(M.columns) + ['SPY'])); print('異動', len(c), '到', c.date.min().date(), '每年檔數', M.sum(axis=1).groupby(M.index.year).mean().round(0).astype(int).to_dict()); print('共', M.shape[1], '檔，對不起來', len(bad))
    for b in bad: print(' ', *b)

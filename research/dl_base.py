"""基本資料：台指期、小台、法人、融資、股票清單、下市清單、股數，以及要下載的代號清單。第一個跑這支。FinMind 約用 7 次。
用法：python dl_base.py <資料夾>。已經有的檔案不會重抓。"""
import sys, json, pathlib, urllib.request
D = pathlib.Path(sys.argv[1]); F, Y = D / 'finmind', D / 'yahoo'; [p.mkdir(parents=True, exist_ok=True) for p in (F, Y)]
API = 'https://api.finmindtrade.com/api/v4/data?dataset='
def save(name, url):
    f = next(F.glob(name + '*.json'), None)
    if f is None: f = F / f'{name}.json'; f.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120).read()); print('下載', name)
    return json.loads(f.read_text())
for n, q in (('TaiwanFuturesDaily_data_id_TX', 'TaiwanFuturesDaily&data_id=TX&start_date=1998-01-01'), ('TaiwanFuturesDaily_data_id_MTX', 'TaiwanFuturesDaily&data_id=MTX&start_date=2018-01-01'),
             ('TaiwanFuturesInstitutionalInvestors_data_id_MTX', 'TaiwanFuturesInstitutionalInvestors&data_id=MTX&start_date=2018-01-01'), ('TaiwanStockTotalMarginPurchaseShortSale', 'TaiwanStockTotalMarginPurchaseShortSale&start_date=2001-01-01')): save(n, API + q)
info, gone = save('TaiwanStockInfo', API + 'TaiwanStockInfo')['data'], save('TaiwanStockDelisting', API + 'TaiwanStockDelisting')['data']
save('cap_L', 'https://openapi.twse.com.tw/v1/opendata/t187ap03_L'); save('cap_O', 'https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O')
ok = lambda s: len(s) == 4 and s.isdigit() and s[0] != '0'
kind = {r['stock_id']: r['type'] for r in info if r['type'] in ('twse', 'tpex') and ok(r['stock_id'])}; dead = sorted({r['stock_id'] for r in gone if ok(r['stock_id']) and r['date'] >= '2012-01-01'})
(Y / 'tw.txt').write_text('\n'.join(s + ('.TW' if kind.get(s) == 'twse' else '.TWO') for s in sorted(set(kind) | set(dead))))
(Y / 'us.txt').write_text('\n'.join('^TWII 0050.TW 00631L.TW SPY QQQ TQQQ UPRO SOXL SQQQ TLT TMF GLD IEF SHY EFA EEM ^IRX ^GSPC ^NDX BTC-USD ETH-USD ^VIX DBC UUP TWD=X'.split()))
rev = (pathlib.Path(__file__).parent / 'samples' / 'revenue_260.txt').read_text().split()   # 月營收只抓這 260 檔。抽樣固定下來，不能重抽到成績好看為止
(F / 'jobs.txt').write_text('\n'.join([f'TaiwanStockPrice,{s},2011-01-01' for s in dead] + [f'TaiwanStockMonthRevenue,{s},2010-01-01' for s in rev])); print('股票', len(kind), '下市', len(dead), '月營收樣本', len(rev))

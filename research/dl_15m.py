"""15 分鐘 K 線：PAXG（一枚對應一盎司實體黃金，2020 起）、EURUSDT（當作歐元兌美元）、XAUUSDT 永續（只有近一年，用來核對）；另抓 Yahoo 黃金期貨 1 小時線核對。用法：python dl_15m.py <輸出資料夾>"""
import sys, io, re, json, zipfile, pathlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'; OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
def get(u):
    for i in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=40).read()
        except Exception:
            if i == 3: raise
def one(k): z = zipfile.ZipFile(io.BytesIO(get(f'{B}/{k}'))); return [[float(x) for x in r.split(',')[:6]] for r in z.read(z.namelist()[0]).decode().splitlines() if r[:1].isdigit()]
for name, p in (('PAXG', 'spot/monthly/klines/PAXGUSDT'), ('EUR', 'spot/monthly/klines/EURUSDT'), ('XAU', 'futures/um/monthly/klines/XAUUSDT')):
    ks = [k for k in re.findall(r'<Key>(.*?)</Key>', get(f'{B}?prefix=data/{p}/15m/').decode()) if k.endswith('.zip')]
    with ThreadPoolExecutor(12) as ex: d = pd.DataFrame([r for x in ex.map(one, ks) for r in x], columns=['t', 'o', 'h', 'l', 'c', 'v'])
    d.index = pd.to_datetime(d.t.where(d.t < 1e14, d.t // 1000), unit='ms'); d = d[~d.index.duplicated()].sort_index(); d.to_pickle(OUT / f'{name}.pkl'); print(name, len(d), d.index[0], d.index[-1])
for s in ('GC=F', 'EURUSD=X'):
    r = json.loads(get(f'https://query1.finance.yahoo.com/v8/finance/chart/{s}?interval=1h&range=730d'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k[0]: q[k] for k in ('open', 'high', 'low', 'close')}, index=pd.to_datetime(r['timestamp'], unit='s')).dropna(); d.to_pickle(OUT / f'{s[:2]}_1h.pkl'); print(s, len(d))

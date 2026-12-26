"""BTC、ETH、SOL 永續合約 15 分鐘 K 線（幣安官方歷史檔）。用法：python dl_perp15.py <m15 資料夾>"""
import sys, io, zipfile, pathlib, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'; OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
def one(a):
    s, m = a; u = f'{B}/data/futures/um/monthly/klines/{s}/15m/{s}-15m-{m}.zip'
    for i in range(4):
        try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u, timeout=40).read())); return [r.split(',')[:6] for r in z.read(z.namelist()[0]).decode().splitlines() if r[:1].isdigit()]
        except urllib.error.HTTPError as e:
            if e.code == 404: return []
        except Exception:
            if i == 3: raise
for s, a in (('BTCUSDT', '2020-01'), ('ETHUSDT', '2020-01'), ('SOLUSDT', '2020-09')):
    with ThreadPoolExecutor(16) as ex: R = [r for q in ex.map(one, [(s, str(m)) for m in pd.period_range(a, '2026-11', freq='M')]) for r in q]
    d = pd.DataFrame(R, columns=list('tohlcv')).astype(float); d.index = pd.to_datetime(d.t.where(d.t < 1e14, d.t // 1000), unit='ms'); d = d[~d.index.duplicated()].sort_index().drop(columns='t'); d.to_pickle(OUT / f'{s[:3]}.pkl'); print(s, d.shape, d.index[0], d.index[-1])

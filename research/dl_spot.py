"""BTC、ETH 現貨日線，算資金費套利真正的價差用。用法：python dl_spot.py <輸出資料夾>"""
import sys, io, zipfile, pathlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/monthly/klines'
def one(a):
    s, m = a
    try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f'{B}/{s}/1d/{s}-1d-{m}.zip', timeout=40).read()))
    except Exception as e: print('失敗', a, e); return []
    return [[s, int(r.split(',')[0]), float(r.split(',')[1]), float(r.split(',')[4])] for r in z.read(z.namelist()[0]).decode().splitlines() if r[:1].isdigit()]
J = [(s, str(m)) for s in ('BTCUSDT', 'ETHUSDT') for m in pd.period_range('2017-08', '2026-11', freq='M')]
with ThreadPoolExecutor(12) as ex: d = pd.DataFrame([r for x in ex.map(one, J) for r in x], columns=['sym', 't', 'o', 'c'])
d['date'] = pd.to_datetime(d.t.where(d.t < 1e14, d.t // 1000), unit='ms').dt.normalize(); d.to_pickle(pathlib.Path(sys.argv[1]) / 'spot.pkl'); print(d.shape, d.date.max())

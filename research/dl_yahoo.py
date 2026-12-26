"""下載 Yahoo 日線（還原權息）。用法：python dl_yahoo.py <輸出檔> <代號清單檔> [開始日]"""
import json, sys, time, pathlib, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
syms = pathlib.Path(sys.argv[2]).read_text().split(); START = int(pd.Timestamp(sys.argv[3]).timestamp()) if len(sys.argv) > 3 else 0
def one(s):
    u = f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(s)}?period1={START}&period2=4102444800&interval=1d&events=div,split'
    for i in range(4):
        try:
            r = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30).read())['chart']['result'][0]
            if not r.get('timestamp'): return None   # 有代號但一天資料都沒有（多半已下市），重試也不會有
            q = r['indicators']['quote'][0]
            d = pd.DataFrame({'t': r['timestamp'], **{k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, 'adj': r['indicators']['adjclose'][0]['adjclose']})
            d['date'] = (pd.to_datetime(d.t + r['meta']['gmtoffset'], unit='s')).dt.normalize(); d['sym'] = s
            return d.drop(columns='t').dropna(subset=['close'])
        except Exception as e:
            if '404' in str(e): return None
            time.sleep(2 + 4 * i)
    print('失敗', s, flush=True)
with ThreadPoolExecutor(4) as ex: out = [x for x in ex.map(one, syms) if x is not None and len(x)]
d = pd.concat(out); d.to_pickle(sys.argv[1]); print(len(syms), '檔要', len(out), '檔有', d.shape)

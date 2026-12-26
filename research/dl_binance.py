"""下載幣安官方歷史檔（Amazon S3 上的 data.binance.vision），含已下架的合約。用法：python dl_binance.py <輸出資料夾>"""
import io, re, sys, time, zipfile, pathlib, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

def get(url):
    for i in range(4):
        try: return urllib.request.urlopen(url, timeout=40).read()
        except Exception:
            if i == 3: raise
            time.sleep(1 + 2 * i)

def ls(prefix):
    out, m = [], ''
    while True:
        x = get(f'{B}?delimiter=/&prefix={urllib.parse.quote(prefix)}&marker={urllib.parse.quote(m)}').decode()
        out += re.findall(r'<CommonPrefixes><Prefix>(.*?)</Prefix>', x) + re.findall(r'<Key>(.*?)</Key>', x)
        t = re.search(r'<NextMarker>(.*?)</NextMarker>', x)
        if not t: return out
        m = t.group(1)

def rows(key):
    z = zipfile.ZipFile(io.BytesIO(get(f'{B}/{urllib.parse.quote(key)}')))
    return [r.split(',') for r in z.read(z.namelist()[0]).decode().splitlines() if r and r[0].isdigit()]

def fetch(kind, pre, cols, take):
    """列出每個合約的檔案，全部抓下來，存成一個檔"""
    syms = [p.split('/')[-2] for p in ls(pre) if p.endswith('USDT/')]
    sub = '1d/' if 'klines' in pre else ''
    with ThreadPoolExecutor(24) as ex:
        keys = [k for ks in ex.map(lambda s: ls(f'{pre}{s}/{sub}'), syms) for k in ks if k.endswith('.zip')]
        print(kind, len(syms), '個合約', len(keys), '個檔', flush=True)
        def one(k):
            try: s = k.split('/')[5]; return [[s] + [r[i] for i in take] for r in rows(k)]
            except Exception as e: print('失敗', k, e, flush=True); return []
        data = [r for rs in ex.map(one, keys) for r in rs]
    d = pd.DataFrame(data, columns=['sym'] + cols)
    for c in cols: d[c] = pd.to_numeric(d[c], errors='coerce')
    d.to_pickle(OUT / f'{kind}.pkl'); print(kind, d.shape, '完成', flush=True)

if sys.argv[2] == 'k': fetch('um_1d', 'data/futures/um/monthly/klines/', ['t', 'o', 'h', 'l', 'c', 'qv'], [0, 1, 2, 3, 4, 7])
if sys.argv[2] == 'f': fetch('um_fund', 'data/futures/um/monthly/fundingRate/', ['t', 'rate'], [0, 2])
if sys.argv[2] == 'm':  # 散戶多空帳戶比，只抓流動性最好的幾個；一天一個檔，取當天最後一筆
    syms = sys.argv[3].split(',')
    with ThreadPoolExecutor(24) as ex:
        keys = [k for ks in ex.map(lambda s: ls(f'data/futures/um/daily/metrics/{s}/'), syms) for k in ks if k.endswith('.zip')]
        print('metrics', len(keys), flush=True)
        def last(k):
            try:
                z = zipfile.ZipFile(io.BytesIO(get(f'{B}/{k}'))); L = z.read(z.namelist()[0]).decode().splitlines()
                return dict(zip(L[0].split(','), L[-1].split(','))) | {'file_day': k[-14:-4]}
            except Exception as e: print('失敗', k, e, flush=True)
        d = pd.DataFrame([x for x in ex.map(last, keys) if x])
    d.to_pickle(OUT / 'metrics.pkl'); print('metrics', d.shape, '完成', flush=True)

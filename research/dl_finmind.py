"""用 FinMind 免費次數補資料，每小時不超過 280 次（自己的帳號上限是 600 次，可以設 FINMIND_LIMIT=560）；被拒絕就停下來等，不換位址。用法：python dl_finmind.py <資料夾> <工作清單：dataset,代號,開始日>"""
import json, os, sys, time, pathlib, urllib.request, urllib.error
LIMIT = int(os.environ.get('FINMIND_LIMIT', 280)); KEY = {'Authorization': 'Bearer ' + os.environ['FINMIND_TOKEN']} if os.environ.get('FINMIND_TOKEN') else {}; OUT = pathlib.Path(sys.argv[1]); jobs = [l.split(',') for l in pathlib.Path(sys.argv[2]).read_text().split()]
used = [time.time()] * 12
for ds, sid, st in jobs:
    f = OUT / ds / f'{sid}.json'
    if f.exists(): continue
    f.parent.mkdir(parents=True, exist_ok=True)
    while True:
        used = [t for t in used if t > time.time() - 3600]
        if len(used) >= LIMIT: time.sleep(20); continue
        used.append(time.time())
        try:
            f.write_bytes(urllib.request.urlopen(urllib.request.Request(f'https://api.finmindtrade.com/api/v4/data?dataset={ds}&data_id={sid}&start_date={st}', headers=KEY), timeout=60).read()); break
        except urllib.error.HTTPError as e:
            print(ds, sid, e.code, flush=True)
            if e.code in (400, 401) and b'oken' in e.read(): sys.exit('金鑰失效，已停止。換好金鑰再重跑，抓過的不會重抓')
            if e.code in (402, 403, 429): time.sleep(900)
            else: break
        except Exception as e: print(ds, sid, e, flush=True); time.sleep(5)
    time.sleep(.3)
print('完成', len(jobs))

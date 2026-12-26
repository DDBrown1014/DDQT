"""標普 500 每季的成分股：讀維基百科「List of S&P 500 companies」當時的舊版頁面，不用事後的異動表往回推。
用法：python dl_sp500.py <輸出資料夾>。請求之間停 6 秒，被要求慢一點就等，不要改快。"""
import sys, json, re, time, pathlib, urllib.request, urllib.parse, urllib.error
import pandas as pd
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); U = 'https://en.wikipedia.org/w/api.php?'
def api(**k):
    for i in range(5):
        time.sleep(6)
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(U + urllib.parse.urlencode(dict(action='query', format='json', formatversion=2, prop='revisions', maxlag=5, **k)), headers={'User-Agent': 'research-script/1.0'}), timeout=60).read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503): raise
            w = int(e.headers.get('Retry-After') or 60); print('要求等', w, '秒', flush=True); time.sleep(w)
    raise SystemExit('一直被要求慢一點，先停')
f = OUT / 'revisions.json'
if not f.exists():
    R, c = [], {}
    while True:
        j = api(titles='List of S&P 500 companies', rvlimit=500, rvprop='ids|timestamp|size', **c); R += j['query']['pages'][0]['revisions']; print(len(R), R[-1]['timestamp'], flush=True)
        if 'continue' not in j: break
        c = {'rvcontinue': j['continue']['rvcontinue']}
    f.write_text(json.dumps(R))
r = pd.DataFrame(json.loads(f.read_text())); r['t'] = pd.to_datetime(r.timestamp).dt.tz_localize(None); r = r.sort_values('t'); ok = r[r['size'] > r['size'].rolling(9, center=True, min_periods=1).median() * .8]   # 大小突然縮水的多半是被亂改的版本
q = pd.date_range(ok.t.iloc[0].ceil('D'), '2026-12-26', freq='QS'); pick = {d: ok[ok.t <= d].iloc[-1].revid for d in q}; g = OUT / 'pages.json'; P = json.loads(g.read_text()) if g.exists() else {}
need = [str(v) for v in dict.fromkeys(pick.values()) if str(v) not in P]; print('每季', len(q), '還要抓', len(need), flush=True)
while need:
    j = api(revids='|'.join(need[:20]), rvprop='ids|content', rvslots='main'); got = {str(x['revid']): x['slots']['main'].get('content', '') for x in j['query']['pages'][0]['revisions'] if 'slots' in x}; P |= got; g.write_text(json.dumps(P)); print('抓到', len(got), flush=True); n = [x for x in need if x not in P]
    if len(n) == len(need): break
    need = n
pd.Series({str(k.date()): str(v) for k, v in pick.items()}).to_json(OUT / 'pick.json'); print('完成', len(P))

"""紙上交易，每天跑一次。只記帳，不會下單。

台灣時間早上跑（美股收盤後、台股開盤前）：
1. 抓最新資料。少一天就停下來，什麼都不寫
2. 把已經開過盤的日子記帳，用的是當時存下來的決定，不是重算的
3. 算下一個開盤日要持有什麼，存檔。存過的不會再改

用法：python paper_daily.py <資料夾> [--不下載]
測試用：--現在 2026-12-15T07:00+08:00 --開始 2026-12-15 --輸出 <資料夾>"""
import sys, os, json, time, shutil, pathlib, subprocess, datetime as dt, urllib.request, urllib.error
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from pandas.tseries import holiday as H
def arg(k, d): return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
ROOT = pathlib.Path(__file__).parents[1]; OUT = pathlib.Path(arg('--輸出', ROOT / '紙上交易')); START = arg('--開始', '2026-12-28')
NEED = {'^TWII', '00631L.TW', '^GSPC', '^NDX', 'SPY', 'QQQ', 'TQQQ', 'UPRO', 'SOXL', 'EFA', 'EEM', 'TLT', 'GLD', 'IEF', 'DBC'}   # 少一個就不做決定
CAPS = {'100萬': 1e6, '300萬': 3e6}

class NYSE(H.AbstractHolidayCalendar):
    rules = [H.Holiday('元旦', month=1, day=1, observance=H.sunday_to_monday), H.USMartinLutherKingJr, H.USPresidentsDay, H.GoodFriday, H.USMemorialDay, H.Holiday('六月節', month=6, day=19, observance=H.nearest_workday),
             H.Holiday('國慶', month=7, day=4, observance=H.nearest_workday), H.USLaborDay, H.USThanksgivingDay, H.Holiday('聖誕', month=12, day=25, observance=H.nearest_workday)]

def tw_closed(rows):
    """證交所公告的休市日。名稱有「交易日」的是說明哪天開始或結束交易，那天有開盤"""
    return {pd.Timestamp(int(r['Date'][:-4]) + 1911, int(r['Date'][-4:-2]), int(r['Date'][-2:])) for r in rows if '交易日' not in r['Name']}

def sessions(closed, a, b): return [d for d in pd.bdate_range(a, b) if d not in closed]

def clock(now, closed, tz, h, m):
    """最後一個已經收盤的交易日、下一個還沒開盤的交易日。第四個：現在是不是盤中，盤中資料不完整，不能做決定"""
    t = now.astimezone(ZoneInfo(tz)); d = pd.Timestamp(t.date()); done = (t.hour, t.minute) >= (h, m); early = (t.hour, t.minute) < (8, 30)
    s = sessions(closed, d - pd.Timedelta(days=20), d + pd.Timedelta(days=20)); return max(x for x in s if x < d or (x == d and done)), min(x for x in s if x > d or (x == d and early)), d if done else d - pd.Timedelta(days=1), d in s and not early and not done

def ready(a, b, closed_us):
    """現在可以決定哪個市場（台灣、美國）。台股要等前一晚的美股收盤，太早跑會用到不完整的資料；盤中都不行"""
    before = [d for d in sessions(closed_us, a[1] - pd.Timedelta(days=10), a[1]) if d < a[1]]; return not a[3] and max(before) == b[0], not b[3]

def extend(raw, live, last, nxt):
    """把還沒收盤的那一列拿掉，再補上「下一個開盤日」的假列（價格＝最後收盤）。策略程式不用改，就會算出下一個開盤要的部位"""
    j = json.loads((raw / 'TX.json').read_text()); r = pd.DataFrame(j['data']); r = r[r.date <= str(last['tw'].date())]; z = r[(r.date == r.date.max()) & (r.trading_session == 'position') & r.contract_date.str.fullmatch(r'\d{6}') & (r.close > 0)].copy()
    exp = z.contract_date.map(lambda c: pd.date_range(f'{c[:4]}-{c[4:]}-01', periods=31).to_series().loc[lambda s: s.dt.dayofweek == 2].iloc[2]); z = z[exp.to_numpy() > last['tw']]   # 第三個星期三到期，到期的不會有下一天
    for c in ('open', 'max', 'min'): z[c] = z.close
    z['date'] = str(nxt['tw'].date()); ok = {'台指期': pd.Timestamp(r.date.max())}; f = live / 'finmind'; f.mkdir(parents=True, exist_ok=True); (f / 'TaiwanFuturesDaily_data_id_TX.json').write_text(json.dumps(dict(data=pd.concat([r, z]).to_dict('records'))))
    (live / 'yahoo').mkdir(exist_ok=True); is_tw = lambda x: (x.str.endswith(('.TW', '.TWO')) | (x == '^TWII')).to_numpy(); other = ['TWD=X', 'BTC-USD', 'ETH-USD']
    for n in ('us', 'tw'):
        d = pd.read_pickle(raw / f'{n}.pkl'); d = d[d.date <= np.where(is_tw(d.sym), last['tw'], last['us'])]; e = d[~d.sym.isin(other)].drop_duplicates('sym', keep='last')
        e = e[e.date == np.where(is_tw(e.sym), last['tw'], last['us'])].copy(); t = is_tw(e.sym); ok[n] = set(e.sym); e['date'] = pd.to_datetime(np.where(t, nxt['tw'], nxt['us']))
        for c in ('open', 'high', 'low'): e[c] = e.close
        pd.concat([d, e]).to_pickle(live / 'yahoo' / f'{n}.pkl')
    return ok

def get(url, f, tries=3):
    for i in range(tries):
        try: b = urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=90).read(); json.loads(b); f.write_bytes(b); return
        except urllib.error.HTTPError as e:
            if e.code == 402: sys.exit('FinMind 這小時的免費次數用完了，下一小時再跑。什麼都沒寫')
            time.sleep(3)
        except Exception: time.sleep(3)
    sys.exit(f'抓不到 {f.name}，什麼都沒寫')

def download(raw):
    raw.mkdir(parents=True, exist_ok=True); F = 'https://api.finmindtrade.com/api/v4/data?dataset='
    get('https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule', raw / 'holiday.json'); get(F + 'TaiwanFuturesDaily&data_id=TX&start_date=2018-01-01', raw / 'TX.json'); get(F + 'TaiwanStockInfo', raw / 'info.json')
    kind = {r['stock_id']: r['type'] for r in json.loads((raw / 'info.json').read_text())['data'] if r['type'] in ('twse', 'tpex') and len(r['stock_id']) == 4 and r['stock_id'].isdigit() and r['stock_id'][0] != '0'}
    (raw / 'tw.txt').write_text('\n'.join(s + ('.TW' if t == 'twse' else '.TWO') for s, t in sorted(kind.items()))); (raw / 'us.txt').write_text(' '.join(['^TWII', '0050.TW', '00631L.TW', '^GSPC', '^NDX', 'BTC-USD', 'TWD=X', 'SPY', 'QQQ', 'TQQQ', 'UPRO', 'SOXL', 'EFA', 'EEM', 'TLT', 'GLD', 'IEF', 'DBC']))
    since = str((pd.Timestamp.today() - pd.Timedelta(days=1280)).date()); P = [subprocess.Popen([sys.executable, str(ROOT / 'research' / 'dl_yahoo.py'), str(raw / f'{n}.pkl'), str(raw / f'{n}.txt')] + a) for n, a in (('us', []), ('tw', [since]))]
    if any(p.wait() for p in P): sys.exit('Yahoo 下載失敗，什麼都沒寫')

def fill_index(d, rows, last):
    """Yahoo 的加權指數有時候隔天早上還沒有收盤價，用證交所開放資料補。收盤減漲跌要等於前一天的收盤，接不起來就不補"""
    t = d[d.sym == '^TWII'].sort_values('date'); day, c = t.date.iloc[-1], float(t.close.iloc[-1]); add = []
    for r in sorted(rows, key=lambda r: r['Date']):
        k = pd.Timestamp(int(r['Date'][:-4]) + 1911, int(r['Date'][-4:-2]), int(r['Date'][-2:])); v = float(r['TAIEX'])
        if k <= day or k > last: continue
        if abs(v - float(r['Change']) - c) > .1: break
        add.append(dict(date=k, sym='^TWII', open=v, high=v, low=v, close=v, adj=v, volume=0)); c = v
    return pd.concat([d, pd.DataFrame(add)], ignore_index=True) if add else d

def fill_etf(d, rows, last):
    """0050、00631L 也一樣：只補最後一天，日期要對，而且收盤減漲跌要等於 Yahoo 最後一筆的收盤。除息或分割那天接不起來，就不補"""
    add = []; q = {r['Code'] + '.TW': r for r in rows}
    for s in ('0050.TW', '00631L.TW'):
        t = d[d.sym == s].sort_values('date'); r = q.get(s)
        if r is None or t.empty or t.date.iloc[-1] >= last or pd.Timestamp(int(r['Date'][:-4]) + 1911, int(r['Date'][-4:-2]), int(r['Date'][-2:])) != last: continue
        try: o, h, l, c, g = (float(r[k]) for k in ('OpeningPrice', 'HighestPrice', 'LowestPrice', 'ClosingPrice', 'Change'))
        except ValueError: continue
        if abs(c - g - float(t.close.iloc[-1])) < .006: add.append(dict(date=last, sym=s, open=o, high=h, low=l, close=c, adj=c, volume=int(r['TradeVolume'])))
    return pd.concat([d, pd.DataFrame(add)], ignore_index=True) if add else d

def settle(acc, days, dec, feed, cols, bt):
    """逐日記帳。dec[(市場, 日期)] 是當時存的決定；沒有決定的那天只算漲跌，不換股"""
    from ddqt import paper
    us = np.isin(cols, paper.US); led = []
    for i, d in days:
        f = feed(i)
        if not f['op'].any(): continue
        go = np.zeros(len(cols), bool); tg = np.zeros(len(cols))
        for m, k in (('台灣', ~us), ('美國', us)):
            if (m, d) in dec: go |= k; tg += np.where(k, dec[(m, d)].reindex(cols).fillna(0).to_numpy(), 0.)
        for n, a in acc.items():
            if str(d.date()) <= a['日期']: continue
            b = dict(cash=a['現金'], val=pd.Series(a['持有'], dtype=float).reindex(cols).fillna(0).to_numpy(), peak=a['最高'], level=a['風控']); nav0 = a['淨值']
            hold = b['val'] / max(b['cash'] + b['val'].sum(), 1); b, x = paper.step(b, f | dict(tg=np.where(go, tg, hold), go=go)); g = float(bt.get(d, 0.) or 0.) if a['日期'] >= START else 0.
            a.update(日期=str(d.date()), 現金=round(b['cash'], 2), 持有={c: round(float(v), 2) for c, v in zip(cols, b['val']) if v > 0}, 最高=round(b['peak'], 2), 風控=b['level'], 淨值=round(x['淨值'], 2), 回測=round(a['回測'] * (1 + g), 6))
            led.append(dict(日期=str(d.date()), 帳戶=n, 淨值=round(x['淨值']), 當天=round(x['淨值'] / nav0 - 1, 5), 累計=round(x['淨值'] / CAPS[n] - 1, 5), 回測累計=round(a['回測'] - 1, 5), 差=round(x['淨值'] / CAPS[n] - a['回測'], 5), 回落=round(x['回落'], 5), 風控=b['level'], 投入=round(x['投入'], 4), 下單筆數=x['下單筆數'], 成本=round(x['成本']), 備註='' if go.any() else '沒有決定，不換股'))
    return led

def done(now):
    """下一個開盤的決定都存了，該記的帳也記了，就不用再下載一次"""
    h, s = OUT / '休市日.json', OUT / '帳戶.json'
    if not (h.exists() and s.exists()): return False
    ch, cu = {pd.Timestamp(x) for x in json.loads(h.read_text())}, set(NYSE().holidays('2026-01-01', '2030-12-31')); a, b = clock(now, ch, 'Asia/Taipei', 14, 30), clock(now, cu, 'America/New_York', 16, 30); lim = min(a[2], b[2])
    if not all((OUT / '決定' / f'{m}-{x[1].date()}.csv').exists() for m, x in (('台灣', a), ('美國', b))): return False
    last = max(x for c in (ch, cu) for x in sessions(c, lim - pd.Timedelta(days=20), lim)); return last < pd.Timestamp(START) or all(v['日期'] >= str(last.date()) for v in json.loads(s.read_text()).values())

def main():
    D = pathlib.Path(sys.argv[1]).resolve(); raw, live = D / 'raw', pathlib.Path(arg('--輸出', D)) / 'live'; now = dt.datetime.fromisoformat(arg('--現在', dt.datetime.now(dt.timezone.utc).isoformat()))
    if done(now): print('今天已經做過了，不用再跑'); return
    h = OUT / '休市日.json'; cu = set(NYSE().holidays('2026-01-01', '2030-12-31'))
    if h.exists():
        a, b = clock(now, {pd.Timestamp(x) for x in json.loads(h.read_text())}, 'Asia/Taipei', 14, 30), clock(now, cu, 'America/New_York', 16, 30)
        if not any(ok and not (OUT / '決定' / f'{m}-{x[1].date()}.csv').exists() for ok, m, x in zip(ready(a, b, cu), ('台灣', '美國'), (a, b))): print('現在沒有可以做的決定，先不下載。下一個開盤：台灣', a[1].date(), '美國', b[1].date()); return
    if '--不下載' not in sys.argv: download(raw)
    ch = tw_closed(json.loads((raw / 'holiday.json').read_text())) | {pd.Timestamp(x) for x in (json.loads(h.read_text()) if h.exists() else [])}; h.write_text(json.dumps(sorted(str(x.date()) for x in ch)))   # 證交所只給一年份，舊的要自己留著
    a, b = clock(now, ch, 'Asia/Taipei', 14, 30), clock(now, cu, 'America/New_York', 16, 30)
    last, nxt, lim = dict(tw=a[0], us=b[0]), dict(tw=a[1], us=b[1]), min(a[2], b[2]); print('最後收盤', {k: str(v.date()) for k, v in last.items()}, '下一個開盤', {k: str(v.date()) for k, v in nxt.items()})
    u = pd.read_pickle(raw / 'us.pkl')
    if u[u.sym == '^TWII'].date.max() < last['tw']: get('https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK', raw / 'taiex.json'); fill_index(u, json.loads((raw / 'taiex.json').read_text()), last['tw']).to_pickle(raw / 'us.pkl'); print('加權指數用證交所的資料補')
    u = pd.read_pickle(raw / 'us.pkl'); lag = [s for s in ('0050.TW', '00631L.TW') if u[u.sym == s].date.max() < last['tw']]
    if lag: get('https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL', raw / 'etf.json'); v = fill_etf(u, json.loads((raw / 'etf.json').read_text()), last['tw']); v.to_pickle(raw / 'us.pkl'); print('Yahoo 缺', lag, '，用證交所的資料補了', len(v) - len(u), '檔')
    shutil.rmtree(live, ignore_errors=True); live.mkdir(parents=True); ok = extend(raw, live, last, nxt); print('台股', len(ok['tw']), '檔')
    if ok['台指期'] != last['tw'] or NEED - ok['us'] or len(ok['tw']) < 1500: sys.exit(f"資料還沒到齊：台指期到 {ok['台指期'].date()}，缺 {sorted(NEED - ok['us'])}，台股 {len(ok['tw'])} 檔。什麼都沒寫，晚一點再跑")
    env = os.environ | dict(DDQT_DATA=str(live), DDQT_RES=str(live)); P = [subprocess.Popen([sys.executable, '-W', 'ignore', str(ROOT / 'research' / f'{t}.py')], env=env, stdout=subprocess.DEVNULL) for t in ('t1_tx', 't2_us', 't3_tw', 't5_bili')]
    if any([p.wait() for p in P]): sys.exit('策略程式出錯，什麼都沒寫')
    os.environ.update(DDQT_DATA=str(live)); sys.path.insert(0, str(ROOT)); from ddqt import paper
    N = json.loads((OUT / '名單.json').read_text()); end = max(nxt.values()); T, bt, w, M = paper.book(N, end - pd.Timedelta(days=130), end); T = T if 'TX' in T else T.assign(TX=0.)
    (OUT / '決定').mkdir(exist_ok=True); dec = {}
    for f in (OUT / '決定').glob('*.csv'): m, d = f.stem.split('-', 1); dec[(m, pd.Timestamp(d))] = pd.read_csv(f, dtype={'標的': str}).set_index('標的').目標比重
    S = OUT / '帳戶.json'; acc = json.loads(S.read_text()) if S.exists() else {n: dict(日期=str((pd.Timestamp(START) - pd.Timedelta(days=1)).date()), 現金=c, 持有={}, 最高=c, 風控=1., 淨值=c, 回測=1.) for n, c in CAPS.items()}
    more = sorted(({c for x in dec.values() for c in x.index} | {c for a in acc.values() for c in a['持有']}) - set(T.columns)); full = T.reindex(columns=sorted(set(T.columns) | set(more))).fillna(0); feed = paper.feed(full); cols = full.columns
    led = settle(acc, [(i, d) for i, d in enumerate(full.index) if pd.Timestamp(START) <= d <= lim], dec, feed, cols, bt); L = OUT / '帳本.csv'
    if led: pd.DataFrame(led).to_csv(L, mode='a', header=not L.exists(), index=False)
    S.write_text(json.dumps(acc, ensure_ascii=False, indent=1)); us = np.isin(cols, paper.US)
    for m, k, d, ok in zip(('台灣', '美國'), (~us, us), (nxt['tw'], nxt['us']), ready(a, b, cu)):
        f = OUT / '決定' / f'{m}-{d.date()}.csv'; x = full.loc[d][k]; x = x[x > 0].round(6).sort_values(ascending=False)
        if not ok: print(m, '盤中，或前一晚的美股還沒收盤，不做決定'); continue
        if d < pd.Timestamp(START): continue
        if f.exists(): print(m, d.date(), '已經決定過，不改'); continue
        x.rename('目標比重').rename_axis('標的').to_csv(f); print(m, d.date(), '決定', len(x), '檔，合計', round(x.sum(), 3))
    print(pd.DataFrame(led).to_string(index=False) if led else '沒有新的日子要記帳'); print('各市場比重', w.loc[min(nxt.values())].round(3).to_dict())
if __name__ == '__main__': main()

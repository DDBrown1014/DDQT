"""自動化帳戶，每天跑一次，接在 paper_daily.py 後面（docs/01 第 20 條）。只有假的錢，不會送單到任何券商。

1. 把已經開過盤的日子，照當時存的委託清單成交、對帳
2. 用已經存檔的決定，替下一個開盤日出委託清單，存檔

用法：python paper_auto.py <paper_daily 用的資料夾>
測試用：--現在、--不下載 同 paper_daily；--開始 日期；--幾成 1；--帳 <存放帳戶的資料夾>；--決定 <紙上交易資料夾>"""
import sys, os, json, pathlib, shutil, subprocess, tempfile, datetime as dt
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / 'research')]; ARGV = sys.argv; sys.argv = sys.argv[:1]; import paper_daily as P; sys.argv = ARGV
from auto.alerts import Log
CAPS = {'100萬': 1e6, '300萬': 3e6}
def fresh(live, nxt):
    """資料夾裡的資料，是不是剛好準備給這一個開盤日用的"""
    try: d = pd.read_pickle(live / 'yahoo' / 'us.pkl'); return d[d.sym == '^TWII'].date.max() == nxt['tw'] and d[d.sym == 'SPY'].date.max() == nxt['us'] and (live / 'pos' / 'K_bili_252.pkl').exists()
    except FileNotFoundError: return False
def guess(ft, fu, x, day, us, want):
    """下一個開盤日還沒有開盤價，先用最後收盤價估。台指期的程式要等隔天開盤才會產生那一列，所以這裡自己補。
    重要的標的（台指期、正 2、美股 ETF）少一個價格，就整份清單都不出，不可以默默跳過"""
    f = {k: v for k, v in ft.items() if k not in us} | {k: v for k, v in fu.items() if k in us}; z = x.iloc[-1]
    if x.index[-1] == day: f['TX'] = dict(px=float(z.close) * 10, r=float(z.close / z.open - 1), op=False, lim=False, roll=0.)
    lack = sorted(k for k in want if (k == 'TX' or not k[:4].isdigit() or k.endswith('.TW')) and not f.get(k, {}).get('px', 0) > 0)
    if lack: sys.exit(f'{lack} 沒有價格，委託清單不出，晚一點再試')
    return f
def shadow(o, f, dec, d, cols, us, S, scale):
    """影子帳：同樣放七成，但用原本的算法（知道開盤價才算股數）。差別就是「開盤前先決定股數」造成的"""
    from ddqt import paper
    go = np.zeros(len(cols), bool); tg = np.zeros(len(cols))
    for m, k in (('台灣', ~us), ('美國', us)):
        if (m, d) in dec: go |= k; tg += np.where(k, dec[(m, d)].reindex(cols).fillna(0).to_numpy() * scale, 0.)
    b = dict(cash=o['cash'], val=pd.Series(o['val'], dtype=float).reindex(cols).fillna(0).to_numpy(), peak=o['peak'], level=o['level']); hold = b['val'] / (b['cash'] + b['val'].sum()); b, x = paper.step(b, f | dict(tg=np.where(go, tg, hold), go=go), S)
    return dict(cash=float(b['cash']), val={c: float(v) for c, v in zip(cols, b['val']) if v > 0}, peak=float(b['peak']), level=float(b['level'])), float(x['淨值'])
def main():
    D = pathlib.Path(sys.argv[1]).resolve(); src = pathlib.Path(P.arg('--決定', ROOT / '紙上交易')); out = pathlib.Path(P.arg('--帳', ROOT / '紙上交易' / '自動')); start = pd.Timestamp(P.arg('--開始', '2027-01-04')); now = dt.datetime.fromisoformat(P.arg('--現在', dt.datetime.now(dt.timezone.utc).isoformat()))
    live = D / 'live'; os.environ['DDQT_DATA'] = str(live)   # 一定要在載入 ddqt 之前指定，不然會讀到別的資料夾
    from auto.five import Five, RULE, SCALE, rows; from ddqt import engine, paper, tx; assert engine.DATA == live and tx.DATA == live, '資料夾不對'
    scale = float(P.arg('--幾成', SCALE)); ch = {pd.Timestamp(x) for x in json.loads((src / '休市日.json').read_text())}; cu = set(P.NYSE().holidays('2026-01-01', '2030-12-31')); a, b = P.clock(now, ch, 'Asia/Taipei', 14, 30), P.clock(now, cu, 'America/New_York', 16, 30); nxt, lim = dict(tw=a[1], us=b[1]), min(a[2], b[2]); bad = []
    def log(n): L = Log(out / n); return lambda what, level='紀錄', **k: (bad.append(what) if level == '警報' else None, L(what, level, **k))
    A = {n: Five(out / n, c, log(n), scale=scale) for n, c in CAPS.items()}; last = max([x for c in (ch, cu) for x in P.sessions(c, lim - pd.Timedelta(days=20), lim)]); todo = [(m, d) for m, d in (('台灣', nxt['tw']), ('美國', nxt['us'])) if d >= start and (src / '決定' / f'{m}-{d.date()}.csv').exists() and any(f'{m}-{d.date()}' not in x.x['sheets'] for x in A.values())]
    if not todo and (last < start or all(x.x['day'] >= str(last.date()) for x in A.values())): print('自動化帳戶沒有要做的事。下一個開盤：台灣', nxt['tw'].date(), '美國', nxt['us'].date()); return
    if not fresh(live, nxt):   # 原本的帳已經做完，這裡卻沒做完時才會走到：重新準備一份資料，不動原本的帳
        t = pathlib.Path(tempfile.mkdtemp(dir=D if D.exists() else None)); [shutil.copy(src / f, t) for f in ('名單.json', '休市日.json')]; r = subprocess.run([sys.executable, '-W', 'ignore', str(ROOT / 'research' / 'paper_daily.py'), str(D), '--輸出', str(t), '--現在', now.isoformat()] + ['--不下載'] * ('--不下載' in sys.argv))
        if r.returncode or not fresh(t / 'live', nxt): sys.exit('資料還沒準備好，自動化帳戶今天什麼都沒寫') if todo or r.returncode else print('現在不能準備資料，下次再記帳'); return
        shutil.rmtree(live, ignore_errors=True); shutil.move(t / 'live', live)
    dec = {}
    for f in (src / '決定').glob('*.csv'): m, d = f.stem.split('-', 1); dec[(m, pd.Timestamp(d))] = pd.read_csv(f, dtype={'標的': str}).set_index('標的').目標比重
    end = max(nxt.values()); T, bt, *_ = paper.book(json.loads((src / '名單.json').read_text()), end - pd.Timedelta(days=130), end); T = T if 'TX' in T else T.assign(TX=0.); more = {c for x in dec.values() for c in x.index} | {c for x in A.values() for c in {*x.b.positions(), *x.x.get('old', {}).get('val', {})}}
    T = T.reindex(columns=sorted(set(T.columns) | more)).fillna(0); C = T.columns; us = np.isin(C, paper.US); feed = paper.feed(T); S = paper.SET | dict(減半=RULE.dd_half, 全停=RULE.dd_stop)
    for i, d in enumerate(T.index):
        if not start <= d <= lim: continue
        f = feed(i); day = str(d.date())
        if not f['op'].any(): continue
        for n, x in A.items():
            if x.x['day'] >= day: continue
            o, v = shadow(x.x.get('old') or dict(cash=x.start, val={}, peak=x.start, level=1.), f, dec, d, C, us, S, scale); g = scale * float(bt.get(d, 0.) or 0.) if x.x['day'] else 0.; z = x.x['rows'][-1]['回測累計'] if x.x.get('rows') else 0.
            miss = [m for m, k in (('台灣', ~us), ('美國', us)) if f['op'][k].any() and f'{m}-{day}' not in x.x['sheets']]
            x.execute(day, rows(f, C), '、'.join(miss) + '沒有開盤前的清單，不下單' if miss else '', dict(影子累計=round(v / x.start - 1, 5), 回測累計=round((1 + z) * (1 + g) - 1, 6)), dict(old=o))
    ix = {str(d.date()): i for i, d in enumerate(T.index)}; ft, fu = (rows(feed(ix[str(nxt[k].date())]), C) for k in ('tw', 'us')); f = guess(ft, fu, tx.tx(), a[0], paper.US, {k for q in todo for k, v in dec[q].items() if v > 0} | {k for x in A.values() for k in x.b.positions()})
    (out / '委託').mkdir(parents=True, exist_ok=True)
    for m, d in todo:
        t = [dict(帳戶=n, 標的=r['sym'], 買賣=r['side'], 數量=int(r['qty']), 約多少錢=round(r['qty'] * r['ref']), 原因=r['why'], 風控=r['擋下'] or '通過') for n, x in A.items() for r in x.prepare(str(d.date()), m, dec[(m, d)].to_dict(), f)]
        pd.DataFrame(t, columns=['帳戶', '標的', '買賣', '數量', '約多少錢', '原因', '風控']).to_csv(out / '委託' / f'{m}-{d.date()}.csv', index=False); print(f'{m} {d.date()} 委託清單 {len(t)} 張'); print(pd.DataFrame(t).to_string(index=False)) if t else None
    R = pd.DataFrame([dict(日期=r['日期'], 帳戶=n) | r for n, x in A.items() for r in x.x.get('rows', [])])
    if len(R): R = R.sort_values(['日期', '帳戶'], kind='stable'); R.insert(R.columns.get_loc('回落'), '和影子差', (R.累計 - R.影子累計).round(5)); R.to_csv(out / '帳本.csv', index=False); print(R.tail(4).to_string(index=False))
    if any('對不上' in w or '查不到' in w or '停止下單' in w for w in bad): sys.exit('有對不上或結果不明的單，請人工檢查')   # 讓 GitHub 寄失敗通知
if __name__ == '__main__': main()

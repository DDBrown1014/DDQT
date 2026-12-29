"""月營收的紙上交易（規則：docs/01 第 12 條）。和第一本帳分開，只記帳，不會下單。

每月 11 日以後的第一個交易日收盤後決定，下一個交易日開盤換股。平常只記帳。
1. 抓最新股價，把已經開過盤的日子記帳，用的是當時存下來的決定
2. 到了換股的日子才抓營收（約 1,100 檔，要 2 到 4 小時），用 t8_revenue.py 算部位，存檔。存過的不會再改

用法：python paper_revenue.py <資料夾> [--不下載]
測試用：--現在 2026-12-11T15:00+08:00 --輸出 <資料夾> --試跑 30（只抓 30 檔，不檢查資料夠不夠）"""
import sys, os, json, shutil, pathlib, subprocess, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import paper_daily as P
arg, ROOT, CAPS = P.arg, P.ROOT, P.CAPS; OUT = pathlib.Path(arg('--輸出', ROOT / '紙上交易' / '月營收')); BASE = ['回測', '平均買', '0050']

def window(d, closed):
    """這個月什麼時候可以決定：11 日以後的第一個交易日，到 20 日"""
    a = min(P.sessions(closed, d.replace(day=11), d.replace(day=11) + pd.Timedelta(days=20))); return a, max(a, d.replace(day=20))

def due(last, closed, dec):
    """最後一個收盤日在期間內，而且這個月還沒決定過"""
    a, b = window(last, closed); return a <= last <= b and not any(k > a and k <= b + pd.Timedelta(days=15) for k in dec)

def note(d, closed, dec):
    a, b = window(d, closed); return '這個月資料不夠，沒有換股' if d > b and min(dec) < a and not any(a < k <= b + pd.Timedelta(days=15) for k in dec) else ''

def book(b, f, tg):
    """記一天。沒有決定的日子不換股；但跌破 20%、30% 的那天一定要處理，不能等到下個月"""
    from ddqt import paper
    hold = b['val'] / max(b['cash'] + b['val'].sum(), 1); n, x = paper.step(b, f | dict(tg=hold if tg is None else tg, go=np.full(len(hold), tg is not None)))
    return paper.step(b, f | dict(tg=hold, go=np.ones(len(hold), bool))) if tg is None and n['level'] < b['level'] else (n, x)

def carry(dec, days, opened):
    """決定要換股的那天臨時休市（颱風假），就留到下一個有開盤的日子。回傳：哪天開盤、執行哪一份決定"""
    out, wait = {}, None
    for d, o in zip(days, opened):
        wait = d if d in dec else wait
        if o and wait is not None: out[d], wait = wait, None
    return out

def gone(O, names, d, n=20):
    """下市，或連續 20 個交易日沒有開盤價的股票，用最後的價格賣掉，不然錢會永遠卡在裡面"""
    x = O.loc[:d].iloc[-n:]; return {s for s in names if s not in O or x[s].isna().all()}

def compare(dec, O, C, us):
    """每天開盤看得到的漲跌：回測、同一批全部平均買、0050。第一次換股那天開盤才買，所以從隔天開始算"""
    from ddqt import stocks, costs
    k = sorted(dec); i = O.index; W = lambda c: pd.DataFrame({i[i < d][-1]: dec[d][c] for d in k}).T.fillna(0); r = {n: stocks.hold(W(c), O, C, costs.TW_BUY, costs.TW_SELL)[0] for n, c in (('回測', '目標比重'), ('平均買', '平均買比重'))}
    q = us[(us.sym == '0050.TW') & (us.open > 0)].drop_duplicates('date').set_index('date'); z = (q.open * q.adj / q.close).pct_change(); r = {n: pd.Series(x.to_numpy(), [i[i > d][0] for d in x.index]) for n, x in r.items()}; return pd.DataFrame(r | {'0050': z[z.index > k[0]]}).fillna(0)

def main():
    D = pathlib.Path(sys.argv[1]).resolve(); raw, live = D / 'raw', D / 'live_rev'; now = lambda: dt.datetime.fromisoformat(arg('--現在', dt.datetime.now(dt.timezone.utc).isoformat())); trial = int(arg('--試跑', 0))
    (OUT / '決定').mkdir(parents=True, exist_ok=True); S, L, h = OUT / '帳戶.json', OUT / '帳本.csv', ROOT / '紙上交易' / '休市日.json'; ch = {pd.Timestamp(x) for x in json.loads(h.read_text())}
    dec = {pd.Timestamp(f.stem.split('-', 1)[1]): pd.read_csv(f, dtype={'標的': str}).set_index('標的') for f in (OUT / '決定').glob('*.csv')}; acc = json.loads(S.read_text()) if S.exists() else {}
    a = P.clock(now(), ch, 'Asia/Taipei', 14, 30); behind = dec and (not acc or min(v['日期'] for v in acc.values()) < str(a[0].date())) and a[0] >= min(dec)
    if not trial and not behind and (a[3] or not due(a[0], ch, dec)): print('還不到換股的日子，帳也記好了。最後收盤', a[0].date()); return
    if '--不下載' not in sys.argv: P.download(raw)
    ch |= P.tw_closed(json.loads((raw / 'holiday.json').read_text())); cu = set(P.NYSE().holidays('2026-01-01', '2030-12-31')); a, b = P.clock(now(), ch, 'Asia/Taipei', 14, 30), P.clock(now(), cu, 'America/New_York', 16, 30); last, nxt = a[0], a[1]
    shutil.rmtree(live, ignore_errors=True); live.mkdir(parents=True); ok = P.extend(raw, live, dict(tw=last, us=b[0]), dict(tw=nxt, us=b[1])); print('最後收盤', last.date(), '下一個開盤', nxt.date(), '台股', len(ok['tw']), '檔')
    if ok['台指期'] != last or len(ok['tw']) < 1500: sys.exit('股價還沒到齊，什麼都沒寫')
    os.environ.update(DDQT_DATA=str(live), DDQT_RES=str(live)); sys.path.insert(0, str(ROOT)); from ddqt import paper; import t3_tw as t3
    if behind: settle(dec, acc, last, ch, t3, live, S, L)
    if a[3] or not (trial or due(last, ch, dec)): return
    U = ((t3.liq >= 1e7) & (t3.age >= 250) & t3.C.notna()).loc[last]; want = sorted(U[U].index)[:trial or None]; F = live / 'finmind'; (F / 'jobs_rev.txt').write_text('\n'.join(f'TaiwanStockMonthRevenue,{s},{(last - pd.Timedelta(days=1280)).date()}' for s in want)); print('要抓營收', len(want), '檔', flush=True)
    if '--營收' in sys.argv: shutil.copytree(arg('--營收', ''), F / 'TaiwanStockMonthRevenue')
    if subprocess.run([sys.executable, str(ROOT / 'research' / 'dl_finmind.py'), str(F), str(F / 'jobs_rev.txt')]).returncode: sys.exit('營收下載失敗，沒有做決定')
    m = str(last.date().replace(day=1)); prev = str((last.replace(day=1) - pd.Timedelta(days=1)).date().replace(day=1)); have = {s: {r['date'] for r in json.loads((F / 'TaiwanStockMonthRevenue' / f'{s}.json').read_text())['data']} for s in want if (F / 'TaiwanStockMonthRevenue' / f'{s}.json').exists()}
    old = [s for s in have if prev in have[s]]; new = [s for s in old if m in have[s]]; print('上個月有營收的', len(old), '檔，這個月也有的', len(new), '檔')
    if not trial and (len(have) < len(want) * .95 or len(old) < len(want) * .9 or len(new) < len(old) * .95): sys.exit('這個月的營收還沒到齊，沒有做決定，下一個交易日再試')
    if subprocess.run([sys.executable, '-W', 'ignore', str(ROOT / 'research' / 't8_revenue.py'), '--set=全部', '--只算部位'], stdout=subprocess.DEVNULL).returncode: sys.exit('策略程式出錯，沒有做決定')
    p = {k: v[v.date == nxt].set_index('sym').w for k, v in pd.read_pickle(live / 'pos' / 'H3_tw_revenue_all.pkl').items()}; k = [x for x in p if not x.startswith('對照')]; assert len(k) == 12
    x = pd.DataFrame({'目標比重': pd.concat([p[c] / 12 for c in k]).groupby(level=0).sum(), '平均買比重': p['對照：樣本全部平均買']}).fillna(0).round(6).rename_axis('標的').sort_values(['目標比重', '平均買比重'], ascending=False)
    if not trial and P.clock(now(), ch, 'Asia/Taipei', 14, 30)[1] != nxt: sys.exit('算完已經開盤了，不能用，沒有做決定')
    f = OUT / '決定' / f'台灣-{nxt.date()}.csv'; x.to_csv(f); print(f.name, '決定', int((x.目標比重 > 0).sum()), '檔，合計', x.目標比重.sum().round(3), '；平均買', int((x.平均買比重 > 0).sum()), '檔')

def settle(dec, acc, last, ch, t3, live, S, L):
    from ddqt import paper, costs
    first = min(dec); days = pd.date_range(first, last); T = pd.DataFrame(0., days, sorted(({c for x in dec.values() for c in x.index[x.目標比重 > 0]} | {c for a in acc.values() for c in a['持有']}) & set(t3.O))).assign(TX=0.); T = T[sorted(T)]; cols = T.columns; feed = paper.feed(T); bt = compare(dec, t3.O, t3.C, pd.read_pickle(live / 'yahoo' / 'us.pkl')); led = []
    acc = acc or {n: dict(日期=str((first - pd.Timedelta(days=1)).date()), 現金=c, 持有={}, 最高=c, 風控=1., 淨值=c) | {k: 1. for k in BASE} for n, c in CAPS.items()}
    F = [feed(i) for i in range(len(days))]; todo = carry(dec, days, [f['op'].any() for f in F])
    for d, f in zip(days, F):
        g = bt.loc[d] if d in bt.index else dict.fromkeys(BASE, 0.)
        if not f['op'].any(): continue
        for n, a in acc.items():
            if str(d.date()) <= a['日期']: continue
            out = gone(t3.O, a['持有'], d); cash = sum(a['持有'][c] for c in out) * (1 - costs.TW_SELL); a['持有'] = {c: v for c, v in a['持有'].items() if c not in out}; a['現金'] += cash; tip = '換股' if d in todo else note(d, ch, dec); tip += f'；{len(out)} 檔下市或長期停牌，用最後價格賣掉' if out else ''
            b = dict(cash=a['現金'], val=pd.Series(a['持有'], dtype=float).reindex(cols).fillna(0).to_numpy(), peak=a['最高'], level=a['風控']); nav0 = a['淨值']; b, x = book(b, f, dec[todo[d]].目標比重.reindex(cols).fillna(0).to_numpy() if d in todo else None)
            a.update(日期=str(d.date()), 現金=round(b['cash'], 2), 持有={c: round(float(v), 2) for c, v in zip(cols, b['val']) if v > 0}, 最高=round(b['peak'], 2), 風控=b['level'], 淨值=round(x['淨值'], 2)); a.update({k: round(a[k] * (1 + float(g[k])), 6) for k in BASE})
            led.append(dict(日期=str(d.date()), 帳戶=n, 淨值=round(x['淨值']), 當天=round(x['淨值'] / nav0 - 1, 5), 累計=round(x['淨值'] / CAPS[n] - 1, 5)) | {f'{k}累計': round(a[k] - 1, 5) for k in BASE} | dict(和回測差=round(x['淨值'] / CAPS[n] - a['回測'], 5), 回落=round(x['回落'], 5), 風控=b['level'], 投入=round(x['投入'], 4), 下單筆數=x['下單筆數'], 成本=round(x['成本']), 備註=tip.strip('；')))
    if led: pd.DataFrame(led).to_csv(L, mode='a', header=not L.exists(), index=False); S.write_text(json.dumps(acc, ensure_ascii=False, indent=1)); print(pd.DataFrame(led).tail(6).to_string(index=False))
if __name__ == '__main__': main()

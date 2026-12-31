"""資料擷取與檢查。資料有問題就停，不猜、不補"""
import json, time, urllib.parse, urllib.request
import pandas as pd
def yahoo(sym, days='2y', tries=4, get=None, wait=time.sleep):   # 【人工確認】Yahoo 不是正式資料源，會缺漏、會改格式。放真錢要改用券商行情，Yahoo 只拿來核對
    get = get or (lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=30).read())
    for i in range(tries):
        try: r = json.loads(get(f'https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}?range={days}&interval=1d'))['chart']['result'][0]; break
        except Exception:
            if i == tries - 1: raise
            wait(2 ** i)
    q = r['indicators']['quote'][0]; d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')} | dict(adj=r['indicators']['adjclose'][0]['adjclose']), pd.to_datetime([t + r['meta']['gmtoffset'] for t in r['timestamp']], unit='s').normalize())
    return d[~d.index.duplicated(keep='last')]
def adjust(d): k = d.adj / d.close; return pd.DataFrame({c: d[c] * k for c in ('open', 'high', 'low', 'close')})   # 還原股利，最新一天的價格等於真正的成交價
def problems(d, last, need=230):
    """回傳所有問題，空的才能用。last：交易日曆說最後一個應該要有收盤的日子"""
    if d is None or len(d) < need: return ['歷史資料不夠長']
    p, t = d[['open', 'high', 'low', 'close']], []
    if d.index[-1] != pd.Timestamp(last): t.append(f'最後一天是 {d.index[-1].date()}，應該是 {pd.Timestamp(last).date()}')
    if not d.index.is_monotonic_increasing or d.index.duplicated().any(): t.append('日期重複或沒有照順序')
    if p.tail(need).isna().any().any() or (p.tail(need) <= 0).any().any(): t.append('有缺價或價格不是正的')
    if (d.high < p.max(axis=1) - 1e-9 * d.high).tail(need).any() or (d.low > p.min(axis=1) + 1e-9 * d.low).tail(need).any(): t.append('最高最低價不合理')
    if d.close.pct_change(fill_method=None).tail(need).abs().max() > .25: t.append('一天漲跌超過 25%，可能是分割沒還原')
    return t

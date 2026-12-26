"""把標普 500 歷年成分股的股價整理成一個檔。用法：python mk_sp500.py <資料根目錄>。先跑 dl_sp500.py，再用 dl_yahoo.py 下載 sp500/tickers.txt（可以分成好幾個 yahoo/sp_*.pkl）"""
import sys, pathlib
import pandas as pd
D = pathlib.Path(sys.argv[1]); d = pd.concat([pd.read_pickle(f) for f in sorted((D / 'yahoo').glob('sp_*.pkl'))]).drop_duplicates(['date', 'sym'])
# 代號現在是別家公司的（2026/12/26 逐檔比對過公司名稱）：Compuware、El Paso、Genzyme、King Pharmaceuticals、Smith International、Sunoco。當作沒有資料
WRONG = ['CPWR', 'EP', 'GENZ', 'KG', 'SII', 'SUN']; d = d[~d.sym.isin(WRONG)].sort_values(['sym', 'date'])
# 分拆沒還原好，那一天當作沒漲沒跌：把那天以前的還原價整段調整。Danaher 分出 Fortive、Tyco（現在的 JCI）一分為三
for s, t in (('DHR', '2016-07-05'), ('JCI', '2007-07-02')): m = d.sym == s; new = d.loc[m & (d.date == t), 'adj'].iloc[0]; old = d.loc[m & (d.date < t), 'adj'].iloc[-1]; d.loc[m & (d.date < t), 'adj'] *= new / old; print(s, t, '調整', round(new / old, 3))
d.to_pickle(D / 'yahoo' / 'sp500.pkl'); print(d.shape, d.sym.nunique(), '檔')

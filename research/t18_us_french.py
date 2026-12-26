"""P 家族 A：Ken French 資料庫，含已下市公司。只買每種因子最好的十分之一（市值加權），扣估計的成本。規則見 docs/01 修改紀錄 10。只看到 2024"""
import sys, re, zipfile, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, costs
D = engine.DATA / 'french'; K = {'動能': ('10_Portfolios_Prior_12_2', 'Hi PRIOR', .35), '低波動': ('Portfolios_Formed_on_VAR', 'Lo 10', .30), '短期反轉': ('10_Portfolios_Prior_1_0', 'Lo PRIOR', .90), '價值': ('Portfolios_Formed_on_BE-ME', 'Hi 10', .4 / 12), '獲利能力': ('Portfolios_Formed_on_OP', 'Hi 10', .4 / 12), '少擴張': ('Portfolios_Formed_on_INV', 'Lo 10', .4 / 12), '小型股': ('Portfolios_Formed_on_ME', 'Lo 10', .4 / 12)}
def read(n):
    """每個檔的第一張表就是「市值加權、每月」，讀到第一個不是年月的列為止"""
    z = zipfile.ZipFile(D / f'{n}.zip'); t = z.read(z.namelist()[0]).decode('latin1').splitlines(); i = next(k for k, l in enumerate(t) if re.match(r'\s*\d{6}\s*,', l)); assert n.startswith('F-F') or 'eight' in t[i - 2] and 'Equal' not in t[i - 2], t[i - 2]; j = i
    while re.match(r'\s*\d{6}\s*,', t[j]): j += 1
    x = pd.DataFrame([[float(v) for v in l.split(',')] for l in t[i:j]], columns=['ym'] + [c.strip() for c in t[i - 1].split(',')[1:]]); x.index = pd.PeriodIndex(x.pop('ym').astype(int).astype(str), freq='M'); return x.where(x > -99) / 100
def show(r):
    c = np.r_[1, (1 + r).cumprod()]; return dict(每月=r.mean(), 夏普=r.mean() / r.std() * 12 ** .5, 最深跌=(c / np.maximum.accumulate(c) - 1).min())
if __name__ == '__main__':
    f = read('F-F_Research_Data_Factors'); m = f['Mkt-RF'] + f['RF']; rows = []
    for k, (n, c, turn) in K.items():
        g = read(n)[c]; r = g - 2 * turn * costs.US
        for a, b in (('1994', '2022'), ('2023', '2024'), ('1964', '1993')):
            x, y = r.loc[a:b].align(m.loc[a:b], join='inner'); X = np.column_stack([np.ones(len(y)), y]); q, *_ = np.linalg.lstsq(X, x, rcond=None); u = x - X @ q; s = (u @ u / (len(x) - 2) * np.linalg.inv(X.T @ X)[0, 0]) ** .5; d = x - y
            rows.append(dict(因子=k, 期間=f'{a}–{b}', 月數=len(x)) | show(x) | dict(大盤每月=y.mean(), 大盤夏普=y.mean() / y.std() * 12 ** .5, 大盤最深跌=show(y)['最深跌'], 每月多賺=d.mean(), 差的t值=d.mean() / d.std() * len(d) ** .5, 扣大盤每年=q[0] * 12, t值=q[0] / s, 贏大盤=d.mean() > 0))
    t = pd.DataFrame(rows); t.to_csv(engine.RES / 'P_french.csv', index=False, float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 250); print(t.sort_values('期間', kind='stable').round(4).to_string(index=False))

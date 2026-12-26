"""2020/1 到 2025/11 每個月初各開一台網格（上下 20%、每格 1%），看多久爆倉。只是描述，不拿來挑策略"""
import sys, pathlib; sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np, pandas as pd
import t12_grid as n
from ddqt import engine
from ddqt.grid import grid
rows = []
for m in ('BTC', 'ETH', 'SOL'):
    d, f, (mk, tk), _, _ = n.data(m); A = [d[k].to_numpy(float) for k in 'ohlc'] + [f.to_numpy(float)]
    for s in pd.date_range(max(d.index[0], pd.Timestamp('2020-01-01')).ceil('D'), '2025-11-30', freq='MS'):
        i, j = d.index.searchsorted(s), d.index.searchsorted(s + pd.Timedelta(days=365)); y = np.arange(j - i) // 96; hold = d.c.iloc[j - 1] / d.o.iloc[i] - 1
        for md in (1, 0, -1):
            for st in (1, 0):
                for L in (1, 2, 3, 5, 10): e, dead, won, k, rs = grid(*[x[i:j] for x in A], y, .2, .01, float(L), md, st, mk, tk, 0., 0.); rows.append((m, f'{n.MODE[md]} {n.STOP[st]}', L, s, dead / 96 if dead >= 0 else np.nan, e[-1] - 1, won > 0, hold))
t = pd.DataFrame(rows, columns=['市場', '做法', '槓桿', '開始', '第幾天爆倉', '一年後', '網格利潤是正的', '買了放著']); g = t.groupby(['做法', '槓桿']); o = pd.DataFrame({'台數': g.size(), '30天內爆倉': g.第幾天爆倉.apply(lambda x: (x <= 30).mean()), '90天內': g.第幾天爆倉.apply(lambda x: (x <= 90).mean()), '一年內': g.第幾天爆倉.apply(lambda x: x.notna().mean()), '一年後賺錢': g.一年後.apply(lambda x: (x > 0).mean()), '一年後中位數': g.一年後.median(), '贏過買了放著': g.apply(lambda x: (x.一年後 > x.買了放著).mean()), '網格利潤是正的': g.網格利潤是正的.mean()})
o.to_csv(engine.RES / 'N_grid_start.csv', float_format='%.4f'); pd.set_option('display.unicode.east_asian_width', True); pd.set_option('display.width', 200); print(o.round(2).to_string()); b = t.drop_duplicates(['市場', '開始']).買了放著; print('買了放著：一年後賺錢', round((b > 0).mean(), 2), '中位數', round(b.median(), 2))

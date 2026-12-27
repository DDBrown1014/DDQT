"""Q 家族沒過的原因：美股漲跌在台指期開盤時就反映完了嗎？只描述 2024 年以前的事實，不是策略。"""
import numpy as np, pandas as pd, sys
import t21_us_lead as q
from ddqt import engine
g = q.d[q.d.sym == '^GSPC'].drop_duplicates('date').set_index('date').close; us = q.seen(pd.DataFrame({'us': g.pct_change().fillna(0)})).us
x = q.x; c = x.px / (1 + x.rcc); y = pd.DataFrame({'美股': us, '開盤跳空': (1 + x.rcc) / (1 + x.day) - 1, '開盤到收盤': x.day, '開盤到隔天開盤': x.roo}).loc['1998-08':'2024']; y = y[(x.rcc.reindex(y.index).notna())]
new = q.seen(pd.DataFrame({'n': pd.Series(np.arange(len(g)) * 1., g.index)})).n.diff().reindex(y.index) == 1; y = y[new]   # 只看剛好隔一個美股交易日的
print('天數', len(y)); print('和前一晚美股的相關係數', y.corr().美股.drop('美股').round(3).to_dict())
b = pd.cut(y.美股, [-1, -.02, -.01, 0, .01, .02, 1], labels=['跌 2% 以上', '跌 1～2%', '跌 0～1%', '漲 0～1%', '漲 1～2%', '漲 2% 以上']); t = (y.groupby(b, observed=True)[['美股', '開盤跳空', '開盤到收盤', '開盤到隔天開盤']].mean() * 100).round(3); t.insert(0, '天數', b.value_counts()); print(t.to_string()); t.to_csv(engine.RES / 'Q_facts.csv')
for i, j in (('1998', '2009'), ('2010', '2024')): z = y.loc[i:j]; print(i, j, z.corr().美股.drop('美股').round(3).to_dict())

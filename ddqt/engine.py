"""回測核心。規則只有一條：第 t 天收盤決定的部位，第 t+1 天開盤才成交，吃到的是 t+1 開盤到 t+2 開盤的漲跌。"""
import os, pathlib, json
import numpy as np, pandas as pd
from . import stats
DATA = pathlib.Path(os.environ.get('DDQT_DATA', pathlib.Path(__file__).parents[2] / 'data'))
RES = pathlib.Path(os.environ.get('DDQT_RES', pathlib.Path(__file__).parents[1] / 'results'))
last = None   # 最近一次回測用的部位，Log.add 會收走，紙上交易要用

def run(pos, r_oo, cost):
    """pos：收盤後決定的部位（1＝全部做多，-1＝全部做空）。r_oo[t]：t 開盤到 t+1 開盤的報酬。cost：單邊成本"""
    global last; last = pos
    p = pos.reindex(r_oo.index).ffill().shift(1).fillna(0)
    return p * r_oo - p.diff().abs().fillna(p.abs()) * cost

class Log:
    """把每一次嘗試都記下來。考試段的成績不印、不存，只有 final.py 會算"""
    def __init__(s, fam, ann=252): s.fam, s.ann, s.rows, s.rets, s.pos = fam, ann, [], {}, {}
    def add(s, name, r):
        global last
        r = r.dropna(); s.rets[name] = r; s.pos[name] = last; last = None
        a = stats.split(r, s.ann); L, C = a['learn'], a['check']
        s.rows.append(dict(family=s.fam, name=name, learn_sr=L.get('sharpe'), learn_m=L.get('m_mean'), learn_mdd=L.get('mdd'), check_sr=C.get('sharpe'), check_m=C.get('m_mean'), check_mdd=C.get('mdd')))
    def save(s, show=True):
        d = pd.DataFrame(s.rows); d.to_csv(RES / f'{s.fam}.csv', index=False, float_format='%.4f')
        (DATA / 'rets').mkdir(exist_ok=True); pd.to_pickle(s.rets, DATA / 'rets' / f'{s.fam}.pkl')
        (DATA / 'pos').mkdir(exist_ok=True); pd.to_pickle(s.pos, DATA / 'pos' / f'{s.fam}.pkl')
        if show: print(d.drop(columns='family').round(3).to_string(index=False))
        return d

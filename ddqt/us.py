"""美股選股的記帳：月底收盤決定，隔天開盤換股，中間不動，讓比重自己漂。
股票中途沒有價格（被併購、下市）：當作用最後一個開盤價賣掉變現金。倒閉的會因此偏樂觀，所以一定要和「同一批股票全部平均買」比。"""
import numpy as np, pandas as pd
def hold(W, O, cost):
    """W：每個換股日收盤後決定的目標比重（列＝換股日）。回傳每天「開盤到隔天開盤」的報酬，和平均每次換掉的比例"""
    idx = O.index; P = O.ffill().to_numpy(); has = O.notna().to_numpy(); D = [idx.get_loc(t) for t in W.index]; w0 = W.reindex(columns=O.columns).fillna(0).to_numpy(); out = np.zeros(len(idx)); cur = np.zeros(P.shape[1]); tn = []
    for j, i in enumerate(D):
        a = i + 1; b = D[j + 1] + 1 if j + 1 < len(D) else len(idx) - 1
        if a >= len(idx) - 1: break
        w = np.where(has[a], w0[j], 0.); ch = np.abs(w - cur).sum(); tn.append(np.maximum(cur - w, 0).sum()); s = w > 0
        v = 1 - w.sum() + (P[a:b + 1, s] / P[a, s] * w[s]).sum(axis=1); r = v[1:] / v[:-1] - 1; r[0] = (1 - ch * cost) * (1 + r[0]) - 1; out[a:b] = r
        cur = np.zeros_like(w); cur[s] = P[b, s] / P[a, s] * w[s] / v[-1]; cur[~has[b]] = 0.   # 沒價格的已經變成現金
    return pd.Series(out, idx).iloc[D[0] + 1:-1], float(np.mean(tn[1:])) if len(tn) > 1 else np.nan
def top(X, n):
    """每一列排名最前面的 n 檔平均買；不到 n 檔時，每檔還是 1/n，剩下放現金"""
    return (X.rank(axis=1, ascending=False, method='first') <= n).astype(float) / n

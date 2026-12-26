"""績效統計。輸入都是「每日報酬」的 Series，索引是日期。"""
import numpy as np, pandas as pd
from math import erf, sqrt, log, e
LEARN, CHECK, EXAM = ('1990', '2022-12-31'), ('2023-01-01', '2024-12-31'), ('2025-01-01', '2026-12-31')
EULER = 0.5772156649

def sharpe(r, ann=252):
    r = r.dropna(); s = r.std()
    return float(r.mean() / s * sqrt(ann)) if len(r) > 20 and s > 0 else np.nan

def monthly(r): return (1 + r.dropna()).resample('ME').prod() - 1

def maxdd(r):
    c = (1 + r.dropna()).cumprod(); c = pd.concat([pd.Series([1.0]), c])
    return float((c / c.cummax() - 1).min())

def report(r, ann=252):
    r = r.dropna()
    if len(r) < 40: return {}
    m = monthly(r); g = float((1 + r).prod()); y = len(r) / ann
    return dict(cagr=(g ** (1 / y) - 1 if g > 0 else -1), vol=r.std() * sqrt(ann), sharpe=sharpe(r, ann), mdd=maxdd(r), m_mean=m.mean(), m_med=m.median(),
                m_ge10=(m >= .10).mean(), m_pos=(m > 0).mean(), m_worst=m.min(), months=len(m))

def split(r, ann=252): return {k: report(r.loc[a:b], ann) for k, (a, b) in dict(learn=LEARN, check=CHECK, exam=EXAM).items()}

def cdf(x): return .5 * (1 + erf(x / sqrt(2)))
def ppf(p):
    lo, hi = -10., 10.
    for _ in range(80):
        m = (lo + hi) / 2
        if cdf(m) < p: lo = m
        else: hi = m
    return lo

def dsr(r, trials_sr, ann=252):
    """Deflated Sharpe Ratio（Bailey 與 López de Prado, 2014）：扣掉「試很多次」和肥尾之後，夏普值真的大於 0 的機率。trials_sr 是每一次嘗試的年化夏普"""
    r = r.dropna(); n = len(r); sr = r.mean() / r.std(); k = max(2, len(trials_sr)); v = np.nanstd(np.array(trials_sr) / sqrt(ann))
    sr0 = v * ((1 - EULER) * ppf(1 - 1 / k) + EULER * ppf(1 - 1 / (k * e)))
    g3, g4 = r.skew(), r.kurt() + 3
    return cdf((sr - sr0) * sqrt(n - 1) / sqrt(max(1e-9, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)))

def boot(r, lev=1., years=3, n=4000, block=20, ruin=-.8, ann=252, seed=7):
    """區塊抽樣：把歷史切成 20 天一塊重新排列，看不同運氣下的結果"""
    x = r.dropna().to_numpy() * lev; rng = np.random.default_rng(seed); L = int(years * ann); k = L // block + 1
    i = (rng.integers(0, len(x) - block, (n, k))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :L]
    c = np.cumprod(np.maximum(1 + x[i], 0), 1); pk = np.maximum(np.maximum.accumulate(c, 1), 1); dd = (c / pk - 1).min(1); m = c[:, -1] ** (1 / (years * 12)) - 1
    return dict(m_med=float(np.median(m)), m_p10=float(np.quantile(m, .1)), p_ge10=float((m >= .10).mean()), p_loss=float((c[:, -1] < 1).mean()), dd_med=float(np.median(dd)), p_ruin=float((dd <= ruin).mean()))

def alpha(r, b, ann):   # 扣掉「大盤漲所以跟著漲」之後，每年還多賺多少，和 t 值（Newey-West 10 天）
    d = pd.concat([r, b], axis=1).dropna()
    if len(d) < 100: return np.nan, np.nan
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1]]); y = d.iloc[:, 0].to_numpy(); q = np.linalg.inv(X.T @ X); c = q @ X.T @ y; u = (y - X @ c)[:, None] * X; S = u.T @ u
    for l in range(1, 11): g = u[l:].T @ u[:-l]; S += (1 - l / 11) * (g + g.T)
    return c[0] * ann, c[0] / np.sqrt((q @ S @ q)[0, 0])

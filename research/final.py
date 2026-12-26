"""把每一組策略（同組所有參數取平均）照事先寫好的標準判定。加 --exam 才會打開考試段，而且只該打開一次。"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np, pandas as pd
from ddqt import engine, stats
EXAM = '--exam' in sys.argv; R = {p.stem: pd.read_pickle(p) for p in (engine.DATA / 'rets').glob('*.pkl')}
# 市場, 名稱, 檔案, 名字要包含, 名字不能包含, 一年幾天, 對照組(檔案, 名稱)
TXB, BT, ET, TWB = ('A_tx_trend', '買了放著'), ('D_perp_trend', 'BTCUSDT 買了放著'), ('D_perp_trend', 'ETHUSDT 買了放著'), ('H_tw_factor', '對照：全部平均買')
SLEEVES = [('台指期', '趨勢 只做多', 'A_tx_trend', ['只做多'], [], 252, TXB), ('台指期', '趨勢 多空', 'A_tx_trend', ['多空'], [], 252, TXB), ('台指期', '日夜盤', 'B_tx_session', [], [], 252, TXB),
  ('台指期', '反向狙擊小台散戶', 'C_tx_contrarian', ['散戶'], [], 252, TXB), ('台指期', '融資暴增反著做', 'C_tx_contrarian', ['融資'], [], 252, TXB),
  ('幣', 'BTC ETH 趨勢 只做多', 'D_perp_trend', ['BTC ETH', '只做多'], [], 365, BT), ('幣', 'BTC ETH 趨勢 多空', 'D_perp_trend', ['BTC ETH', '多空'], [], 365, BT), ('幣', '前20大 趨勢 只做多', 'D_perp_trend', ['前20大', '只做多'], [], 365, BT), ('幣', '前20大 趨勢 多空', 'D_perp_trend', ['前20大', '多空'], [], 365, BT),
  ('幣', '強弱排名 追強空弱', 'E_perp_rank', ['追強空弱'], [], 365, BT), ('幣', '強弱排名 買弱空強', 'E_perp_rank', ['買弱空強'], [], 365, BT), ('幣', '空高資金費買低資金費', 'E_perp_rank', ['空高資金費'], [], 365, BT), ('幣', '低波動減高波動', 'E_perp_rank', ['低波動'], [], 365, BT),
  ('幣套利', '資金費套利', 'F_funding', [], [], 365, BT), ('幣', '反向狙擊幣市散戶', 'G_perp_contrarian', ['散戶帳戶比'], [], 365, BT), ('幣', '跟著大戶', 'G_perp_contrarian', ['大戶持倉'], [], 365, BT), ('幣', '散戶減大戶反著做', 'G_perp_contrarian', ['散戶減大戶'], [], 365, BT)]
SLEEVES += [('台股', f'選股 {k}', 'H_tw_factor', [k], ['大盤'], 252, TWB) for k in ('動能12-1月', '動能6月', '動能3月', '離一年高點近', '低波動', '短期反轉', '動能÷波動', '量縮')] + [('台股', '選股 小市值', 'H2_tw_small', [], [], 252, TWB)]
SLEEVES += [('美股', f'{e} 均線或波動控制', 'I_us_lev', [e + ' '], ['買了放著'], 252, ('I_us_lev', f'{e} 買了放著')) for e in ('SPY', 'QQQ', 'TQQQ', 'UPRO', 'SOXL')] + [('台槓桿ETF', '正2 均線或波動控制', 'I_us_lev', ['00631L'], ['買了放著'], 252, ('I_us_lev', '00631L.TW 買了放著')), ('資產輪動', '八種 ETF 輪動', 'I_us_lev', ['資產輪動'], [], 252, ('I_us_lev', 'SPY 買了放著'))]
for m, f, a, b, g in (('台指期', 'K_bili_252', 252, TXB, '台指期'), ('幣', 'K_bili_365', 365, BT, 'BTC'), ('幣', 'K_bili_365', 365, ET, 'ETH')):
    SLEEVES += [(m, f'{g} {k}', f, [g, k], ['對照'], a, b) for k in ('Dual Thrust', '菲阿里四價', 'R-Breaker', 'RSRS', 'MACD', '雙均線', '布林下軌', '布林上軌', 'RSI', 'SuperTrend', '網格')]
def alpha(r, b, ann):   # 扣掉「大盤漲所以跟著漲」之後，每年還多賺多少，和 t 值（Newey-West 10 天）
    d = pd.concat([r, b], axis=1).dropna()
    if len(d) < 100: return np.nan, np.nan
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1]]); y = d.iloc[:, 0].to_numpy(); q = np.linalg.inv(X.T @ X); c = q @ X.T @ y; u = (y - X @ c)[:, None] * X; S = u.T @ u
    for l in range(1, 11): g = u[l:].T @ u[:-l]; S += (1 - l / 11) * (g + g.T)
    return c[0] * ann, c[0] / np.sqrt((q @ S @ q)[0, 0])
allsr = {}; rows = []; keep = {}; passed = {}
for mk, nm, f, inc, exc, ann, bench in SLEEVES:
    P = {k: v for k, v in R[f].items() if all(i in k for i in inc) and not any(e in k for e in exc) and '對照' not in k and k != '買了放著' and 'USDT 買了放著' not in k}
    D = pd.DataFrame(P); r = D.mean(axis=1); r = r.loc[D.dropna(how='all').index[0]:]; L, K = stats.split(r, ann)['learn'], stats.split(r, ann)['check']; b = R[bench[0]][bench[1]]
    pl, pk = ((D.loc[a:z].mean() > 0).mean() for a, z in (stats.LEARN, stats.CHECK)); ok = L.get('sharpe', -1) > .3 and K['sharpe'] > .5 and K['sharpe'] > L['sharpe'] / 2 and pl > .6 and pk > .6
    pre = r.loc[:stats.CHECK[1]]; al, t = alpha(pre, b, ann); srs = [stats.sharpe(D[c].loc[:stats.CHECK[1]], ann) for c in D]; allsr[(mk, nm)] = (srs, ann)
    x = dict(市場=mk, 策略=nm, 參數組數=len(P), 學習夏普=L.get('sharpe'), 驗證夏普=K['sharpe'], 學習每月=L.get('m_mean'), 驗證每月=K['m_mean'], 驗證最深跌=K['mdd'], 學習賺的參數=pl, 驗證賺的參數=pk, 贏過大盤每年=al, t值=t, 通過=ok); keep[(mk, nm)] = (r, ann, ok)
    if EXAM: X = stats.split(r, ann)['exam']; xb = stats.split(b, ann)['exam']; x |= dict(考試夏普=X['sharpe'], 考試每月=X['m_mean'], 考試最深跌=X['mdd'], 考試買了放著每月=xb['m_mean'], 考試買了放著夏普=xb['sharpe'])
    rows.append(x)
    if ok: passed.setdefault(mk, {})[nm] = [f, list(P)]
t = pd.DataFrame(rows); n = int(t.參數組數.sum()); t.to_csv(engine.RES / ('final_exam.csv' if EXAM else 'final_before_exam.csv'), index=False, float_format='%.4f'); pd.to_pickle(keep, engine.DATA / 'sleeves.pkl')
(engine.RES / '通過名單.json').write_text(json.dumps(passed, ensure_ascii=False, indent=1))
pd.set_option('display.unicode.east_asian_width', True); print('總共試了', n, '組參數；通過', int(t.通過.sum()), '組策略 /', len(t)); print((t[t.通過] if EXAM else t.sort_values(['通過', '驗證夏普'], ascending=False)).drop(columns=['學習賺的參數', '驗證賺的參數']).round(3).to_string(index=False))

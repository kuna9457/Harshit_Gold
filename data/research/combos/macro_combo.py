"""S2 / S5 / S6 combined with the daily macro score and with each other. Rules were fixed before looking at results.
Macro score = last finished day before the signal's IST date. usage: macro_combo.py proxy|mcx"""
import sys, json, warnings; sys.path[:0] = [".", "data/research/strategies15"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import strategies15 as S, mcx_live as ml, mcx_session as MS
from gold_bot.config import DEFAULT_PARAMS
import five_year as FY
which = sys.argv[1]
ml._fetch(False); gold, raw = ml._DATA["gold"], ml._DATA["raw"]
def score(name):
    p = dict(DEFAULT_PARAMS)
    if name: d = json.load(open(f"data/saved_settings/{name}.json", encoding="utf-8")); p.update(d.get("params", d))
    return ml.signal_frame(gold, raw, p)["score"].dropna()
b = FY.proxy()[0] if which == "proxy" else S.load_mcx("GOLDM")
if which == "proxy": b = b[b.index >= b.index[-1] - pd.DateOffset(years=5, days=60)]
p = dict(S.DEFAULTS); f = S.features(b, p, "mcx"); costs = S.mcx_costs()
rolls = S.roll_points("GOLDM") if which == "mcx" else None
day = (f.index + MS.IST).normalize() - pd.Timedelta(days=1)
def on(s): return s.reindex(s.index.union(day.unique())).sort_index().ffill().reindex(day).to_numpy()
mac = on(score(None)); mac2 = on(score("GOLDM C (search best)"))
sig = f[[f"sig_{s}" for s in S.STRATEGIES]].fillna(0)
votesL = sum((sig[c] > 0).rolling(4, min_periods=1).max() for c in sig).to_numpy(); votesS = sum((sig[c] < 0).rolling(4, min_periods=1).max() for c in sig).to_numpy()
hr = (f.index + MS.IST).hour.to_numpy() 
base = S.filters
V = {"15m only (now)": lambda L, T: (L, T),
     "+ macro same direction": lambda L, T: (L & (mac > 0), T & (mac < 0)),
     "+ macro strong (0.2+)": lambda L, T: (L & (mac > .2), T & (mac < -.2)),
     "+ macro not strongly against": lambda L, T: (L & (mac > -.2), T & (mac < .2)),
     "+ macro 'C best' same direction*": lambda L, T: (L & (mac2 > 0), T & (mac2 < 0)),
     "+ 2 of 3 strategies agree": lambda L, T: (L & (votesL >= 2), T & (votesS >= 2)),
     "+ macro same + 2 of 3 agree": lambda L, T: (L & (mac > 0) & (votesL >= 2), T & (mac < 0) & (votesS >= 2)),
     "+ macro same, longs only": lambda L, T: (L & (mac > 0), T & False),
     "macro replaces 4h/1h/daily trend": lambda L, T: ((mac > .2), (mac < -.2))}
allt, out = [], []
for name, g in V.items():
    S.filters = lambda F, P, g=g: g(*base(F, P))
    for tp in (0, 1):
        for s in S.STRATEGIES:
            t = S.simulate(f, s, dict(p, s15_tp_r=tp), "mcx", units=10.0, costs=costs, roll_last=rolls)
            allt.append(t[t.exit_reason != "End of data"].assign(variant=name, tp=tp))
T = pd.concat(allt); T = T[T.signal_time >= (b.index[-1] - pd.DateOffset(years=5) if which == "proxy" else b.index[0])]
span = (b.index[-1] - T.signal_time.min()).days * 5 / 7
def row(t, d):
    if len(t) < 5: return dict(trades=len(t))
    r = FY.row(t); return dict(trades=len(t), per_day=len(t) / d, win=r["win_pct"], net=r["net_profit"], per_trade=t.net_pnl.mean(), pf=r["profit_factor"], maxdd=r["max_dd_rs"], streak=r["max_losing_streak"])
for (tp, v), t in T.groupby(["tp", "variant"], sort=False):
    r = dict(variant=v, tp="1R" if tp else "trail", **row(t, span))
    if which == "proxy":
        for lab, k in (("22-24", t.exit_time.dt.year <= 2024), ("25-26", t.exit_time.dt.year >= 2025)): r["pf " + lab] = S.pf(t[k].net_pnl); r["net " + lab] = t[k].net_pnl.sum()
    for s in S.STRATEGIES: r["pf " + s] = S.pf(t[t.strategy == s].net_pnl)
    out.append(r)
o = pd.DataFrame(out); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(which, b.index[0], b.index[-1], "macro days", score(None).index[[0, -1]].tolist(), "nan", np.isnan(mac).mean().round(3)); print(o.round(2).to_string(index=False))
o.to_csv(f"data/research/combos/macro_{which}.csv", index=False); T.to_pickle(f"data/research/combos/trades_{which}.pkl")

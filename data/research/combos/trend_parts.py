"""Each part of the 15m trend filter switched off, and faster replacements. usage: trend_parts.py proxy|mcx"""
import sys, warnings; sys.path[:0] = [".", "data/research/strategies15"]; warnings.filterwarnings("ignore")
import pandas as pd
from gold_bot import strategies15 as S
import five_year as FY
which = sys.argv[1]; b = FY.proxy()[0] if which == "proxy" else S.load_mcx("GOLDM")
end = b.index[-1]; start = end - pd.DateOffset(years=5) if which == "proxy" else b.index[0]
f = S.features(b, {}, "mcx"); c = S.mcx_costs(); rolls = S.roll_points("GOLDM") if which == "mcx" else None
K = dict(h4="s15_tf_h4", h1="s15_tf_h1", ext="s15_tf_ext", m15="s15_tf_m15", d1="s15_short_needs_daily")
V = {"All on (now)": "h4 h1 ext d1", "No 4h": "h1 ext d1", "No 1h": "h4 ext d1", "No stretch": "h4 h1 d1", "No daily": "h4 h1 ext", "No stretch, no daily": "h4 h1", "Only 4h": "h4", "Only 1h": "h1", "Only 1h + 15m": "h1 m15", "Only 15m": "m15", "4h + 15m": "h4 m15", "All on + 15m": "h4 h1 ext d1 m15", "No trend filter": ""}
days = (end - start).days * 5 / 7
def one(name):
    on = V[name]
    p = {**S.DEFAULTS, **{k: a in on.split() for a, k in K.items()}}
    T = pd.concat([S.simulate(f, s, p, "mcx", units=10.0, costs=c, roll_last=rolls) for s in S.STRATEGIES]); T = T[(T.signal_time >= start) & (T.exit_reason != "End of data")]
    r = FY.row(T); d = dict(filter=name, trades=len(T), per_day=len(T) / days, win=r["win_pct"], net=r["net_profit"], per_trade=T.net_pnl.mean(), pf=r["profit_factor"], maxdd=r["max_dd_rs"])
    if which == "proxy": d["pf 21-24"], d["pf 25-26"] = (S.pf(T[k].net_pnl) for k in (T.exit_time.dt.year <= 2024, T.exit_time.dt.year >= 2025))
    else: d["pf Jun-Sep"], d["pf Oct-Dec"] = (S.pf(T[k].net_pnl) for k in (T.exit_time.dt.month <= 9, T.exit_time.dt.month >= 10)); d["Dec 28+"] = T[T.signal_time >= "2026-12-28"].net_pnl.sum(); d["n 28+"] = int((T.signal_time >= "2026-12-28").sum())
    for s in S.STRATEGIES: d["pf " + s] = S.pf(T[T.strategy == s].net_pnl)
    return d
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex: rows = list(ex.map(one, V))
    o = pd.DataFrame(rows); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); print(which, start, end); print(o.round(2).to_string(index=False)); o.to_csv(f"data/research/combos/trend_{which}.csv", index=False)

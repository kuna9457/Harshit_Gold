"""Is the macro filter luck? (same trades, macro score shifted in time) and: book 1 of 2 lots at 1R, trail the other."""
import sys, warnings; sys.path[:0] = [".", "data/research/strategies15"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import strategies15 as S, mcx_live as ml, mcx_session as MS
from gold_bot.config import DEFAULT_PARAMS
import five_year as FY
which = sys.argv[1]; T = pd.read_pickle(f"data/research/combos/trades_{which}.pkl"); T = T[T.tp == 0]
ml._fetch(False); sc = ml.signal_frame(ml._DATA["gold"], ml._DATA["raw"], dict(DEFAULT_PARAMS))["score"].dropna()
B = T[T.variant == "15m only (now)"].copy(); q = np.where(B.side == "Long", 1, -1)
pos = sc.index.searchsorted((B.signal_time + MS.IST).dt.normalize()) - 1; net = B.net_pnl.to_numpy(); v = sc.to_numpy()
def avg(sh): k = q * v[(pos - sh)] > 0; return net[k].mean(), S.pf(net[k])
real = avg(0); sh = [avg(s) for s in range(20, 1200, 5)]
print(which, "same-direction avg/trade", round(real[0]), "PF", round(real[1], 2), "| opposite avg", round(net[q * v[pos] <= 0].mean()), "n", int((q * v[pos] <= 0).sum()), "| shifted scores as good or better:", round(100 * np.mean([x[0] >= real[0] for x in sh]), 1), "%")
b = FY.proxy()[0] if which == "proxy" else S.load_mcx("GOLDM"); H, L, O = b.High.to_numpy(), b.Low.to_numpy(), b.Open.to_numpy(); c = S.mcx_costs()
def half(t):
    out = []
    for r in t.itertuples():
        s = 1 if r.side == "Long" else -1; i = b.index.searchsorted(r.entry_time); j = min(i + r.bars, len(b)); tg = r.entry + s * r.stop_dist; st = r.entry - s * r.stop_dist
        hit = np.flatnonzero(H[i:j] >= tg) if s > 0 else np.flatnonzero(L[i:j] <= tg); x = None
        if len(hit):
            k = hit[0]; same = (L[i + k] <= st) if s > 0 else (H[i + k] >= st)
            if not (same and r.exit_reason == "Stop"): x = tg
        out.append(S._rupees(s, r.entry, x if x else r.exit, 10.0, c)["net_pnl"])
    return t.net_pnl.to_numpy() + np.array(out), np.array(out)
rows = []
for name in ("15m only (now)", "+ macro same direction", "+ macro same + 2 of 3 agree"):
    t = T[T.variant == name]; two, _ = half(t)
    for lab, n, lots in (("trail all", t.net_pnl.to_numpy() * 2, 2), ("half at 1R, rest trail", two, 2)):
        x = t.assign(net_pnl=n, gross_pnl=0, charges=0, spread_slip=0); r = FY.row(x); d = dict(variant=name, exit=lab, trades=len(t), win=r["win_pct"], net_2lots=r["net_profit"], per_trade=n.mean(), pf=r["profit_factor"], maxdd=r["max_dd_rs"], streak=r["max_losing_streak"], avg_win=n[n > 0].mean(), avg_loss=n[n <= 0].mean())
        for y, g in x.groupby(x.exit_time.dt.year if which == "proxy" else x.exit_time.dt.strftime("%m")): d[str(y)] = g.net_pnl.sum() / 1000
        rows.append(d)
pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40); o = pd.DataFrame(rows); print(o.round(2).to_string(index=False)); o.to_csv(f"data/research/combos/half_{which}.csv", index=False)
x = T[T.variant == "+ macro same direction"]; print(x.groupby(["strategy", "side"]).net_pnl.agg(["size", "mean", "sum", S.pf]).round(2).to_string()); print("latest score", sc.tail(3).round(3).to_dict())

"""Would the order-flow state just before entry have improved the 15m strategies? Backtest trades inside the recorded days."""
import sys, warnings, json
from pathlib import Path
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import depth, strategies15 as S, tickstore, upstox
b = upstox.klines(upstox.PREFIX + "GOLDM", update=True); b = b[b.Volume > 0]
tr = S.run("GOLDM", bars=b)["trades"]; tr = tr[tr.exit_reason != "End of data"].copy()
tr["ist"] = pd.to_datetime(tr.entry_time) + upstox.IST
O = {w: pd.concat([depth.windows(depth.updates(tickstore.load(*x)), w) for x in tickstore.days() if x[0] != "2026-12-12"]) for w in (60, 300)}
def tag(t):
    r = {}
    m = O[60][(O[60].index < t) & (O[60].index >= t - pd.Timedelta("15min"))]; f = O[300][(O[300].index < t) & (O[300].index >= t - pd.Timedelta("15min"))]
    if len(m) < 10: return pd.Series(dtype=float)
    return pd.Series(dict(vac=(m.state == "VACUUM").sum() + (f.state == "VACUUM").sum(), absorb=(m.state == "ABSORPTION").sum() + (f.state == "ABSORPTION").sum(), delta=m.delta.sum(), ofi=m.ofi.sum(), lam=m.lam.iloc[-1]))
T = tr.join(tr.ist.apply(tag)).dropna(subset=["delta"]); s = np.where(T.side.astype(str).str.lower().str.startswith("l") | (T.side.astype(str) == "1"), 1, -1)
col = next(c for c in ("net_pnl", "pnl") if c in T); print("bars to", b.index[-1], "trades in recorded days", len(T), "entry clusters", T.ist.nunique())
def show(n, k): print(f"{n:42s} n={k.sum():3d} net={T[col][k].sum():9.0f} avg={T[col][k].mean():8.0f} win%={100*(T[col][k]>0).mean():.0f}"); return dict(rule=n, trades=int(k.sum()), net=float(T[col][k].sum()))
out = [show("All trades", np.ones(len(T), bool)), show("Vacuum in the 15 min before", (T.vac > 0).to_numpy()), show("No vacuum", (T.vac == 0).to_numpy()), show("Absorption before", (T.absorb > 0).to_numpy()),
 show("No absorption", (T.absorb == 0).to_numpy()), show("Delta agrees with trade", (T.delta * s > 0).to_numpy()), show("Delta disagrees", (T.delta * s <= 0).to_numpy()), show("OFI agrees", (T.ofi * s > 0).to_numpy()), show("OFI disagrees", (T.ofi * s <= 0).to_numpy())]
f = Path("data/research/market_depth/filter_15m.json"); f.write_text(json.dumps(out, indent=1))

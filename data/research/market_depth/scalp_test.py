"""Scalp test on recorded GOLDM ticks: enter at ask / bid after a 1-minute signal, exit on stop, target or time.
Charges 27 points a round trip (about Rs 270 on 1 lot, from the paper trades); the spread is paid through the fills."""
import sys, warnings; sys.path.insert(0, "."); warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
CHARGES = 27.0
EXITS = [(60, 90, 300), (60, 120, 900), (100, 200, 1800), (100, 300, 3600)]  # stop, target, seconds

def signals(w):
    big = lambda s, q=.9: s.abs() >= s.abs().shift().rolling(120, min_periods=30).quantile(q)
    d, o, m = np.sign(w.delta), np.sign(w.ofi), np.sign(w.move)
    vac, ab = w.state.eq("VACUUM"), w.state.eq("ABSORPTION")
    tight = w.spread <= w.spread.shift().rolling(120, min_periods=30).median()
    trend = np.sign(w.mid - w.mid.rolling(60, min_periods=30).mean())
    return {
        "OFI strong: follow": o.where(big(w.ofi), 0),
        "OFI + delta + price agree: follow": o.where(big(w.ofi) & (o == d) & (o == m) & tight, 0),
        "OFI + delta agree, with 1h trend": o.where(big(w.ofi) & (o == d) & (o == trend) & tight, 0),
        "Vacuum: fade at once": (-m).where(vac, 0),
        "Vacuum, then OFI turns: fade": o.where(vac.shift(fill_value=False) & (o == -m.shift()), 0),
        "Vacuum, OFI + delta turn, tight spread": o.where(vac.shift(fill_value=False) & (o == -m.shift()) & (d == o) & tight, 0),
        "Absorption: against aggressor": (-d).where(ab, 0),
        "Absorption, then OFI turns": o.where(ab.shift(fill_value=False) & (o == -d.shift()), 0)}

def one(x):
    from gold_bot import depth, tickstore
    f = tickstore.load(*x).sort_values("recv_ms"); f = f[(f.bid > 0) & (f.ask > f.bid)]
    w = depth.windows(depth.updates(f), 60)
    t, b, a = f.recv_ms.to_numpy() / 1000, f.bid.to_numpy(), f.ask.to_numpy()
    ends = (w.index.as_unit("ns").asi8 / 1e9) - 19800 + 60
    out = []
    for name, s in signals(w).items():
        s = s.fillna(0).to_numpy()
        for stop, tgt, hold in EXITS:
            free = 0
            for k in np.flatnonzero(s):
                if ends[k] < free: continue
                i = np.searchsorted(t, ends[k] + 1)            # one second to react
                if i >= len(t) or t[i] - ends[k] > 30: continue
                j = min(np.searchsorted(t, t[i] + hold), len(t) - 1)
                if j <= i: continue
                p = b[i+1:j+1] - a[i] if s[k] > 0 else b[i] - a[i+1:j+1]
                hit = np.flatnonzero((p <= -stop) | (p >= tgt)); e = hit[0] if len(hit) else len(p) - 1
                pts = min(p[e], tgt)                           # a stop fills where the book is, a target at its limit
                out.append((x[0], name, f"{stop}/{tgt}/{hold//60}m", pts, pts - CHARGES)); free = t[i + 1 + e]
    return out

if __name__ == "__main__":
    from gold_bot import tickstore
    days = [d for d in tickstore.days() if d[1].startswith("GOLDM")]
    with ProcessPoolExecutor(4) as ex: r = pd.DataFrame(sum(ex.map(one, days), []), columns=["day", "signal", "exit", "gross", "net"])
    g = r.groupby(["signal", "exit"])
    o = g.agg(trades=("net", "size"), win=("net", lambda s: 100 * (s > 0).mean()), gross=("gross", "mean"), net=("net", "mean"), sd=("net", "std"), total=("net", "sum"))
    o["days_up"] = r.groupby(["signal", "exit", "day"]).net.sum().gt(0).groupby(level=[0, 1]).sum()
    o["t"] = o.net / (o.sd / o.trades ** .5)
    print(len(days), "days", days[0][0], days[-1][0]); print(o.drop(columns="sd").round(1).to_string())
    o.round(2).reset_index().to_csv("data/research/market_depth/scalp_test.csv", index=False)

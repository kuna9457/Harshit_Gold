"""Does order flow help? Every signal is taken at the END of its window at the mid price and measured 5s..5min later.
Direction rules are fixed in advance (from the Market Movement document), thresholds use only earlier windows.
t is over daily averages, so one busy day cannot make a result look certain.   python data/research/market_depth/funnel.py"""
import json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import depth, tickstore
OUT = Path("data/research/market_depth"); HOR = [5, 30, 60, 300]
COST = 60  # points per round trip: about Rs 600 on 1 lot GOLDM (spread, slippage and charges)
NAMES = dict(vacuum="Vacuum: trade against the move", absorption="Absorption: trade against the aggressor",
             ofi="Strong OFI: trade with it", delta="Strong delta: trade with it", imb="Strong book imbalance: trade with it")

def one(x):
    d = tickstore.load(*x)
    if len(d) < 5000: return None
    u = depth.updates(d); t, m = u.recv_ms.to_numpy(), u.mid.to_numpy(); ev, desc = [], None
    for w in depth.WINDOWS:
        o = depth.windows(u, w)
        end = np.searchsorted(t, (o.index.asi8 // (10**6 if o.index.unit == "ns" else 1)) - depth.IST_MS + w * 1000 - 1, "right") - 1
        fwd = {}
        for h in HOR:
            j = np.searchsorted(t, t[end] + h * 1000, "right") - 1
            fwd[h] = np.where(t[-1] >= t[end] + h * 1000, m[j] - m[end], np.nan)
        strong = lambda s: (s.abs() >= s.abs().shift().rolling(120, min_periods=30).quantile(.9)) & (s != 0)
        sig = dict(vacuum=(o.state == "VACUUM", -np.sign(o.move)), absorption=((o.state == "ABSORPTION") & (o.delta != 0), -np.sign(o.delta)),
                   ofi=(strong(o.ofi), np.sign(o.ofi)), delta=(strong(o.delta), np.sign(o.delta)), imb=(strong(o.imb), np.sign(o.imb)))
        warm = np.arange(len(o)) >= 30
        for k, (on, side) in sig.items():
            for h in HOR:
                r = np.asarray(side) * fwd[h]; a = np.asarray(on) & warm & np.isfinite(r); b = warm & (np.asarray(side) != 0) & np.isfinite(r) & ~a
                ev.append(dict(day=x[0], window=w, signal=k, h=h, n=a.sum(), s=r[a].sum(), win=(r[a] > 0).sum(), dec=(r[a] != 0).sum(), base=r[b].mean()))
        if w == 60:
            o["hour"] = o.index.hour; o["day"] = x[0]; desc = o
    return ev, desc

if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex: res = [r for r in ex.map(one, tickstore.days()) if r]
    e = pd.DataFrame([y for r in res for y in r[0]]); o = pd.concat([r[1] for r in res]); rows = []
    for (w, k, h), g in e.groupby(["window", "signal", "h"]):
        g = g[g.n > 0]; dm = g.s / g.n; ex_ = dm - g.base; se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        rows.append(dict(signal=NAMES[k], window=depth.WINDOWS[w], after_seconds=h, events=int(g.n.sum()), days=len(g), avg_points=g.s.sum() / g.n.sum(),
                         win_pct=100 * g.win.sum() / max(g.dec.sum(), 1), ordinary_points=g.base.mean(), t=dm.mean() / se(dm), t_vs_ordinary=ex_.mean() / se(ex_),
                         days_positive=int((dm > 0).sum()), after_cost=g.s.sum() / g.n.sum() - COST))
    R = pd.DataFrame(rows).sort_values("avg_points", ascending=False)
    hr = o.groupby("hour").agg(spread=("spread", "mean"), volume=("volume", "mean"), lam=("lam", "median"), avg_move=("move", lambda v: v.abs().mean()),
                               vacuum=("state", lambda v: (v == "VACUUM").sum()), absorption=("state", lambda v: (v == "ABSORPTION").sum())).reset_index()
    fit = {k: round(float(o.move.corr(o[k]) ** 2), 3) for k in ("delta", "ofi", "imb")}
    days = sorted(e.day.unique())
    json.dump(dict(first=days[0], last=days[-1], days=len(days), cost_points=COST, same_minute_r2=fit, tests=len(R),
                   results=R.round(3).to_dict("records"), hours=hr.round(3).to_dict("records")), open(OUT / "summary.json", "w"), indent=1)
    with pd.ExcelWriter(OUT / "order_flow_funnel.xlsx") as x:
        R.round(3).to_excel(x, sheet_name="Signals", index=False); hr.round(3).to_excel(x, sheet_name="By hour", index=False); e.to_excel(x, sheet_name="By day", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 20, "display.max_colwidth", 42)
    print(len(days), "days", fit); print(R.round(2).to_string(index=False)); print(hr.round(2).to_string(index=False))

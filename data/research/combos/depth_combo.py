"""Where market depth can help 15m entries: (1) better fill by waiting, (2) skipping bad entries. Recorded GOLDM ticks."""
import sys, warnings; sys.path.insert(0, "."); warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
def one(x):
    from gold_bot import depth, tickstore, strategies15 as S
    b = S.load_mcx("GOLDM"); f = S.features(b, dict(S.DEFAULTS), "mcx"); lo, so = S.filters(f, dict(S.DEFAULTS))
    d = tickstore.load(*x).sort_values("recv_ms"); d = d[(d.bid > 0) & (d.ask > d.bid)]
    w = depth.windows(depth.updates(d), 60); t = d.recv_ms.to_numpy() / 1000; bid, ask = d.bid.to_numpy(), d.ask.to_numpy(); mid = (bid + ask) / 2; sp = ask - bid
    we = w.index.as_unit("ns").asi8 / 1e9 - 19800 + 60
    f = f.assign(lo=lo, so=so); f = f[(f.index >= pd.Timestamp(t[0], unit="s")) & (f.index < pd.Timestamp(t[-1], unit="s"))]; out = []
    for ts, r in f.iterrows():
        c = ts.timestamp() + 900; i = np.searchsorted(t, c)
        if i >= len(t) or t[i] - c > 30 or i < 300: continue
        k = np.searchsorted(we, c, "right"); m = w.iloc[max(0, k - 15):k]; last5 = m.tail(5)
        if len(m) < 10: continue
        norm = np.median(sp[max(0, i - 3600):i])
        for s in S.STRATEGIES:
            g = r[f"sig_{s}"]
            if not g > 0 and not g < 0: continue
            q = 1 if g > 0 else -1; mk = ask if q > 0 else bid; own = bid if q > 0 else ask
            e2 = np.searchsorted(t, c + 120); now = mk[i]; row = dict(day=x[0], time=ts, strategy=s, side=q, allowed=bool(r.lo if q > 0 else r.so), spread=sp[i], normal=norm)
            z = np.flatnonzero(sp[i:e2] <= norm * .6); row["wait_spread"] = q * (now - (mk[i + z[0]] if len(z) else mk[min(e2, len(t) - 1)])); row["got_tight"] = len(z) > 0
            for secs in (60, 120):                      # rest a limit at the best own price, then take the market
                e = np.searchsorted(t, c + secs); z = np.flatnonzero((mk[i:e] <= own[i]) if q > 0 else (mk[i:e] >= own[i]))
                row[f"limit_{secs}"] = q * (now - (own[i] if len(z) else mk[min(e, len(t) - 1)])); row[f"fill_{secs}"] = len(z) > 0
            for h in (30, 60, 120):
                j = np.searchsorted(t, c + h * 60); row[f"m{h}"] = q * (mid[j] - mid[i]) if j < len(t) else np.nan
            row.update(vac_with=bool(((last5.state == "VACUUM") & (np.sign(last5.move) == q)).any()), vac_against=bool(((last5.state == "VACUUM") & (np.sign(last5.move) == -q)).any()),
                       absorb=bool((last5.state == "ABSORPTION").any()), delta=q * last5.delta.sum(), ofi=q * last5.ofi.sum(), lam_high=bool(m.lam.iloc[-1] > w.lam.iloc[:k].median()))
            out.append(row)
    return out
if __name__ == "__main__":
    from gold_bot import tickstore
    with ProcessPoolExecutor(4) as ex: r = pd.DataFrame(sum(ex.map(one, tickstore.days()), []))
    r.to_csv("data/research/combos/depth_signals.csv", index=False)
    u = r.drop_duplicates(["time", "side"]); print("signals", len(r), "unique entries", len(u), "days", u.day.nunique(), "allowed by trend", int(u.allowed.sum()))
    print("spread at entry", u.spread.mean().round(1), "normal", u.normal.mean().round(1))
    se = lambda v: v.std() / len(v) ** .5
    for k in ("wait_spread", "limit_60", "limit_120"): print(f"{k:12s} saves {u[k].mean():6.1f} pts (+-{2*se(u[k]):.1f}) median {u[k].median():.1f}", "filled", u[{'wait_spread':'got_tight','limit_60':'fill_60','limit_120':'fill_120'}[k]].mean().round(2))
    for lab, g in (("ALL signals", u), ("ALLOWED by trend filter", u[u.allowed])):
        print(lab)
        C = {"all": g.side != 0, "vacuum same way before": g.vac_with, "no vacuum same way": ~g.vac_with, "vacuum against before": g.vac_against, "absorption before": g.absorb, "delta agrees": g.delta > 0, "delta against": g.delta < 0,
             "OFI agrees": g.ofi > 0, "OFI against": g.ofi < 0, "lambda high": g.lam_high, "lambda low": ~g.lam_high, "spread <= normal": g.spread <= g.normal, "spread > normal": g.spread > g.normal}
        for n, k in C.items():
            v = g[k]; print(f"  {n:24s} n={len(v):4d} " + " ".join(f"{h}m {v[f'm{h}'].mean():7.1f} (+-{2*se(v[f'm{h}'].dropna()):.0f}, right {100*(v[f'm{h}']>0).mean():.0f}%)" for h in (30, 60, 120)))

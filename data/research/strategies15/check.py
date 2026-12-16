"""Reproduce the research numbers for S2 / S5 / S6 (UTC alignment, 4 bps round trip in R, one strategy at a time).
Run: python data/research/strategies15/check.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gold_bot import strategies15 as S  # noqa: E402

EXPECT = {"S2": (3.5, 433, 1.19, 353, 1.23), "S5": (4.8, 600, 1.14, 470, 1.17), "S6": (5.0, 623, 1.12, 481, 1.26)}
EXPECT_GOLDM = {"S2": (75, 1.30), "S5": (96, 1.39), "S6": (93, 1.38)}
P = {"s15_allow_short": True, "s15_short_needs_daily": True}


def load(path):
    b = pd.read_csv(path, index_col=0, parse_dates=True)
    return b[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def check(verbose=True):
    rows, ok = [], True
    x = load(ROOT / "data" / "mt5" / "XAUUSD_15m.csv")
    f = S.features(x, P, "utc")
    weeks = (pd.Timestamp("2026-11-20") - pd.Timestamp("2022-08-11")).days / 7
    for s, (tpw, n1, pf1, n2, pf2) in EXPECT.items():
        t = S.simulate(f, s, P, "utc", cost_bps=4.0)
        t = t[(t.signal_time >= "2022-08-11") & (t.signal_time < "2026-11-21")]
        a, b = t[t.signal_time < "2025-01-01"], t[t.signal_time >= "2025-01-01"]
        got = (len(t) / weeks, len(a), S.pf(a.R), len(b), S.pf(b.R))
        exp = (tpw, n1, pf1, n2, pf2)
        dev = max(abs(g - e) / e for g, e in zip(got, exp))
        ok &= dev <= 0.05
        rows.append(dict(data="MT5 XAUUSD", strategy=s, **{k: round(v, 2) for k, v in zip(
            ["trades/wk", "22-24 trades", "22-24 PF", "25-26 trades", "25-26 PF"], got)}, expected=exp, max_dev_pct=round(dev * 100, 1)))
    g = load(ROOT / "data" / "upstox" / "contracts" / "GOLDM_FUT_04_DEC_26.csv")
    fg = S.features(g, P, "utc")
    for s, (n, pfx) in EXPECT_GOLDM.items():
        t = S.simulate(fg, s, P, "utc", cost_bps=4.0)
        got = (len(t), S.pf(t.R))
        dev = max(abs(a - e) / e for a, e in zip(got, (n, pfx)))
        ok &= dev <= 0.05
        rows.append(dict(data="GOLDM Dec-26", strategy=s, **{"25-26 trades": got[0], "25-26 PF": round(got[1], 2)},
                         expected=(n, pfx), max_dev_pct=round(dev * 100, 1)))
    out = pd.DataFrame(rows)
    if verbose:
        print(out.to_string(index=False))
        print("MATCH" if ok else "MISMATCH (more than 5% somewhere)")
    return ok, out


if __name__ == "__main__":
    check()

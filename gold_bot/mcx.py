"""Gold MCX from XAUUSD: rupee-converted gold for long backtests (Upstox only has about a year of real MCX history).

    MCX price (Rs per 10 g) ~= XAUUSD (USD per oz) x USDINR x 10 / 31.1035 x (1 + import duty) x (1 + local premium)

- Daily: COMEX gold (GC=F) x USDINR=X, from Dec 2003 (when the USDINR history starts). Same-day close conversion.
- 15m: any cached intraday XAUUSD (MT5 broker XAUUSD, or Binance PAXGUSDT) x the PREVIOUS day's USDINR close
  (no look-ahead), kept to MCX hours (09:00 to 23:30 IST, Monday to Friday).
- The import duty changes over time (table below); the local premium / discount is not in the data, so it is one number
  you can set, or estimate from real Upstox MCX prices with calibrate().
Saved under data/mcx/ so later tests use the same series.
"""
import os
import threading
import time
import pandas as pd

from .data import ROOT

STORE = ROOT / "data" / "mcx"
STORE.mkdir(parents=True, exist_ok=True)
GRAMS_PER_OZ = 31.1034768
DAILY_FILE = STORE / "gold_inr_daily.csv"

# Effective customs duty on gold imports (basic duty + cess), % of value. Approximate history; edit if you have better data.
# Before 2012 the duty was a fixed rupee amount per 10 g, roughly 1% to 2% of the price.
DUTY = [
    ("2000-01-01", 2.0),
    ("2012-01-17", 2.0),
    ("2012-03-17", 4.0),
    ("2013-01-21", 6.0),
    ("2013-06-05", 8.0),
    ("2013-08-13", 10.0),
    ("2019-07-05", 12.5),
    ("2021-02-02", 10.75),
    ("2022-07-01", 15.0),
    ("2024-07-23", 6.0),
    ("2026-05-13", 15.0),
]


def duty_on(index):
    """Import duty in % for each timestamp."""
    s = pd.Series([d for _, d in DUTY], index=pd.to_datetime([t for t, _ in DUTY]))
    s = s[~s.index.duplicated(keep='last')]
    return s.reindex(s.index.union(index.unique())).ffill().reindex(index).fillna(DUTY[0][1])


def factor(index, usdinr, premium_pct=0.0, lag_days=0):
    """Multiplier from USD per oz to Rs per 10 g at each timestamp."""
    fx = usdinr.dropna().sort_index()
    if lag_days:
        fx = fx.shift(lag_days)
    day = index.normalize()
    fx = fx[~fx.index.duplicated(keep='last')]
    fx_d = fx.reindex(fx.index.union(day.unique())).ffill().reindex(day).to_numpy()
    duty = duty_on(index).to_numpy()
    return pd.Series(fx_d * 10 / GRAMS_PER_OZ * (1 + duty / 100) * (1 + premium_pct / 100), index=index)


def build_daily(gold_usd, usdinr, premium_pct=0.0, save=True):
    """Daily OHLCV in Rs per 10 g from GC=F and USDINR. Volume stays the COMEX volume (used only as a relative signal)."""
    f = factor(gold_usd.index, usdinr, premium_pct)
    out = gold_usd[["Open", "High", "Low", "Close"]].mul(f, axis=0)
    out["Volume"] = gold_usd["Volume"]
    out["usd_close"] = gold_usd["Close"]
    out["usdinr"] = factor(gold_usd.index, usdinr) / (10 / GRAMS_PER_OZ) / (1 + duty_on(gold_usd.index) / 100)
    out["duty_pct"] = duty_on(gold_usd.index)
    out = out.dropna(subset=["Close"])
    if save:
        _save_csv(out, DAILY_FILE)
    return out


def load_daily():
    if not DAILY_FILE.exists():
        return None
    d = pd.read_csv(DAILY_FILE, index_col=0)
    d.index = pd.to_datetime(d.index, format="%Y-%m-%d", errors="coerce")
    d = d[d.index.notna()]  # a damaged line is skipped; the next build rewrites the file
    return d[~d.index.duplicated(keep="last")].sort_index().apply(pd.to_numeric, errors="coerce")


def _save_csv(df, path):
    """Writes beside the file and swaps it in, so two writers or a reader never see half a file."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    df.to_csv(tmp)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: someone is reading the old file right now
            time.sleep(0.1)
    tmp.unlink(missing_ok=True)


def mcx_hours(df):
    """Keep bars inside MCX trading hours: 09:00 to 23:30 IST (03:30 to 18:00 UTC), Monday to Friday."""
    ist = df.index + pd.Timedelta(hours=5, minutes=30)
    mins = ist.hour * 60 + ist.minute
    return df[(ist.dayofweek < 5) & (mins >= 9 * 60) & (mins < 23 * 60 + 30)]


def intraday_file(source):
    return STORE / f"gold_inr_15m_{source.replace(':', '_')}.csv"


def build_intraday(bars_usd, usdinr, source, premium_pct=0.0, hours=True, save=True):
    """15m bars in Rs per 10 g from intraday XAUUSD; converted with the previous day's USDINR close."""
    df = bars_usd[["Open", "High", "Low", "Close", "Volume"]].copy()
    if hours:
        df = mcx_hours(df)
    f = factor(df.index, usdinr, premium_pct, lag_days=1)
    df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].mul(f, axis=0)
    df = df.dropna(subset=["Close"])
    if save:
        df.to_csv(intraday_file(source))
    return df


def cached_intraday():
    return sorted(p.stem.replace("gold_inr_15m_", "") for p in STORE.glob("gold_inr_15m_*.csv"))


def load_intraday(source):
    p = intraday_file(source)
    if not p.exists():
        raise RuntimeError("No rupee-converted 15m data yet. Build it in the Gold MCX tab.")
    return pd.read_csv(p, index_col=0, parse_dates=True)[["Open", "High", "Low", "Close", "Volume"]]


def calibrate(synthetic_daily, actual_daily):
    """How far real MCX (Upstox) sits from the converted series: median premium % and daily-return correlation."""
    a = actual_daily["Close"]
    s = synthetic_daily["Close"].reindex(a.index.normalize()).set_axis(a.index)
    both = pd.concat([s.rename("synthetic"), a.rename("actual")], axis=1).dropna()
    if len(both) < 5:
        return None
    gap = (both["actual"] / both["synthetic"] - 1) * 100
    r = both.pct_change().dropna()
    return dict(days=len(both), median_gap_pct=float(gap.median()), last_gap_pct=float(gap.iloc[-1]),
                corr=float(r["synthetic"].corr(r["actual"])), frame=both.assign(gap_pct=gap))


SETTINGS = STORE / "settings.json"


def premium():
    """The local premium (+) or discount (-) in % used when the series was last built."""
    import json
    try:
        return float(json.loads(SETTINGS.read_text()).get("premium_pct", 0.0))
    except Exception:
        return 0.0


def set_premium(v):
    import json
    SETTINGS.write_text(json.dumps(dict(premium_pct=float(v))))


def daily(gold_usd, usdinr):
    """The saved daily series, rebuilt (with the saved premium) when newer USD data has arrived."""
    d = load_daily()
    if d is None or d.index[-1] < gold_usd.index[-1]:
        d = build_daily(gold_usd, usdinr, premium())
    return d

"""MCX trading-day helpers: one place for the session times and for session-aligned bars.

MCX bullion trades 09:00 IST to 23:30 IST, and to 23:55 IST while the US is on winter time (roughly early November to
mid March). Bars here are indexed by their OPEN time in UTC (naive), like the rest of the bot."""
import numpy as np
import pandas as pd

IST = pd.Timedelta(hours=5, minutes=30)
OPEN = pd.Timedelta(hours=9)


def us_winter(day):
    """True when the US is on standard (winter) time on this date: before the 2nd Sunday of March or from the
    1st Sunday of November."""
    d = pd.Timestamp(day)
    mar = pd.Timestamp(d.year, 3, 1)
    second_sun_mar = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    nov = pd.Timestamp(d.year, 11, 1)
    first_sun_nov = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    return d < second_sun_mar or d >= first_sun_nov


def close_ist(day):
    """Session close (time after midnight IST) for an IST trading day."""
    return pd.Timedelta(hours=23, minutes=55) if us_winter(day) else pd.Timedelta(hours=23, minutes=30)


def is_open(now_utc):
    t = pd.Timestamp(now_utc) + IST
    day = t.normalize()
    return t.dayofweek < 5 and OPEN <= t - day < close_ist(day)


def session_day(idx_utc):
    """IST trading date of each bar (the date of its open time in IST)."""
    return (pd.DatetimeIndex(idx_utc) + IST).normalize()


def session_bars(b15, rule):
    """15m bars -> '1h' / '4h' / '1d' bars aligned to the MCX session (first bar 09:00 IST, last bar cut at the
    session close, daily = one IST trading day). Returns (bars, known_at) with known_at = the UTC moment the bar is
    finished (its nominal end, capped at the session close), so it can be used with mtf.on_base."""
    ist = pd.DatetimeIndex(b15.index) + IST
    day = ist.normalize()
    closes = {d: close_ist(d) for d in day.unique()}
    close_ns = np.array([closes[d].value for d in day], dtype="int64")
    day_ns, t_ns = day.asi8, ist.asi8
    open_ns = day_ns + OPEN.value
    if rule == "1d":
        start_ns, end_ns = open_ns, day_ns + close_ns
    else:
        step = pd.Timedelta(rule).value
        k = np.maximum((t_ns - open_ns) // step, 0)
        start_ns = open_ns + k * step
        end_ns = np.minimum(start_ns + step, day_ns + close_ns)
    start = pd.DatetimeIndex(start_ns - IST.value)  # back to UTC
    out = b15.groupby(start).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    known = pd.Series(end_ns - IST.value, index=start).groupby(level=0).first()
    return out, pd.Series(pd.DatetimeIndex(known.reindex(out.index).values), index=out.index)


def utc_bars(b15, rule):
    """Plain UTC-aligned bars (used only to reproduce the research). Known at open + length."""
    from . import binance
    out = binance.resample(b15, rule)
    length = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}[rule]
    return out, pd.Series(out.index + length, index=out.index)

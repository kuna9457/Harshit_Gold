"""Intraday PRACTICE strategy on 15m MCX gold bars: loose on purpose (about 1-2 trades a day) so there is something to
watch and learn from. Paper only; the daily strategy is not touched.

The backtest and the live shadow runner (practice_live.py) use the SAME features(), signal(), blocked_by() and costs, so
what is tested is what runs. Decisions are taken on a finished bar. All times here are IST.
"""
import numpy as np
import pandas as pd

from .config import COST_PRESETS

UNITS = 10  # GOLDM: 1 lot = 10 price units, so 1 point = Rs 10
COSTS = {**COST_PRESETS["MCX gold, Upstox data (INR per 10 g)"], "spread": 22.0}

BASE = dict(mode="momentum", window=32, entry_z=1.0, sl_atr=2.0, tp_rr=1.5, max_per_day=3, cooldown_bars=2,
            first_entry="09:15", last_entry="22:30", square_off="23:15", skip=[])  # skip: conditions learnt as bad


def features(bars):
    """Per bar, using only that bar and earlier ones."""
    f = bars[["Open", "High", "Low", "Close"]].copy()
    prev = f["Close"].shift(1)
    tr = np.maximum(f["High"] - f["Low"], np.maximum((f["High"] - prev).abs(), (f["Low"] - prev).abs()))
    f["atr"] = tr.rolling(14).mean()
    f["vol_rank"] = f["atr"].rolling(500, min_periods=100).rank(pct=True)
    f["long_ma"] = f["Close"].rolling(192).mean()  # about 3 sessions
    return f


def zscore(f, window):
    r = f["Close"].rolling(int(window))
    return (f["Close"] - r.mean()) / r.std().replace(0, np.nan)


def conditions(row, side, t):
    """The market conditions of a signal, in the words the diary and the lessons use."""
    hour = t.hour
    session = "morning" if hour < 13 else "afternoon" if hour < 17 else "evening" if hour < 20 else "night"
    v = row["vol_rank"]
    vol = "unknown" if v != v else "quiet" if v < 0.33 else "normal" if v < 0.67 else "wild"
    with_trend = "unknown" if row["long_ma"] != row["long_ma"] else "with" if side * (row["Close"] - row["long_ma"]) > 0 else "against"
    return dict(session=session, volatility=vol, trend=with_trend, direction="long" if side > 0 else "short")


def signal(z, p):
    if z != z or abs(z) < p["entry_z"]:
        return 0
    side = 1 if z > 0 else -1
    return side if p["mode"] == "momentum" else -side


def in_hours(t, p):
    return t.dayofweek < 5 and p["first_entry"] <= f"{t:%H:%M}" <= p["last_entry"]


def blocked_by(cond, p):
    """The learnt rule that blocks this signal, or ''."""
    for rule in p.get("skip") or []:
        k, v = rule.split("=", 1)
        if cond.get(k) == v:
            return rule
    return ""


def fill(price, side):
    return price + side * (COSTS["spread"] / 2 + price * COSTS["slippage_bps"] / 1e4)


def charges(price, side):
    pct = COSTS["pct_buy"] if side > 0 else COSTS["pct_sell"]
    return price * UNITS * pct / 100 + COSTS["fixed_per_order"]


def net_pnl(side, entry, exit_):
    """Rs for one lot; `entry` and `exit_` are fill prices (spread and slippage already in them)."""
    return side * (exit_ - entry) * UNITS - charges(entry, side) - charges(exit_, -side)


def walk(f, i, side, p):
    """What the trade from the signal on bar i would do: (exit bar, entry fill, exit fill, reason), or None while it
    is still open / has no next bar. Entry at the next bar's open. If stop and target are both touched, the stop."""
    if i + 1 >= len(f):
        return None
    atr = f["atr"].iat[i]
    day = f.index[i + 1].normalize()
    if atr != atr or day != f.index[i].normalize():
        return None
    entry = fill(f["Open"].iat[i + 1], side)
    stop, target = entry - side * p["sl_atr"] * atr, entry + side * p["sl_atr"] * p["tp_rr"] * atr
    for j in range(i + 1, len(f)):
        t = f.index[j]
        o, h, l, c = (f[k].iat[j] for k in ("Open", "High", "Low", "Close"))
        if t.normalize() != day:  # the day ended without a square-off bar
            return j - 1, entry, fill(f["Close"].iat[j - 1], -side), "Square off"
        if f"{t:%H:%M}" >= p["square_off"] and j > i + 1:  # closed at the start of this bar, as live does
            return j, entry, fill(o, -side), "Square off"
        if (l <= stop) if side > 0 else (h >= stop):
            gap = min(stop, o) if side > 0 else max(stop, o)
            return j, entry, fill(gap, -side), "Stop loss"
        if (h >= target) if side > 0 else (l <= target):
            return j, entry, fill(target, -side), "Take profit"
    return None


def backtest(bars, p=None, f=None):
    """Trades of one practice setting over `bars`, one position at a time."""
    p = {**BASE, **(p or {})}
    f = features(bars) if f is None else f
    z = zscore(f, p["window"]).to_numpy()
    trades, free_from, day, count = [], 0, None, 0
    for i in range(len(f)):
        t = f.index[i]
        if t.normalize() != day:
            day, count = t.normalize(), 0
        if i < free_from or count >= p["max_per_day"] or not in_hours(t, p):
            continue
        side = signal(z[i], p)
        if not side:
            continue
        cond = conditions(f.iloc[i], side, t)
        if blocked_by(cond, p):
            continue
        out = walk(f, i, side, p)
        if out is None:
            continue
        j, entry, exit_, reason = out
        trades.append(dict(time=t, side=side, entry=entry, exit=exit_, reason=reason, net=net_pnl(side, entry, exit_), **cond))
        free_from, count = j + p["cooldown_bars"], count + 1
    return pd.DataFrame(trades)


def stats(tr, days):
    if tr.empty:
        return dict(trades=0, per_day=0.0, net=0.0, avg=0.0, win_pct=0.0, max_dd=0.0)
    eq = tr["net"].cumsum()
    return dict(trades=len(tr), per_day=len(tr) / max(days, 1), net=float(eq.iloc[-1]), avg=float(tr["net"].mean()),
                win_pct=float((tr["net"] > 0).mean() * 100), max_dd=float((eq - eq.cummax().clip(lower=0)).min()))

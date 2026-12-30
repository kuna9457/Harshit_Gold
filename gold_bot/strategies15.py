"""MCX technical 15m strategies: S2 VWAP reclaim, S5 Z-score pullback + turn, S6 Stochastic turn.

All three share an EMA-stack trend filter (4h bias, 1h confirmation, daily filter for shorts) and one trade manager
(swing stop, breakeven at 1R, 2.5 x 1h-ATR trail, 1h trend-flip exit, 10-day time stop, no fixed target).

No look-ahead: a 15m signal is decided at its bar's close and filled at the next bar's open; slower (1h / 4h / daily)
values reach a 15m bar only once their bar has finished (mtf.on_base with the bar's end time).
Two alignments: "mcx" (normal: bars aligned to the MCX session in IST) and "utc" (only to reproduce the research)."""
import numpy as np
import pandas as pd

from . import mcx_session as ms
from .mtf import on_base

STRATEGIES = {"S2": "VWAP reclaim", "S5": "Z-score pullback", "S6": "Stochastic turn"}
DEFAULTS = dict(
    strategy_mode="technical_15m", instrument="GOLDM", s15_use_s2=True, s15_use_s5=True, s15_use_s6=True,
    s15_allow_short=True, s15_short_needs_daily=True, s15_trail_atr=2.5, s15_stop_min_atr=1.5, s15_stop_max_atr=4.0,
    s15_stop_pad_atr=0.25, s15_swing_bars=5, s15_be_at_r=1.0, s15_max_hold_days=10, s15_ext_max_atr=2.5,
    s15_z_level=1.0, s15_stoch_lo=25.0, s15_stoch_hi=75.0, s15_flatten_at_close=False, s15_tp_r=0.0, s15_tp_rs=0.0, s15_max_risk_rs=0.0, s15_lots=1,
    s15_tf_h4=True, s15_tf_h1=True, s15_tf_ext=True, s15_tf_m15=False,  # parts of the trend filter
    s15_of_mode="off", s15_of_delta=True, s15_of_ofi=True, s15_of_absorb=True, s15_of_book=True, s15_of_gold=True, s15_of_spread=True,
    s15_of_min=3)  # order flow: see flow_check.py
M15 = pd.Timedelta(minutes=15)


def atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = np.maximum(df["High"] - df["Low"], np.maximum((df["High"] - pc).abs(), (df["Low"] - pc).abs()))
    return tr.rolling(int(n)).mean()


def ema(s, n):
    return s.ewm(span=n).mean()


def features(b15, p=None, align="mcx"):
    """Every value the strategies need, one row per 15m bar, as known at that bar's close."""
    p = {**DEFAULTS, **(p or {})}
    b = b15[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    bars = ms.session_bars if align == "mcx" else ms.utc_bars
    decide = pd.Series(b.index + M15, index=b.index)  # a 15m bar is acted on at its close
    f = b.copy()

    h4, k4 = bars(b, "4h")
    e = ema(h4["Close"], 50)
    slope = e - e.shift(3)
    f["h4_long"] = on_base(((slope > 0) & (h4["Close"] > e)).astype(float), k4, decide)
    f["h4_short"] = on_base(((slope < 0) & (h4["Close"] < e)).astype(float), k4, decide)

    h1, k1 = bars(b, "1h")
    e20, e50, a1 = ema(h1["Close"], 20), ema(h1["Close"], 50), atr(h1, 14)
    ext = (h1["Close"] - e20) / a1
    f["h1_trend"] = on_base(np.sign(e20 - e50), k1, decide)
    f["h1_ext"] = on_base(ext, k1, decide)
    f["h1_atr"] = on_base(a1, k1, decide)
    n = int(p["s15_swing_bars"])
    f["h1_low_n"] = on_base(h1["Low"].rolling(n).min(), k1, decide)
    f["h1_high_n"] = on_base(h1["High"].rolling(n).max(), k1, decide)

    d1, kd = bars(b, "1d")
    ed = ema(d1["Close"], 50)
    f["d1_short"] = on_base(((ed < ed.shift(3)) & (d1["Close"] < ed)).astype(float), kd, decide)

    c, h, l, v = b["Close"], b["High"], b["Low"], b["Volume"]
    f["m15_trend"] = np.sign(ema(c, 20) - ema(c, 50))
    # S2: session VWAP (reset each MCX session in IST, or each UTC day for the research)
    key = ms.session_day(b.index) if align == "mcx" else b.index.normalize()
    tp = (h + l + c) / 3
    cv = (tp * v).groupby(key).cumsum()
    cvol = v.groupby(key).cumsum()
    vwap = cv / cvol.replace(0, np.nan)
    f["vwap"] = vwap
    f["sig_S2"] = np.where((c > vwap) & (c.shift(1) <= vwap.shift(1)), 1, np.where((c < vwap) & (c.shift(1) >= vwap.shift(1)), -1, 0))
    # S5: z-score pullback, then a turn through the previous bar's high / low
    z = (c - c.rolling(20).mean()) / c.rolling(20).std()
    lvl = float(p["s15_z_level"])
    f["z"] = z
    f["sig_S5"] = np.where((z.rolling(3).min() < -lvl) & (c > h.shift(1)), 1,
                           np.where((z.rolling(3).max() > lvl) & (c < l.shift(1)), -1, 0))
    # S6: stochastic %K crossing %D from an extreme
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    d = k.rolling(3).mean()
    f["stoch_k"], f["stoch_d"] = k, d
    up, dn = (k > d) & (k.shift(1) <= d.shift(1)), (k < d) & (k.shift(1) >= d.shift(1))
    f["sig_S6"] = np.where(up & (d < p["s15_stoch_lo"]), 1, np.where(dn & (d > p["s15_stoch_hi"]), -1, 0))
    f["swing_low"] = l.rolling(n).min()
    f["swing_high"] = h.rolling(n).max()
    f["session"] = ms.session_day(b.index)
    return f


def filter_parts(f, p, side):
    """The switched-on parts of the trend filter for one side: [(reason when it fails, passes per bar)]."""
    up, x = side > 0, []
    p = {**DEFAULTS, **p}
    if not up and not p["s15_allow_short"]:
        x.append(("shorts are switched off", f["h1_ext"] * 0 == 1))
    if p["s15_tf_h4"]:
        x.append((f"4h trend is not {'up' if up else 'down'}", f["h4_long" if up else "h4_short"] == 1))
    if p["s15_tf_h1"]:
        x.append((f"1h trend is not {'up' if up else 'down'}", f["h1_trend"] * side > 0))
    if p["s15_tf_ext"]:
        x.append((f"too stretched from the 1h average (limit {p['s15_ext_max_atr']:g} ATR)", f["h1_ext"] * side < p["s15_ext_max_atr"]))
    if p["s15_tf_m15"]:
        x.append((f"15m trend is not {'up' if up else 'down'}", f["m15_trend"] * side > 0))
    if not up and p["s15_short_needs_daily"]:
        x.append(("daily trend is not down", f["d1_short"] == 1))
    return x


def filters(f, p):
    """Long / short allowed on each bar: every switched-on part of the trend filter must pass."""
    def ok(side):
        out = np.ones(len(f), bool)
        for _, passes in filter_parts(f, p, side):
            out &= passes.to_numpy(bool)
        return out
    return ok(1), ok(-1)


def why_not(f, p, side):
    """The parts that block this side on the last bar, as text ('' = allowed)."""
    return ", ".join(name for name, passes in filter_parts(f.iloc[-1:], p, side) if not bool(passes.iloc[0]))


def simulate(f, strategy, p=None, align="mcx", cost_bps=0.0, units=None, costs=None, roll_last=None, gate=None, only=None):
    """One strategy, one position at a time. Returns the trade list.
    cost_bps: research cost in R (round trip, on the entry price). units / costs: rupee P&L with MCX charges.
    roll_last: timestamps of the last bar before each contract roll (a position is closed there).
    gate(i, bar, side) -> (take, entry shift, extra columns): the order-flow check, asked last. only: just the signal of bar i."""
    p = {**DEFAULTS, **(p or {})}
    O, H, L, C = (f[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    sig = f[f"sig_{strategy}"].to_numpy()
    long_ok, short_ok = filters(f, p)
    A1, TR1 = f["h1_atr"].to_numpy(float), f["h1_trend"].to_numpy(float)
    SL5, SH5 = f["swing_low"].to_numpy(float), f["swing_high"].to_numpy(float)
    HL5, HH5 = f["h1_low_n"].to_numpy(float), f["h1_high_n"].to_numpy(float)
    idx = f.index
    n = len(f)
    sess = f["session"].to_numpy()
    last_of_session = np.r_[sess[1:] != sess[:-1], True]
    roll_set = set(pd.DatetimeIndex(roll_last or []))
    is_roll = np.array([t in roll_set for t in idx]) if roll_set else np.zeros(n, bool)
    hold_bars = int(round(p["s15_max_hold_days"] * 96))
    hold_time = pd.Timedelta(days=float(p["s15_max_hold_days"]))
    pad, mn, mx = p["s15_stop_pad_atr"], p["s15_stop_min_atr"], p["s15_stop_max_atr"]
    trail, be = p["s15_trail_atr"], p["s15_be_at_r"]
    tp_r = float(p.get("s15_tp_r") or 0)
    tp_rs = float(p.get("s15_tp_rs") or 0) if units else 0.0   # fixed rupee target per trade
    risk_cap = float(p.get("s15_max_risk_rs") or 0) if units else 0.0
    trades = []
    i = 0 if only is None else int(only)
    while i < n - 1 and (only is None or i == only):
        s = sig[i]
        side = 1 if (s > 0 and long_ok[i]) else (-1 if (s < 0 and short_ok[i]) else 0)
        A = A1[i]
        if side == 0 or not np.isfinite(A) or A <= 0 or is_roll[i]:
            i += 1
            continue
        j = i + 1
        entry = O[j]
        if side > 0:
            swing = np.nanmin([SL5[i], HL5[i]])
            dist = max(entry - swing + pad * A, mn * A)
        else:
            swing = np.nanmax([SH5[i], HH5[i]])
            dist = max(swing - entry + pad * A, mn * A)
        if not np.isfinite(dist) or dist > mx * A or (risk_cap > 0 and dist * units > risk_cap):
            i += 1
            continue
        extra = {}
        if gate is not None:
            take, shift, extra = gate(i, idx[i], side)
            if take and shift:  # entered a little later, when the spread was normal again
                entry += shift
                dist = max(side * (entry - swing) + pad * A, mn * A)
                take = dist <= mx * A
            if not take:
                i += 1
                continue
        stop = entry - side * dist
        best = entry
        flips = TR1[i] == side  # a trade taken against the 1h trend (1h filter off) has no flip to exit on
        tp_pts = tp_rs / units if tp_rs > 0 else tp_r * dist
        exit_px = reason = None
        k = j
        while k < n:
            if side > 0 and L[k] <= stop:
                exit_px, reason = min(stop, O[k]), "Stop" if stop < entry else ("Breakeven" if stop == entry else "Trail")
            elif side < 0 and H[k] >= stop:
                exit_px, reason = max(stop, O[k]), "Stop" if stop > entry else ("Breakeven" if stop == entry else "Trail")
            elif (tp_r > 0 or tp_rs > 0) and ((side > 0 and H[k] >= entry + tp_pts) or (side < 0 and L[k] <= entry - tp_pts)):
                tgt = entry + side * tp_pts
                exit_px, reason = (max(tgt, O[k]) if side > 0 else min(tgt, O[k])), "Take profit"
            elif flips and TR1[k] == -side:
                exit_px, reason = C[k], "1h trend flip"
            elif (align == "utc" and k - j + 1 >= hold_bars) or (align == "mcx" and idx[k] + M15 - idx[j] >= hold_time):
                exit_px, reason = C[k], "Time (10 days)"
            elif is_roll[k]:
                exit_px, reason = C[k], "Contract roll"
            elif p["s15_flatten_at_close"] and last_of_session[k]:
                exit_px, reason = C[k], "Session close"
            if exit_px is not None:
                break
            if side > 0:
                best = max(best, H[k])
                if best - entry >= be * dist:
                    stop = max(stop, entry, best - trail * A)
            else:
                best = min(best, L[k])
                if entry - best >= be * dist:
                    stop = min(stop, entry, best + trail * A)
            k += 1
        if exit_px is None:  # data ended with the trade open
            k, exit_px, reason = n - 1, C[n - 1], "End of data"
        r = (side * (exit_px - entry) - entry * cost_bps / 1e4) / dist
        t = dict(strategy=strategy, side="Long" if side > 0 else "Short", signal_time=idx[i], entry_time=idx[j],
                 exit_time=idx[k] + M15, entry=entry, exit=exit_px, stop_dist=dist, atr_1h=A, R=r, exit_reason=reason,
                 bars=k - j + 1, **extra)
        if units:
            t.update(_rupees(side, entry, exit_px, units, costs or {}))
            t["R_net"] = t["net_pnl"] / (dist * units)
        trades.append(t)
        i = k + 1
    return pd.DataFrame(trades)


def _rupees(side, entry, exit_px, units, c):
    """Rupee P&L with the engine's cost model: fills at the worse side of the spread + slippage, % charges, fixed per order."""
    half, slip = c.get("spread", 0) / 2, c.get("slippage_bps", 0) / 1e4
    e_fill = entry + side * (half + entry * slip)
    x_fill = exit_px - side * (half + exit_px * slip)
    buy_px, sell_px = (e_fill, x_fill) if side > 0 else (x_fill, e_fill)
    ch = (buy_px * units * c.get("pct_buy", 0) / 100 + sell_px * units * c.get("pct_sell", 0) / 100
          + 2 * c.get("fixed_per_order", 0) + 2 * units / max(c.get("lot_size", 1), 1e-9) * c.get("commission_per_lot", 0))
    gross = side * (exit_px - entry) * units
    net = side * (x_fill - e_fill) * units - ch
    return dict(units=units, gross_pnl=gross, charges=ch, spread_slip=gross - (side * (x_fill - e_fill) * units), net_pnl=net)


def pf(x):
    x = pd.Series(x, dtype=float)
    neg = -x[x < 0].sum()
    return x[x > 0].sum() / neg if neg > 0 else float("inf")


# ---------------------------------------------------------------- MCX data, rolls, full run
def roll_points(underlying, roll_days=None):
    """Last 15m bar (UTC open time) of each contract piece before a roll, matching upstox.stitch."""
    from . import upstox
    roll_days = upstox.ROLL_DAYS if roll_days is None else roll_days
    frames = [(exp, pd.read_csv(path, index_col=0, parse_dates=True)) for exp, path, _ in upstox._cached(underlying)]
    frames = [(e, d) for e, d in frames if not d.empty]
    out, prev_cut = [], None
    for j, (exp, df) in enumerate(frames):
        seg = df if j == len(frames) - 1 else df[df.index < exp - pd.Timedelta(days=roll_days)]
        if prev_cut is not None:
            seg = seg[seg.index >= prev_cut]
        if len(seg):
            if j < len(frames) - 1:
                out.append(seg.index[-1])
            prev_cut = seg.index[-1] + M15
    return out


def load_mcx(underlying):
    from . import upstox
    b = upstox.klines(upstox.PREFIX + underlying, update=False)
    return b[b["Volume"] > 0] if "Volume" in b else b


def mcx_costs():
    from .config import COST_PRESETS
    return dict(COST_PRESETS["MCX gold, Upstox data (INR per 10 g)"], spread=22.0)


def run(instrument="GOLDM", start=None, end=None, params=None, costs=None, lots=None, bars=None, cost_mult=1.0, capital=300_000.0):
    """Backtest the ticked strategies on the continuous MCX series (session aligned). Each strategy keeps its own
    position slot. Returns dict(trades, equity, metrics, stats, by_strategy, by_side, by_month, first, last)."""
    from . import engine, upstox
    p = {**DEFAULTS, **(params or {})}
    lots = int(lots or p["s15_lots"] or 1)
    b = bars if bars is not None else load_mcx(instrument)
    spec = upstox.contract_specs(instrument)
    units = float(spec["lot_units"]) * lots
    c = {**mcx_costs(), **(costs or {})}
    if cost_mult != 1.0:
        c = {**c, **{k: c[k] * cost_mult for k in ("spread", "slippage_bps", "pct_buy", "pct_sell", "fixed_per_order")}}
    f = features(b, p, "mcx")
    rolls = roll_points(instrument) if bars is None else []
    on = [s for s in STRATEGIES if p.get(f"s15_use_{s.lower()}")]
    sim = lambda s, **k: simulate(f, s, p, "mcx", units=units, costs=c, roll_last=rolls, **k)

    def join(parts):
        parts = [x for x in parts if len(x)]
        if not parts:
            return pd.DataFrame()
        t = pd.concat(parts, ignore_index=True)
        t = t[(t["signal_time"] >= pd.Timestamp(start or "1900")) & (t["signal_time"] <= pd.Timestamp(end or "2100") + pd.Timedelta(days=1))]
        t = t.sort_values("entry_time").reset_index(drop=True)
        t["lots"] = lots
        return t

    flow = None
    if p["s15_of_mode"] == "off":
        tr = join([sim(s) for s in on])
    else:
        from . import flow_check
        h = flow_check.History()
        marked, blocked, lost = [], [], []
        for s in on:
            marked.append(sim(s, gate=flow_check.Gate(h, instrument, p, False, start, end)))
            g = flow_check.Gate(h, instrument, p, True, start, end)
            blocked.append(sim(s, gate=g))
            for i, why, tag in g.skipped:
                x = sim(s, only=i)
                if len(x):
                    lost.append(x.assign(skipped=why, **tag))
        marked, blocked, lost = join(marked), join(blocked), join(lost)
        tr = blocked if p["s15_of_mode"] == "on" else marked
        flow = dict(flow_check.report(marked, blocked, lost, h.days(instrument)), mode=p["s15_of_mode"])
    cap = float(capital)
    eq = pd.Series(0.0, index=f.index)
    if len(tr):
        pnl = tr.groupby(tr["exit_time"].dt.floor("D"))["net_pnl"].sum()
        eq = cap + pnl.reindex(pnl.index.union(eq.index.floor("D").unique()), fill_value=0).sort_index().cumsum()
    else:
        eq = pd.Series(cap, index=f.index.floor("D").unique())
    if start:
        eq = eq[eq.index >= pd.Timestamp(start)]
    if end:
        eq = eq[eq.index <= pd.Timestamp(end)]
    stats = summary(tr, eq)

    def grp(key):
        if not len(tr):
            return pd.DataFrame()
        g = tr.groupby(key)
        return pd.DataFrame({"Trades": g.size(), "Net P&L": g["net_pnl"].sum(), "Win %": g["net_pnl"].apply(lambda x: (x > 0).mean() * 100),
                             "Profit factor": g["net_pnl"].apply(pf), "Avg R": g["R_net"].mean(), "Charges": g["charges"].sum()}).reset_index()

    by_month = grp(tr["exit_time"].dt.to_period("M").astype(str).rename("month")) if len(tr) else pd.DataFrame()
    return dict(trades=tr, equity=eq, stats=stats, metrics=engine.metrics(eq) if len(eq) > 2 else {},
                by_strategy=grp("strategy"), by_side=grp("side"), by_month=by_month, units=units, lots=lots,
                first=b.index[0], last=b.index[-1], costs=c, features=f, flow=flow)


def summary(tr, eq):
    if not len(tr):
        return dict(trades=0, net_pnl=0.0)
    days = max((tr["exit_time"].max() - tr["signal_time"].min()).days, 1)
    dd = (eq - eq.cummax()).min() if len(eq) else 0.0
    return dict(trades=len(tr), trades_per_week=len(tr) / (days / 7), net_pnl=tr["net_pnl"].sum(), gross_pnl=tr["gross_pnl"].sum(),
                charges=tr["charges"].sum() + tr["spread_slip"].sum(), win_rate=(tr["net_pnl"] > 0).mean() * 100,
                profit_factor=pf(tr["net_pnl"]), max_drawdown=float(dd), max_drawdown_pct=float(((eq / eq.cummax() - 1).min() * 100) if len(eq) else 0.0), capital=float(eq.iloc[0]) if len(eq) else 0.0, avg_hold_hours=float(((tr["exit_time"] - tr["entry_time"]).dt.total_seconds() / 3600).mean()),
                avg_R=tr["R_net"].mean(), best=tr["net_pnl"].max(), worst=tr["net_pnl"].min())

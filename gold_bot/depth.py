"""Market depth and order flow, calculated from the recorded Upstox updates (recorder.FIELDS). Read-only research: nothing
here opens, closes or blocks a trade.

What each number is (prices in points = rupees per 10 g, sizes in lots):
  mid          (best bid + best ask) / 2
  microprice   mid pulled towards the side with less waiting size: (bid x ask_qty + ask x bid_qty) / (bid_qty + ask_qty)
  imbalance    (bid size - ask size) / (bid size + ask size), from -1 (only sellers waiting) to +1 (only buyers waiting)
  delta        lots bought at market minus lots sold at market. Upstox does not say who was the aggressor, so the traded
               volume between two updates is put on the side its last price was nearer to in the book before the trade
               (at the exact middle: the side of the last price change).
  OFI          order flow imbalance (Cont, Kukanov, Stoikov): size added to the bid or taken from the ask counts as +,
               the opposite as -. ofi uses the best level, ofi5 all five.
  lambda       Kyle's lambda: points the price moves per lot of delta, the slope of (mid change) on (delta) over the last
               LAMBDA_WINDOWS windows. impact = |mid change| / volume, the same idea for one window alone.
  state        VACUUM: big move on small volume. ABSORPTION: small move on big volume. "Big" and "small" are judged only
               against the windows BEFORE it (LOOKBACK), so nothing looks ahead.

Upstox sends about one snapshot a second, not every trade and not every book change: delta, OFI and lambda are estimates.
"""
import numpy as np
import pandas as pd

LEVELS = 5
WINDOWS = {10: "10 seconds", 60: "1 minute", 300: "5 minutes"}
LAMBDA_WINDOWS = 30
LOOKBACK, MIN_HISTORY = 120, 30
BIG, SMALL = 0.75, 0.50  # quantiles of the lookback; fixed before looking at any result
IST_MS = 19800000


def _names(n):
    s = "" if n == 1 else str(n)
    return f"bid{s}", f"bid{s}_qty", f"ask{s}", f"ask{s}_qty"


def _ofi(bp, bq, ap, aq):
    """Order flow imbalance of one book level between consecutive updates (first row 0; unknown level = NaN)."""
    out = np.zeros(len(bp))
    if len(bp) > 1:
        b0, b1, q0, q1 = bp[:-1], bp[1:], bq[:-1], bq[1:]
        a0, a1, r0, r1 = ap[:-1], ap[1:], aq[:-1], aq[1:]
        e = (b1 >= b0) * q1 - (b1 <= b0) * q0 - (a1 <= a0) * r1 + (a1 >= a0) * r0
        out[1:] = np.where(np.isfinite(b0 + b1 + a0 + a1), e, np.nan)
    return out


def updates(d):
    """Per-update calculations. `d` holds one contract's rows in time order, with the recorder's columns."""
    n = len(d)
    col = {c: (pd.to_numeric(d[c], errors="coerce").to_numpy(float) if c in d else np.full(n, np.nan))
           for c in ["recv_ms", "ltp", "volume_day", "total_buy_qty", "total_sell_qty", "oi"] + [x for k in range(1, LEVELS + 1) for x in _names(k)]}
    for k in range(1, LEVELS + 1):  # Upstox leaves an empty level at 0
        for p, q in (_names(k)[:2], _names(k)[2:]):
            gone = ~(col[p] > 0)
            col[p][gone], col[q][gone] = np.nan, np.nan
    u = pd.DataFrame(col)
    bid, ask = col["bid"], col["ask"]
    mid = (bid + ask) / 2
    u["mid"], u["spread"] = mid, ask - bid
    tot = col["bid_qty"] + col["ask_qty"]
    u["micro"] = (bid * col["ask_qty"] + ask * col["bid_qty"]) / tot
    u["imb"] = (col["bid_qty"] - col["ask_qty"]) / tot
    B = np.array([col[_names(k)[1]] for k in range(1, LEVELS + 1)])
    A = np.array([col[_names(k)[3]] for k in range(1, LEVELS + 1)])
    deep = np.isfinite(B[1]) | np.isfinite(A[1]) if n else np.zeros(0, bool)  # rows recorded with 5 levels
    u["bid_depth"] = np.where(deep, np.nansum(B, axis=0), np.nan)
    u["ask_depth"] = np.where(deep, np.nansum(A, axis=0), np.nan)
    u["imb5"] = (u.bid_depth - u.ask_depth) / (u.bid_depth + u.ask_depth)
    # traded volume between two updates, and which side was the aggressor
    vol = np.zeros(n)
    if n > 1:
        dv = np.diff(col["volume_day"])
        vol[1:] = np.where(dv > 0, dv, 0)  # a new day restarts the counter: no volume then
    prev_mid = np.r_[np.nan, mid[:-1]] if n else mid
    side = np.sign(col["ltp"] - prev_mid)
    move = pd.Series(np.sign(np.diff(col["ltp"], prepend=col["ltp"][:1]))).replace(0, np.nan).ffill().fillna(0).to_numpy()
    side = np.where(np.isfinite(side) & (side != 0), side, move)
    u["volume"], u["delta"] = vol, vol * side
    e = [_ofi(*(col[x] for x in _names(k))) for k in range(1, LEVELS + 1)]
    u["ofi"] = np.nan_to_num(e[0])
    u["ofi5"] = np.where(deep, np.nansum(e, axis=0), np.nan)
    return u


def windows(u, seconds=60):
    """Per-window totals with lambda and the state. Index = window start (IST). Every value is known at the window's end."""
    if u.empty:
        return pd.DataFrame()
    w = ((u.recv_ms + IST_MS) // (seconds * 1000)).astype("int64")
    g = u.groupby(w, sort=True)
    o = g.agg(updates=("mid", "size"), price=("ltp", "last"), mid=("mid", "last"), spread=("spread", "mean"), imb=("imb", "mean"),
              imb5=("imb5", "mean"), bid_depth=("bid_depth", "mean"), ask_depth=("ask_depth", "mean"), volume=("volume", "sum"),
              delta=("delta", "sum"), ofi=("ofi", "sum"), total_buy=("total_buy_qty", "last"), total_sell=("total_sell_qty", "last"),
              oi=("oi", "last"))
    o["ofi5"] = g["ofi5"].sum(min_count=1)
    first = g["mid"].first()
    o["move"] = o.mid - o.mid.shift().fillna(first)
    o["cum_delta"] = o.delta.cumsum()
    cov = o.move.rolling(LAMBDA_WINDOWS, min_periods=10).cov(o.delta)
    var = o.delta.rolling(LAMBDA_WINDOWS, min_periods=10).var()
    o["lam"] = (cov / var.where(var > 0)).astype(float)
    o["impact"] = o.move.abs() / o.volume.where(o.volume > 0)
    size = o.move.abs()
    q = lambda s, x: s.shift().rolling(LOOKBACK, min_periods=MIN_HISTORY).quantile(x)
    o["state"] = np.select([(size >= q(size, BIG)) & (size > 0) & (o.volume <= q(o.volume, SMALL)),
                            (size <= q(size, SMALL)) & (o.volume >= q(o.volume, BIG)) & (o.volume > 0)], ["VACUUM", "ABSORPTION"], "")
    o.index = pd.to_datetime(o.index.to_numpy() * seconds * 1000, unit="ms")
    o.index.name = "time"
    return o


def sweep(levels, lots):
    """A market order of `lots` walking the visible book [(price, size), ...], best price first.
    average = average fill; last = worst price touched; move = last - best; filled < lots when the visible book is too thin."""
    left, cost, last = float(lots), 0.0, None
    for price, size in levels:
        if left <= 0:
            break
        take = min(left, size)
        left, cost, last = left - take, cost + take * price, price
    done = lots - left
    if not done:
        return dict(lots=lots, filled=0.0, average=None, last=None, move=None, per_lot=None)
    move = abs(last - levels[0][0])
    return dict(lots=lots, filled=done, average=cost / done, last=last, move=move, per_lot=move / done)


def book(row):
    """The latest update as {bids, asks}: [(price, lots)], best first."""
    out = dict(bids=[], asks=[])
    for k in range(1, LEVELS + 1):
        bp, bq, ap, aq = (float(row.get(x, np.nan)) for x in _names(k))
        if bp > 0 and bq > 0:
            out["bids"].append((bp, bq))
        if ap > 0 and aq > 0:
            out["asks"].append((ap, aq))
    return out


def records(o, tail=None):
    """Windows as plain rows for the API."""
    if o.empty:
        return []
    o = (o.tail(tail) if tail else o).reset_index()
    o["time"] = o.time.dt.strftime("%Y-%m-%d %H:%M:%S")
    return o.round(4).astype(object).where(o.notna(), None).to_dict("records")


def live(underlying="GOLDM", seconds=60, now_ms=None):
    """The current book, the cost of sweeping it, and the last hour in windows."""
    from . import recorder
    contract, d = recorder.recent(underlying)
    if d is None or d.empty:
        return dict(contract=None, rows=0)
    u = updates(d)
    last, b = u.iloc[-1], book(d.iloc[-1])
    return dict(contract=contract, rows=len(d), at_ms=float(last.recv_ms), levels=max(len(b["bids"]), len(b["asks"])), book=b,
                now={k: (None if pd.isna(last[k]) else float(last[k])) for k in ("ltp", "mid", "micro", "spread", "imb", "imb5", "bid_depth", "ask_depth")},
                sweep=[dict(side=s, **sweep(b[k], n)) for n in (5, 10, 20) for s, k in (("Buy", "asks"), ("Sell", "bids"))],
                windows=records(windows(u, seconds), 400))


NEEDED = ["recv_ms", "ltp", "mid", "spread", "imb", "imb5", "bid_depth", "ask_depth", "volume", "delta", "ofi", "ofi5", "total_buy_qty",
          "total_sell_qty", "oi"]


def day_updates(pieces, overlap=300):
    """updates() for a whole day given in pieces, so the small server never holds the full day in raw form. Each piece is
    calculated together with the last rows before it; those rows are then dropped, as they were already counted."""
    out, tail = [], None
    for d in pieces:
        both = d if tail is None else pd.concat([tail, d], ignore_index=True)
        u = updates(both)[NEEDED]
        out.append(u if tail is None else u.iloc[len(tail):])
        tail = both.iloc[-overlap:]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def day(pieces, seconds=60):
    """One recorded day for the portal."""
    u = day_updates(pieces)
    o = windows(u, seconds)
    n = o.state.value_counts() if len(o) else {}
    return dict(rows=len(u), windows=records(o), vacuum=int(n.get("VACUUM", 0)), absorption=int(n.get("ABSORPTION", 0)),
                five_levels=bool(len(o) and o.bid_depth.notna().any()))

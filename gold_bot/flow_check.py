"""Order-flow check of a 15m signal (S2 / S5 / S6): does the market depth agree with the trade?

The 15m strategy makes the signal; this only scores it. Live trading and the backtest call the same two functions:
  metrics(rows, gold_rows, t)   the readings at time t, from the hour of recorded updates BEFORE t (nothing later)
  verdict(m, side, p)           one point per ticked check that agrees with the side

  15 minutes  delta       net market buying is on the trade's side
  5 minutes   OFI         order flow imbalance is on the trade's side (5 levels when recorded, else the best level)
  1 minute    absorption  no 1-minute window in the last 5 where orders on the trade's side were absorbed
  now         book        5-level imbalance of the last 30 s is not strongly against the trade
  5 minutes   GOLD        delta of the big GOLD contract is on the trade's side (GOLDM only)
  now         spread      not a point: when the spread is far above normal the entry waits up to 2 minutes

A check without data is left out and the points needed shrink in proportion. No data at all: the trade is taken as usual.
The limits below were fixed before looking at any result.
"""
import math

import numpy as np
import pandas as pd

from . import depth

MODES = ["off", "watch", "on"]
CHECKS = {"delta": "Delta 15m", "ofi": "OFI 5m", "absorb": "No absorption", "book": "Book now", "gold": "GOLD delta 5m"}
DEFAULTS = dict(s15_of_mode="off", s15_of_delta=True, s15_of_ofi=True, s15_of_absorb=True, s15_of_book=True, s15_of_gold=True,
                s15_of_spread=True, s15_of_min=3)
MIN = 60_000
HOUR = 60 * MIN
MIN_ROWS = 200        # updates needed in the last 15 minutes (normal is about 900)
BOOK_AGAINST = 0.30   # 5-level imbalance beyond this against the trade fails the book check
WIDE = 1.5            # spread above this x the hour's median = wide
WAIT = 120            # seconds an entry waits for the spread


def _last(u, t, ms):
    return u[u.recv_ms > t - ms]


def _spread(u, t):
    """(average spread of the last 10 s, the hour's median, is it wide)"""
    x = _last(u, t, 10_000).spread
    now, normal = float(x.mean() if len(x) else u.spread.iloc[-1]), float(u.spread.median())
    return now, normal, bool(now > WIDE * normal)


def metrics(rows, gold_rows, t):
    """Readings at time t (epoch ms) or None when the feed was missing. rows / gold_rows: recorder columns."""
    def hour(d):
        if d is None or not len(d):
            return None
        d = d[(d.recv_ms > t - HOUR) & (d.recv_ms <= t) & (d.bid > 0) & (d.ask > 0)]
        if len(d) < MIN_ROWS or (d.recv_ms > t - 15 * MIN).sum() < MIN_ROWS or t - d.recv_ms.iloc[-1] > MIN:
            return None
        return depth.updates(d)
    u = hour(rows)
    if u is None:
        return None
    m5 = _last(u, t, 5 * MIN)
    deep = m5.ofi5.notna().mean() > 0.5
    w = depth.windows(u, 60)
    judged = len(w) > depth.MIN_HISTORY + 5
    a = w.tail(5)
    a = a[a.state == "ABSORPTION"]
    book = _last(u, t, 30_000).imb5
    g = hour(gold_rows)
    now, normal, wide = _spread(u, t)
    return dict(delta15=float(_last(u, t, 15 * MIN).delta.sum()), ofi5m=float((m5.ofi5 if deep else m5.ofi).sum()), levels=5 if deep else 1,
                absorb_buy=bool((a.delta > 0).any()) if judged else None, absorb_sell=bool((a.delta < 0).any()) if judged else None,
                book=float(book.mean()) if book.notna().any() else None,
                gold5=float(_last(g, t, 5 * MIN).delta.sum()) if g is not None else None,
                spread=round(now, 1), spread_normal=round(normal, 1), wide=wide)


def verdict(m, side, p):
    """Score for a long (+1) or short (-1). ok = enough points; wide = wait for the spread first."""
    p = {**DEFAULTS, **p}
    if m is None:
        return dict(ok=True, data=False, points=0, of=0, need=0, checks={}, wide=False, text="no data")
    sides = lambda x: None if x is None else bool(side * x > 0)
    absorbed = m["absorb_buy"] if side > 0 else m["absorb_sell"]
    c = dict(delta=sides(m["delta15"]), ofi=sides(m["ofi5m"]), absorb=None if absorbed is None else not absorbed,
             book=None if m["book"] is None else bool(side * m["book"] > -BOOK_AGAINST), gold=sides(m["gold5"]))
    c = {k: v for k, v in c.items() if p[f"s15_of_{k}"] and v is not None}
    n, pts = len(c), sum(c.values())
    need = min(n, math.ceil(n * float(p["s15_of_min"]) / len(CHECKS) - 1e-9))
    return dict(ok=pts >= need, data=n > 0, points=pts, of=n, need=need, checks=c, wide=bool(p["s15_of_spread"] and m["wide"]),
                text=f"{pts}/{n}" if n else "no data")


def holding(m, side):
    """Does the flow still support an open trade? Information only: 15m delta and 5m OFI."""
    if m is None:
        return "No data"
    s = [side * m["delta15"] > 0, side * m["ofi5m"] > 0]
    return "Supports" if all(s) else "Against" if not any(s) else "Neutral"


def tags(v):
    """Flat columns for a trade or signal row."""
    return dict(of=v["text"], of_ok=v["ok"] if v["data"] else None, of_checks=", ".join(("+" if x else "-") + CHECKS[k] for k, x in v["checks"].items()))


# ---------------------------------------------------------------- backtest on recorded ticks
_CACHE = {}  # (instrument, bar) -> readings: the same bars are asked for again on every run


class History:
    """Recorded updates by time: the database first, then the Parquet archive of this PC."""
    def __init__(self):
        from . import recorder, tickstore
        self.rec, self.files, self.day = recorder, {}, {}
        self.db_days = {(d["day"], d["contract"].split(" ")[0]) for d in recorder.days()}
        for day, c in tickstore.days():
            self.files.setdefault((day, c.split("-")[0]), (day, c))
        self.store = tickstore

    def days(self, u):
        return sorted({d for d, x in self.db_days if x == u} | {d for d, x in self.files if x == u})

    def rows(self, u, t0, t1):
        day = f"{pd.Timestamp(t1 - 1, unit='ms') + pd.Timedelta(hours=5.5):%Y-%m-%d}"
        if (day, u) in self.db_days:
            return self.rec.between(u, t0, t1)
        if (day, u) in self.files:
            if self.day.get(u, ("",))[0] != day:
                self.day[u] = (day, self.store.load(*self.files[(day, u)]).sort_values("recv_ms"))
            d = self.day[u][1]
            return d[(d.recv_ms > t0) & (d.recv_ms <= t1)]
        return None


def at_bar(h, instrument, bar):
    """Readings when a 15m bar (UTC open time) closes, plus what waiting for the spread would have done."""
    key = (instrument, bar)
    if key not in _CACHE:
        t = int(pd.Timestamp(bar).timestamp() * 1000) + 15 * MIN
        d = h.rows(instrument, t - HOUR, t + (WAIT + 5) * 1000)
        m = None
        if d is not None and len(d):
            gold = h.rows("GOLD", t - HOUR, t) if instrument != "GOLD" else None
            m = metrics(d, gold, t)
            if m and m["wide"]:  # the first moment within WAIT seconds when the spread is normal again
                m["wait_shift"], mid0 = None, None
                for s in range(0, WAIT + 1, 5):
                    x = d[(d.recv_ms > t + s * 1000 - 10_000) & (d.recv_ms <= t + s * 1000) & (d.bid > 0) & (d.ask > 0)]
                    if not len(x):
                        continue
                    mid = float(x.bid.iloc[-1] + x.ask.iloc[-1]) / 2
                    mid0 = mid if mid0 is None else mid0
                    if (x.ask - x.bid).mean() <= WIDE * m["spread_normal"]:
                        m["wait_shift"] = mid - mid0
                        break
        if m is None:
            return None  # not cached: the recording may still arrive
        if len(_CACHE) > 5000:
            _CACHE.clear()
        _CACHE[key] = m
    return _CACHE[key]


class Gate:
    """What strategies15.simulate asks before each entry. block=False only marks the trades."""
    def __init__(self, h, instrument, p, block, start=None, end=None):
        self.h, self.u, self.p, self.block, self.skipped = h, instrument, p, block, []
        self.days = set(h.days(instrument))
        self.lo, self.hi = pd.Timestamp(start or "1900"), pd.Timestamp(end or "2100") + pd.Timedelta(days=1)

    def __call__(self, i, bar, side):
        """(take, entry price shift, columns for the trade)"""
        day = f"{bar + pd.Timedelta(hours=5.5):%Y-%m-%d}"
        if day not in self.days or not self.lo <= bar <= self.hi:
            return True, 0.0, tags(verdict(None, side, self.p))
        m = at_bar(self.h, self.u, bar)
        v = verdict(m, side, self.p)
        why = "" if v["ok"] else f"order flow {v['text']}"
        shift = 0.0
        if self.block and v["ok"] and v["wide"]:
            shift = m.get("wait_shift")
            why = "spread stayed wide" if shift is None else ""
        if self.block and why:
            self.skipped.append((i, why, tags(v)))
            return False, 0.0, {}
        return True, float(shift or 0.0), tags(v)


def report(marked, blocked, skipped, days):
    """Side by side, on signals that had recorded order flow only."""
    from .strategies15 import pf
    def row(name, t):
        n = t["net_pnl"] if len(t) else pd.Series(dtype=float)
        return dict(name=name, trades=len(n), win=float((n > 0).mean() * 100) if len(n) else None, net=float(n.sum()),
                    avg=float(n.mean()) if len(n) else None, pf=float(pf(n)) if len(n) and (n < 0).any() else None)
    has = lambda t: t[t["of_ok"].notna()] if len(t) else t
    a, b = has(marked), has(blocked)
    checks = []
    for k, label in CHECKS.items():
        for sign, word in (("+", "agrees"), ("-", "against")):
            x = a[a["of_checks"].str.contains(sign + label, regex=False)] if len(a) else a
            if len(x):
                checks.append(row(f"{label}: {word}", x))
    return dict(days=days, compare=[row("Without order flow", a), row("With order flow", b), row("Skipped signals (what they would have made)", skipped)],
                checks=checks, skipped=skipped.sort_values("signal_time", ascending=False) if len(skipped) else [])

"""Live per-tick paper trading ("live" signal mode).

The gold price factor (ATR + volume + Z-score) is recalculated from the live MCX feed. Every other factor is end of day or
monthly data: it is taken from the last finished day and only changes when new data arrives (the background sentiment).
When the score qualifies and holds for the confirmation time, a paper trade is punched at the live bid / ask at once.

This is NOT what the daily backtest tests (decide on the close, fill at the next open). Paper only: no orders are sent.
Nothing static is downloaded per tick: the history is rebuilt at most once a minute from data that is already cached.
"""
import threading
import time

import numpy as np
import pandas as pd

from . import binance, features, journal, mcx_live as ml, store, upstox
from .config import DEFAULT_PARAMS, FACTORS

LOCK = threading.RLock()  # guards the saved session: a step must never write back a session that was just stopped
DEFAULT_RULES = dict(confirm_seconds=60, reentry_minutes=15, max_entries_per_day=3)
REFRESH = 60  # seconds between rebuilds of the history
STALE_DAYS = 4  # no new entries when the end of day data is older than this


def market_open(now):
    t = now + upstox.IST
    return t.dayofweek < 5 and 9 * 60 <= t.hour * 60 + t.minute < 23 * 60 + 30


def load_base(sess, p):
    """Everything that does not change tick by tick."""
    now = ml._now()
    today = now.normalize()
    gold_usd, raw, minfo = ml.macro()
    sig = ml.signal_frame(gold_usd, raw, p)  # finished days only
    b15 = upstox.klines(upstox.PREFIX + sess["underlying"], update=True)
    d = binance.resample(b15, "1d")[ml.OHLCV]
    d = d[d.index < today]
    return dict(day=today, at=time.time(), sig=sig, d=d, raw=raw, macro=minfo, b15=b15)


def today_bar(base, stream, price, now):
    """Today's MCX bar so far: the exchange's own day bar from the feed, else the 15m candles plus the live price."""
    today = now.normalize()
    dd = getattr(stream, "day", None)
    if dd and dd.get("open") and (pd.Timestamp(dd["ts"], unit="s") + upstox.IST).normalize() == today:
        return [dd["open"], max(dd["high"], price), min(dd["low"], price), price, float(dd["volume"] or 0.0)]
    part = base["b15"][base["b15"].index >= today]
    if len(part):
        return [part["Open"].iloc[0], max(part["High"].max(), price), min(part["Low"].min(), price), price, part["Volume"].sum()]
    return [price, price, price, price, 0.0]


def live_score(base, p, bar):
    """The score now. The price factor uses today's live bar; the others stay at the last finished day's reading.
    The signal is built on rupee-converted gold, so today's MCX move and volume are applied to that series as ratios."""
    sig, d = base["sig"], base["d"]
    prev = sig[sig["score"].notna()].iloc[-1]
    s_day = prev.name
    ref = d[d.index <= s_day]
    if ref.empty:
        ref = d
    mcx_close = float(ref["Close"].iloc[-1])
    n = int(p["vol_window"])
    mcx_vol, conv_vol = float(ref["Volume"].tail(n).mean()), float(sig["Volume"].loc[:s_day].tail(n).mean())
    k = float(prev["Close"]) / mcx_close
    o, h, l, c, v = bar
    row = [o * k, h * k, l * k, c * k, conv_vol * (v / mcx_vol) if mcx_vol > 0 else 0.0]
    keep = int(max(p["win_tech"], p["atr_baseline"] + p["atr_period"], p["vol_window"])) + 80
    hist = sig.loc[:s_day, ml.OHLCV].tail(keep)
    df = pd.concat([hist, pd.DataFrame([row], columns=ml.OHLCV, index=[base["day"]])])
    t = features.build_features(df, base["raw"], p).iloc[-1]
    num = den = 0.0
    factors = {}
    for key in FACTORS:
        src = t if key == "tech" else prev
        s = src.get(f"sig_{key}", np.nan)
        w = features.weight(p, key)
        if pd.notna(s):
            num, den = num + w * s, den + w
        factors[key] = dict(signal=None if pd.isna(s) else float(s), z=_f(src.get(f"z_{key}")), raw=_f(src.get(f"raw_{key}")),
                            weight=w, live=key == "tech")
    score = num / den if den and pd.notna(t.get("sig_tech")) else np.nan
    for key, x in factors.items():
        x["adds"] = x["weight"] * x["signal"] / den if den and x["signal"] is not None else 0.0
    return dict(score=float(score), factors=factors, prev=prev, signal_day=s_day,
                atr_expanding=bool(t.get("atr_expanding", 0)), vol_expanding=bool(t.get("vol_expanding", 0)))


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def wanted(p, sc):
    """+1 buy, -1 sell short, 0 nothing, after the score threshold and the (end of day) volume and regime filters."""
    s, prev = sc["score"], sc["prev"]
    if s != s:
        return 0, "no score yet"
    side = 1 if s >= p["entry_threshold"] else -1 if p["allow_short"] and s <= -p["entry_threshold"] else 0
    if not side:
        return 0, f"score {s:+.3f} is below the entry level {p['entry_threshold']:+.2f}"
    if (p["use_rvol"] or p["use_vdu"]) and not bool(prev.get("vol_ok_long" if side > 0 else "vol_ok_short", True)):
        return 0, "blocked by the volume filter"
    if p["use_regime"] and "rg_trend" in prev:
        conf = prev.get("rg_confirm_up" if side > 0 else "rg_confirm_dn", False)
        if features.regime_gate(float(prev["rg_trend"]), bool(prev["rg_hivol"]), bool(conf), side, s, {**p}) <= 0:
            return 0, "blocked by the regime filter"
    return side, "entry condition met"


def _fill_info(costs, price, bid, ask, side, stream=None, lots=1.0):
    """Buy at the ask, sell at the bid; when Upstox depth is available & auto_slippage is enabled, walk the order book."""
    if costs.get("auto_slippage") and stream is not None:
        book = getattr(stream, "depth_sell" if side > 0 else "depth_buy", None)
        if book:
            est = stream.estimate_fill(side, max(float(lots or 1.0), 1.0))
            if est["vwap"] and est["vwap"] == est["vwap"]:
                return float(est["vwap"]), "upstox_depth", float(est["slippage_bps"])
    q = ask if side > 0 else bid
    px = q if q == q and q and q > 0 else price + side * costs["spread"] / 2
    bps = float(costs.get("slippage_bps") or 0.0)
    return float(px + side * px * bps / 1e4), "l1_plus_bps", bps


def _fill(costs, price, bid, ask, side, stream=None, lots=1.0):
    """Buy at the ask, sell at the bid (the spread is paid there); without a quote, half the preset spread. Plus slippage."""
    return _fill_info(costs, price, bid, ask, side, stream=stream, lots=lots)[0]


def _charges(costs, px, q, side):
    pct = costs["pct_buy"] if side > 0 else costs["pct_sell"]
    return px * q * pct / 100 + q / costs["lot_size"] * costs["commission_per_lot"] + costs["fixed_per_order"]


def _equity(sess):
    return sess["capital"] + sum(t["net_pnl"] for t in sess["live"]["trades"])


def brake(sess, p, now):
    """Risk brakes on the paper account: (size multiplier, reasons)."""
    tr = sess["live"]["trades"]
    streak = 0
    for t in reversed(tr):
        if t["net_pnl"] >= 0:
            break
        streak += 1
    eq = sess["capital"] + np.cumsum([0.0] + [t["net_pnl"] for t in tr])
    return features.risk_brake(p, streak, float(eq[-1]), float(eq.max()), (now + upstox.IST).normalize())


def size(sess, p, fill, atr, mult=1.0):
    lot = p["lot_units"]
    if p.get("fixed_lots"):
        return float(np.floor(float(p["fixed_lots"]) * mult + 1e-9)) * lot  # a brake below 1 lot skips
    eq = _equity(sess)
    base = float(p.get("deployed_capital") or 0) or eq
    q = base * p["risk_pct"] / 100 / max(p["sl_atr_mult"] * atr, 1e-9) if p["sizing_mode"] == "risk" else base * p["alloc_pct"] / 100 / fill
    q = min(q, eq * p["max_leverage"] / fill) * mult
    return float(np.floor(q / lot + 1e-9) * lot)


def open_trade(sess, p, side, price, bid, ask, atr, sc, now, stream=None):
    est_fill = _fill(sess["costs"], price, bid, ask, side, stream=stream, lots=1.0)
    mult, cut = brake(sess, p, now)
    q = size(sess, p, est_fill, atr, mult)
    if q <= 0:
        return None
    lots = q / p["lot_units"]
    fill, fill_source, slip_bps = _fill_info(sess["costs"], price, bid, ask, side, stream=stream, lots=lots)
    dist, tp_dist, _ = features.risk_distances(p, atr)
    pos = dict(side="Long" if side > 0 else "Short", qty=q, lots=lots, entry_time=now.isoformat(timespec="seconds"),
               entry_price=fill, trigger_price=float(price), bid=_f(bid), ask=_f(ask), atr=float(atr),
               stop=fill - side * dist if p["use_sl"] else None, target=fill + side * tp_dist if p["use_tp"] else None,
               risk=q * dist, entry_cost=_charges(sess["costs"], fill, q, side), entry_score=sc["score"],
               signal_day=f"{sc['signal_day']:%Y-%m-%d}", factors=sc["factors"], atr_expanding=sc["atr_expanding"],
               vol_expanding=sc["vol_expanding"], best=float(price), worst=float(price),
               fill_source=fill_source, entry_slippage_bps=slip_bps)
    pos["why"] = _why(p, sc, side) + ("; " + "; ".join(cut) if cut else "")
    sess["live"]["position"] = pos
    day = f"{(now + upstox.IST):%Y-%m-%d}"
    n = sess["live"]["entries"]
    sess["live"]["entries"] = dict(day=day, count=(n.get("count", 0) if n.get("day") == day else 0) + 1)
    return pos


def _why(p, sc, side):
    parts = [f"{FACTORS[k]['label']} {x['signal']:+.2f}{' (live)' if x['live'] else ''}"
             for k, x in sc["factors"].items() if x["weight"] and x["signal"] is not None]
    return (f"score {sc['score']:+.3f} {'>=' if side > 0 else '<='} {side * p['entry_threshold']:+.2f}: " + "; ".join(parts))


def close_trade(sess, p, price, bid, ask, reason, now, score, stream=None):
    pos = sess["live"]["position"]
    sgn = 1 if pos["side"] == "Long" else -1
    fill, fill_source, slip_bps = _fill_info(sess["costs"], price, bid, ask, -sgn, stream=stream, lots=pos["lots"])
    q, entry = pos["qty"], pos["entry_price"]
    days = max((now.normalize() - pd.Timestamp(pos["entry_time"]).normalize()).days, 0)
    rate = sess["costs"]["financing_long_pct" if sgn > 0 else "financing_short_pct"]
    cost = pos["entry_cost"] + _charges(sess["costs"], fill, q, -sgn) + q * entry * rate / 100 * days / 365
    net = sgn * q * (fill - entry) - cost
    gross = sgn * q * (price - pos["trigger_price"])
    t = dict(entry_date=pos["entry_time"], exit_date=now.isoformat(timespec="seconds"), side=pos["side"], qty=q, lots=pos["lots"],
             entry_price=entry, exit_price=fill, bars=days, exit_reason=reason, gross_pnl=gross, charges=gross - net, net_pnl=net,
             r_multiple=net / pos["risk"] if pos["risk"] > 0 else None, entry_score=pos["entry_score"], exit_score=_f(score),
             trigger_price=pos["trigger_price"], exit_trigger_price=float(price), stop=pos["stop"], target=pos["target"],
             atr=pos["atr"], why=pos["why"], fill_source=fill_source, exit_slippage_bps=slip_bps)
    st = sess["live"]
    st["trades"].append(t)
    st["position"] = None
    st["last_exit"] = now.isoformat(timespec="seconds")
    if reason in ("Stop loss", "Take profit") and p["cooldown_bars"]:
        st["cooldown_until"] = f"{np.busday_offset((now + upstox.IST).date(), int(p['cooldown_bars']), roll='forward')}"
    return t


def entry_blocks(sess, p, rules, now, signal_day, atr=None):
    """Reasons why a qualifying signal must not be punched right now."""
    st, out = sess["live"], []
    if atr is not None:
        sl, _, ok = features.risk_distances(p, atr)
        if not ok:
            out.append(f"stop loss {sl:,.0f} points is wider than the max {p['max_sl_points']:,.0f} points: signal skipped")
    today = (now + upstox.IST).normalize()
    if st.get("cooldown_until") and today <= pd.Timestamp(st["cooldown_until"]):
        out.append(f"cooldown after a stop / target until {pd.Timestamp(st['cooldown_until']):%d %b}")
    if st.get("last_exit"):
        left = rules["reentry_minutes"] * 60 - (now - pd.Timestamp(st["last_exit"])).total_seconds()
        if left > 0:
            out.append(f"waiting {left / 60:.0f} min after the last exit")
    m, cut = brake(sess, p, now)
    if m <= 0:
        out.append("risk brake: " + "; ".join(cut))
    if st.get("manual_block") == f"{signal_day:%Y-%m-%d}":
        out.append("closed by hand on this signal: no new entry until the next daily signal")
    n = st["entries"]
    if n.get("day") == f"{today:%Y-%m-%d}" and n.get("count", 0) >= rules["max_entries_per_day"]:
        out.append(f"daily limit of {rules['max_entries_per_day']} entries reached")
    if (now.normalize() - signal_day).days > STALE_DAYS:
        out.append(f"end of day data is old (last {signal_day:%d %b})")
    return out


class Engine:
    """One per running session. step() is called by the trader's worker for the newest price."""

    def __init__(self, sess):
        self.sess = sess  # this engine is the only writer of the running session, so it keeps it in memory
        self.base, self.pending, self.base_error, self.save_error = None, None, "", ""
        self.stopped, self._dirty, self._saved = False, False, 0.0
        self.manual_close = False

    def stop(self):
        with LOCK:  # after this no step can write the session back
            self.stopped = True

    def request_close(self):
        """Close the open paper position at the next step (right away, whatever the score or the stop say)."""
        self.manual_close = True

    def step(self, stream):
        """Returns (snapshot, events). events: list of ('open' | 'close', trade dict)."""
        sess = self.sess
        p = {**DEFAULT_PARAMS, **sess["params"], "use_hmm_gate": False}
        rules = {**DEFAULT_RULES, **(sess.get("rules") or {})}
        now = ml._now()
        b = self.base
        if b is None or b["day"] != now.normalize() or time.time() - b["at"] > REFRESH:
            try:
                self.base, self.base_error = load_base(sess, p), ""
            except Exception as e:  # keep the history already held; a new day without it cannot be scored
                self.base_error = journal.mask(f"{type(e).__name__}: {e}")[:250]
                if b is None or b["day"] != now.normalize():
                    raise
                b["at"] = time.time()
        b = self.base
        live = ml.last_price(stream)
        price = live if live is not None else float(b["d"]["Close"].iloc[-1])
        bid, ask = getattr(stream, "bid", np.nan), getattr(stream, "ask", np.nan)
        bar = today_bar(b, stream, price, now)
        sc = live_score(b, p, bar)
        atr_s = ml._atr(b["d"], p["atr_period"]).dropna()
        atr = float(atr_s.iloc[-1])
        side, why = wanted(p, sc)
        trading = live is not None and market_open(now)
        events, blocks = [], []
        with LOCK:
            if self.stopped:
                return None, []
            st = sess.setdefault("live", dict(position=None, trades=[], entries={}, last_exit=None, cooldown_until=None))
            before = repr(st)
            pos = st["position"]
            if self.manual_close:
                self.manual_close = False
                if pos is not None:
                    events.append(("close", close_trade(sess, p, price, bid, ask, "Manual close", now, sc["score"], stream=stream)))
                    st["manual_block"] = f"{sc['signal_day']:%Y-%m-%d}"  # no new entry on the signal you just overruled
                    self.pending, pos = None, None
            if pos is not None and trading:
                sgn = 1 if pos["side"] == "Long" else -1
                pos["best"] = max(pos["best"], price) if sgn > 0 else min(pos["best"], price)
                pos["worst"] = min(pos["worst"], price) if sgn > 0 else max(pos["worst"], price)
                reason = ("Stop loss" if pos["stop"] and sgn * (price - pos["stop"]) <= 0 else
                          "Take profit" if pos["target"] and sgn * (price - pos["target"]) >= 0 else None)
                s = sc["score"]
                if reason is None and s == s and sgn * s <= p["exit_threshold"] and side != sgn:
                    if self._held(("exit", sgn), rules["confirm_seconds"]):
                        reason = "Signal"
                elif reason is None:
                    self.pending = None
                if reason:
                    events.append(("close", close_trade(sess, p, price, bid, ask, reason, now, s, stream=stream)))
                    self.pending = None
            elif pos is None and trading and side:
                blocks = entry_blocks(sess, p, rules, now, sc["signal_day"], atr)
                if blocks:
                    self.pending = None
                elif self._held(("entry", side), rules["confirm_seconds"]):
                    new = open_trade(sess, p, side, price, bid, ask, atr, sc, now, stream=stream)
                    if new:
                        events.append(("open", new))
                    else:
                        blocks = ["too little paper capital for one lot"]
                    self.pending = None
            else:
                self.pending = None
            self._dirty = self._dirty or repr(st) != before
            if self._dirty and (events or self.save_error or time.time() - self._saved > 5):
                try:
                    store.set_session(sess, ml.SESSION)
                    self._dirty, self._saved, self.save_error = False, time.time(), ""
                except Exception as e:  # the trade stands; saving is retried at the next step
                    self.save_error = journal.mask(f"session not saved yet: {type(e).__name__}: {e}")[:250]
            snap = self._snapshot(sess, p, rules, b, stream, now, price, live, bar, sc, atr, side, why, blocks, trading)
        return snap, events

    def _held(self, what, seconds):
        """True once the same condition has been true without a break for `seconds`."""
        if self.pending is None or self.pending[0] != what:
            self.pending = (what, time.time())
        return time.time() - self.pending[1] >= seconds

    def _snapshot(self, sess, p, rules, b, stream, now, price, live, bar, sc, atr, side, why, blocks, trading):
        """The same shape as mcx_live.snapshot, so the dashboard, records and API work unchanged."""
        st = sess["live"]
        today = now.normalize()
        f = b["d"].copy()
        if market_open(now) or live is not None:
            f.loc[today] = bar
        f["ATR"] = ml._atr(f, p["atr_period"])
        s = b["sig"]["score"].reindex(f.index)
        s.loc[f.index[-1]] = sc["score"]
        f["score"], f["signal_day"] = s, f.index
        trades = [dict(t, entry_date=pd.Timestamp(t["entry_date"]), exit_date=pd.Timestamp(t["exit_date"])) for t in st["trades"]]
        closed = pd.DataFrame(trades)
        position, stop, target = None, None, None
        rows = list(trades)
        if st["position"]:
            x = st["position"]
            sgn = 1 if x["side"] == "Long" else -1
            position = dict(x, entry_date=pd.Timestamp(x["entry_time"]), live_price=price,
                            unrealised_pnl=sgn * x["qty"] * (price - x["entry_price"]))
            stop, target = x["stop"], x["target"]
            rows.append(dict(entry_date=position["entry_date"], exit_date=now, side=x["side"], qty=x["qty"], entry_price=x["entry_price"],
                             exit_price=price, exit_reason="End of test", net_pnl=position["unrealised_pnl"]))
        first = pd.Timestamp(sess["started"]).normalize() - pd.Timedelta(days=1)
        eq = pd.Series({first: float(sess["capital"])})
        total = float(sess["capital"])
        for t in trades:
            total += t["net_pnl"]
            eq.loc[t["exit_date"].normalize()] = total
        eq = eq.sort_index()
        pend = None
        if self.pending:
            pend = dict(what=self.pending[0][0], side="Long" if self.pending[0][1] > 0 else "Short",
                        seconds_left=max(rules["confirm_seconds"] - (time.time() - self.pending[1]), 0))
        s_ = sc["score"]
        if position:
            nxt = (f"Holding the {position['side'].lower()}: stop and target checked on every tick, signal exit when the live score "
                   f"{'falls to' if position['side'] == 'Long' else 'rises to'} the exit level. Score now {s_:+.3f}.")
        elif not trading:
            nxt = f"Waiting for live MCX prices (market 09:00-23:30 IST and a valid Upstox token). Score at the last price {s_:+.3f}."
        elif blocks:
            nxt = f"No entry: {', '.join(blocks)}. Score {s_:+.3f}."
        elif pend:
            nxt = f"{pend['side']} signal (score {s_:+.3f}): paper trade in {pend['seconds_left']:.0f} s if it holds."
        else:
            nxt = f"Flat: {why}. Score {s_:+.3f}."
        info = dict(score=s_, side=side, why=why, blocks=blocks, pending=pend, rules=rules, trading=trading,
                    signal_day=sc["signal_day"], factors=sc["factors"], atr=atr, atr_expanding=sc["atr_expanding"],
                    vol_expanding=sc["vol_expanding"], history_error=self.base_error,
                    entries_today=st["entries"].get("count", 0) if st["entries"].get("day") == f"{(now + upstox.IST):%Y-%m-%d}" else 0)
        return dict(mode="live", feat=f, sig=b["sig"], macro=b["macro"], stream=stream, started=pd.Timestamp(sess["started"]),
                    underlying=sess["underlying"], symbol=f"{upstox.PREFIX}{sess['underlying']} live", params=p, late_days=[],
                    price=dict(price=price, bid=getattr(stream, "bid", np.nan), ask=getattr(stream, "ask", np.nan),
                               source="websocket" if live is not None else "last bar"),
                    res=dict(trades=pd.DataFrame(rows)), position=position, closed=closed, stop=stop, target=target, equity=eq,
                    next=nxt, info=info)


# ---------------------------------------------------------------- records
def record(sess, snap, events):
    """Trades and their exact details, and the live score whenever it changes."""
    sid, u, info, now = sess["started"], sess["underlying"], snap["info"], ml._now()
    for kind, t in events:
        entry = t["entry_time"] if kind == "open" else t["entry_date"]
        keys = ("side", "qty", "lots", "entry_price", "trigger_price", "stop", "target", "atr", "entry_score", "why")
        d = {k: t.get(k) for k in keys} if kind == "open" else {k: v for k, v in t.items() if k not in ("entry_date", "exit_date")}
        if kind == "close":
            d["exit_date"] = pd.Timestamp(t["exit_date"])
        d.update(entry_date=pd.Timestamp(entry), session=sid, underlying=u, status="open" if kind == "open" else "closed",
                 time=pd.Timestamp(entry), updated=now)
        journal.record("trades", d, key=f"{sid}|{u}|{t['side']}|{pd.Timestamp(entry)}")
        if kind == "open":
            journal.activity("PAPER TRADE OPENED", session=sid, underlying=u, side=t["side"], lots=t["lots"], price=t["entry_price"],
                             stop=t["stop"], target=t["target"], score=t["entry_score"], why=t["why"])
        else:
            journal.activity("PAPER TRADE CLOSED", session=sid, underlying=u, side=t["side"], lots=t["lots"], price=t["exit_price"],
                             reason=t["exit_reason"], net_pnl=t["net_pnl"], score=t["exit_score"])
    key = (round(info["score"], 4), info["side"])
    return key


def log_signal(sess, snap, at):
    info, p = snap["info"], snap["params"]
    journal.record("signals", dict(session=sess["started"], underlying=sess["underlying"], signal_day=at.normalize(),
                                   score=info["score"], first_seen=at, time=at, price=snap["price"]["price"],
                                   entry_threshold=p["entry_threshold"], exit_threshold=p["exit_threshold"],
                                   factors={k: dict(raw=x["raw"], z=x["z"], signal=x["signal"], used=x["weight"] > 0,
                                                    weight=x["weight"], live=x["live"]) for k, x in info["factors"].items()}))


# ---------------------------------------------------------------- views
def checklist(snap, sess, price):
    G, R, W, A = ml.GREEN, ml.RED, ml.GREY, ml.AMBER
    p, info, st_ = snap["params"], snap["info"], snap["stream"].status()
    pos = snap["position"]
    want = (1 if pos["side"] == "Long" else -1) if pos else (info["side"] or 1)
    frows = []
    for k, x in info["factors"].items():
        on = x["weight"] > 0
        v = x["signal"]
        frows.append({"": W if not on or not v else G if np.sign(v) == want else R,
                      "Factor": FACTORS[k]["label"] + (" · LIVE" if x["live"] else ""),
                      "Reading": "off" if not on else "no data" if v is None else "bullish" if v > 0 else "bearish" if v < 0 else "neutral",
                      "Raw value": x["raw"], "Z-score": x["z"], "Signal (-1..+1)": v, "Adds to score": x["adds"]})
    g = []

    def add(stage, check, now_, need, light):
        g.append({"": light, "Stage": stage, "Check": check, "Now": now_, "Needed": need})

    add("Feed", "Upstox websocket", "connected" if st_["connected"] else f"down ({st_['error'] or 'connecting'})", "connected",
        G if st_["connected"] else R)
    add("Feed", "Live price", "arriving" if info["trading"] else "no live trading price", "market open and fresh ticks",
        G if info["trading"] else R)
    add("Signal", "End of day data", f"up to {info['signal_day']:%a %d %b}", "latest finished day", G)
    add("Signal", "Live score", f"{info['score']:+.3f}",
        f">= {p['entry_threshold']:+.2f} to buy" + (f", <= {-p['entry_threshold']:+.2f} to short" if p["allow_short"] else ""),
        G if info["side"] else R)
    add("Signal", "ATR expanding / volume expanding", f"{'yes' if info['atr_expanding'] else 'no'} / {'yes' if info['vol_expanding'] else 'no'}",
        "each adds a third to the price factor", G if info["atr_expanding"] or info["vol_expanding"] else W)
    if pos is None:
        add("Filter", "Entry limits", ", ".join(info["blocks"]) or f"clear ({info['entries_today']} entries today)",
            f"max {info['rules']['max_entries_per_day']} a day, {info['rules']['reentry_minutes']} min apart",
            R if info["blocks"] else G)
        pend = info["pending"]
        add("Filter", "Confirmation", f"{pend['seconds_left']:.0f} s left" if pend else "not counting",
            f"signal holds {info['rules']['confirm_seconds']} s", A if pend else W)
        add("Position", "Position slot", "flat: free for an entry", "flat", G)
    else:
        sgn = 1 if pos["side"] == "Long" else -1
        add("Position", "Position slot", f"holding {pos['side'].lower()}", "flat", W)
        ex = sgn * info["score"] <= p["exit_threshold"]
        add("Exit", "Signal exit", f"score {info['score']:+.3f}", f"exit when {'<=' if sgn > 0 else '>='} {sgn * p['exit_threshold']:+.2f}",
            A if ex else G)
        if snap["stop"]:
            add("Exit", "Stop loss", f"{price or snap['price']['price']:,.0f} vs {snap['stop']:,.0f}", "price stays on the safe side", G)
        if snap["target"]:
            add("Exit", "Take profit", f"{price or snap['price']['price']:,.0f} vs {snap['target']:,.0f}", "reached = book profit", W)
    gdf = pd.DataFrame(g)
    if pos is not None:
        verdict = (G, f"Holding the {pos['side'].lower()}")
    elif not info["trading"]:
        verdict = (R, "Cannot trade: no live price")
    elif info["blocks"] or not info["side"]:
        verdict = (R, "No entry: " + (", ".join(info["blocks"]) or info["why"]))
    else:
        verdict = (A, f"{'Buy' if info['side'] > 0 else 'Short'} signal: confirming")
    return pd.DataFrame(frows), gdf, verdict


def position_details(snap, sess, price):
    pos = snap["position"]
    if pos is None:
        return None
    p = snap["params"]
    if price is None or price != price:
        price = snap["price"]["price"]
    sgn = 1 if pos["side"] == "Long" else -1
    q, entry, risk = pos["qty"], pos["entry_price"], pos["risk"]
    pnl = sgn * q * (price - entry)
    r_ = (lambda x: x / risk) if risk else (lambda x: 0.0)
    stop, target = pos["stop"], pos["target"]
    ist = pos["entry_date"] + upstox.IST
    spec = sess.get("contract_spec") or {}
    gpl = spec.get("grams_per_lot")
    size_txt = f"{pos['lots']:g} lot(s) = {pos['lots'] * gpl:g} g ({q:g} quote units)" if gpl else f"{pos['lots']:g} lot(s) = {q:g} x 10 g"
    fill_note = ("Upstox depth VWAP" if pos.get("fill_source") == "upstox_depth" else "spread and slippage included")
    if pos.get("entry_slippage_bps") is not None:
        fill_note += f", {pos['entry_slippage_bps']:.2f} bp impact"
    rows = [
        ("Contract", snap["stream"].status().get("contract") or sess["underlying"]), ("Side", pos["side"]),
        ("Size", size_txt), ("Entered", f"{ist:%a %d %b %Y %H:%M:%S} IST"),
        ("Signal price", f"Rs {pos['trigger_price']:,.2f} (bid {pos['bid'] or 0:,.0f} / ask {pos['ask'] or 0:,.0f})"),
        ("Entry price", f"Rs {entry:,.2f} ({fill_note})"),
        ("Why", pos["why"]), ("Last traded price", f"Rs {price:,.2f}"),
        ("Unrealised P&L", f"Rs {pnl:+,.0f} = {r_(pnl):+.2f} R"),
        ("Stop loss", "off" if not stop else f"Rs {stop:,.0f} = entry {'-' if sgn > 0 else '+'} {p['sl_atr_mult']} x ATR {pos['atr']:,.0f}"),
        ("Take profit", "off" if not target else f"Rs {target:,.0f} = {p['tp_rr']} x the stop distance" + (f", capped at {p['max_tp_points']:,.0f} points" if p.get("max_tp_points") else "")),
        ("Risk at entry (1 R)", f"Rs {risk:,.0f}"), ("Entry charges", f"Rs {pos['entry_cost']:,.0f}"),
        ("Best / worst price", f"Rs {pos['best']:,.0f} / Rs {pos['worst']:,.0f}"),
    ]
    return dict(table=pd.DataFrame(rows, columns=["Open position", "Value"]), stop=stop, target=target, entry=entry,
                best=pos["best"], worst=pos["worst"], pnl=pnl, r=r_(pnl), side=pos["side"])

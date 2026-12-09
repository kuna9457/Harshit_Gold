"""Gold MCX live paper trading of the DAILY strategy (the Backtest tab's strategy) on real MCX futures prices from Upstox.

Signal: the sidebar strategy's daily score, built exactly as in the backtest: rupee-converted gold (GC=F x USDINR x duty)
        plus the macro data. Day D's score needs day D's COMEX close (about 22:00 UTC, 03:30 IST next morning), so it is
        ready before MCX opens at 09:00 IST on D+1 and is acted on at that open, as in the backtest.
Prices: the real MCX front-month futures from Upstox (continuous, rolled 10 days before expiry). Daily bars are built from
        15m candles; today's bar is completed from the live quote. Stops and targets use the real MCX ATR and live price.
Each score is stored in the session the first time it is seen. Past decisions then never change when a data source
revises an old value, and a score that arrives after the MCX open is acted on one day later, never at a price that has
already gone.
Paper only: nothing is sent to the broker.
"""
import json
import threading
import time
from collections import deque

import numpy as np
import pandas as pd

from . import binance, data, engine, features, journal, mcx, store, ticks, upstox
from .config import DEFAULT_PARAMS

SESSION = "mcx"
# fallback price units in one lot when offline; live sessions read qty_multiplier directly from Upstox
LOT_UNITS = dict(upstox.FALLBACK_LOT_UNITS)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
MCX_CLOSE_UTC = pd.Timedelta(hours=18)  # 23:30 IST


def lot_units(underlying):
    return upstox.lot_units(underlying)


def _now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


# ---------------------------------------------------------------- session
def start(params, underlying, costs, capital, label, fixed_lots=None, mode="daily", rules=None,
          upstox_auto=False, upstox_meta=None):
    """fixed_lots: trade exactly this many lots every time (capital is then only the base for P&L %); None = size from
    capital with the strategy's sizing rule, rounded down to whole lots."""
    p = {k: v for k, v in params.items() if k in DEFAULT_PARAMS}
    if "max_leverage" in params and upstox_auto:
        p["max_leverage"] = float(params["max_leverage"])
    spec = upstox.contract_specs(underlying)
    lot = float(spec["qty_multiplier"])
    p["lot_units"] = lot
    if fixed_lots:
        p["fixed_lots"] = int(fixed_lots)
    s = dict(strategy=label, underlying=underlying, params=p, costs={**costs, "lot_size": float(lot)}, capital=float(capital),
             started=_now().isoformat(timespec="seconds"), scores={}, mode=mode, rules=rules or {},
             upstox_auto=bool(upstox_auto), contract_spec=spec, upstox_meta=upstox_meta or {})
    store.set_session(s, SESSION)
    journal.activity("session started", session=s["started"], underlying=underlying, strategy=label, capital=float(capital),
                     params=p, costs=s["costs"], mode=mode, rules=s["rules"], upstox_auto=bool(upstox_auto))
    return s


def get():
    return store.get_session(SESSION)


def stop():
    t = _TRADER.pop("t", None)
    if t is not None:
        t.stop()
    s = get()
    store.archive_session(SESSION)
    if s:
        journal.activity("session stopped", session=s["started"], underlying=s["underlying"])


# ---------------------------------------------------------------- macro data, kept fresh in the background
_DATA, _LOCK = {}, threading.Lock()


def _last_comex_close(now):
    """The most recent weekday COMEX settlement (22:15 UTC covers both summer and winter time)."""
    t = now.normalize() + pd.Timedelta(hours=22, minutes=15)
    if t > now:
        t -= pd.Timedelta(days=1)
    while t.dayofweek >= 5:
        t -= pd.Timedelta(days=1)
    return t


def _fetch(refresh):
    gold, raw, status = data.load_all(refresh=refresh)
    with _LOCK:
        _DATA.update(gold=gold, raw=raw, status=status, fetched=_now(), busy=False)


def macro():
    """(gold USD, raw macro data, info). Loads the cache at once; when a COMEX close has happened since the last
    download, or that day is still missing, it re-downloads in the background (every 20 minutes at most)."""
    if "gold" not in _DATA:
        _fetch(False)
        f = data.CACHE / "yf_GC_F.csv"
        with _LOCK:
            _DATA["fetched"] = pd.Timestamp(f.stat().st_mtime, unit="s") if f.exists() else pd.Timestamp(0)
            _DATA["tried"] = pd.Timestamp(0)
    now = _now()
    need = _last_comex_close(now)
    with _LOCK:
        stale = _DATA["fetched"] < need or _DATA["gold"].index[-1] < need.normalize()
        start_ = stale and not _DATA.get("busy") and now - _DATA["tried"] > pd.Timedelta(minutes=20)
        if start_:
            _DATA["busy"], _DATA["tried"] = True, now
    if start_:
        def job():
            try:
                _fetch(True)
            except Exception as e:
                with _LOCK:
                    _DATA["busy"], _DATA["error"] = False, f"{type(e).__name__}: {e}"[:200]
        threading.Thread(target=job, daemon=True, name="mcx-macro-refresh").start()
    with _LOCK:
        info = dict(last_day=_DATA["gold"].index[-1], fetched=_DATA["fetched"], updating=bool(_DATA.get("busy")),
                    stale=stale, error=_DATA.get("error"))
        return _DATA["gold"], _DATA["raw"], info


_SIG = {}


def signal_frame(gold_usd, raw, p):
    """The daily strategy on rupee-converted gold, as in the Backtest tab. Only finished days (before today UTC)."""
    key = (id(gold_usd), id(raw), json.dumps(p, sort_keys=True, default=str), _now().normalize())
    if _SIG.get("key") != key:
        conv = mcx.build_daily(gold_usd, raw["usdinr"], mcx.premium(), save=False)[OHLCV]
        conv = conv[conv.index < _now().normalize()]
        _SIG.update(key=key, feat=features.build_features(conv, raw, p))
    return _SIG["feat"]


# ---------------------------------------------------------------- real MCX prices
def daily_bars(underlying, stream):
    """Real MCX daily bars (UTC day = the IST trading day) from Upstox 15m candles, today's completed from the live quote.
    Also returns each day's first bar time (the open)."""
    b15 = upstox.klines(upstox.PREFIX + underlying, update=True)
    d = binance.resample(b15, "1d")[OHLCV]
    opens = b15.index.to_series().groupby(b15.index.normalize()).min()
    today = _now().normalize()
    live_px = last_price(stream)
    fb = stream.forming() if live_px is not None else None
    dd = getattr(stream, "day", None) if live_px is not None else None
    in_session = _now().dayofweek < 5 and _now() < today + MCX_CLOSE_UTC
    if dd and dd.get("open") and in_session and (pd.Timestamp(dd["ts"], unit="s") + upstox.IST).normalize() == today:
        # the exchange's own open / high / low for today, straight from the websocket feed
        d.loc[today] = [dd["open"], max(dd["high"], live_px), min(dd["low"], live_px), live_px, dd["volume"]]
        if today not in opens.index:
            opens.loc[today] = today + pd.Timedelta(hours=3, minutes=30)
    elif live_px is not None and in_session:
        part = b15[b15.index >= today]
        hi = [part["High"].max()] if len(part) else []
        lo = [part["Low"].min()] if len(part) else []
        if fb is not None:
            hi.append(fb["high"]); lo.append(fb["low"])
        o = part["Open"].iloc[0] if len(part) else (fb["open"] if fb else live_px)
        d.loc[today] = [o, max(hi + [live_px]), min(lo + [live_px]), live_px, part["Volume"].sum() if len(part) else 0.0]
        if today not in opens.index:
            opens.loc[today] = fb["start"] if fb else _now()
    elif today not in d.index:
        # no live feed: today's bar from the 15m candles Upstox has closed so far (so an open position stays visible)
        part = b15[b15.index >= today]
        if len(part):
            d.loc[today] = [part["Open"].iloc[0], part["High"].max(), part["Low"].min(), part["Close"].iloc[-1], part["Volume"].sum()]
            opens.loc[today] = part.index[0]
    return d.sort_index(), opens.sort_index()


def last_price(stream):
    """The last traded price from the live feed (exchange stops and targets trigger on trades), else the mid, else None."""
    if stream is None or not stream.fresh():
        return None
    return stream.last if stream.last == stream.last else stream.mid


def capital_for_lots(p, underlying, lots, price):
    """The capital at which the strategy's own sizing rule would buy `lots` lots at `price`, rounded up to Rs 1,000.
    Allocation sizing: lots x lot value / min(allocation, leverage cap). Risk sizing: lots x lot units x stop distance /
    risk %, with the stop = stop multiple x today's real MCX ATR (and never below what the leverage cap allows)."""
    units = lots * lot_units(underlying)
    notional = units * price
    need = notional / max(p["max_leverage"], 1e-9)
    if p["sizing_mode"] == "allocation":
        need = max(need, notional / max(p["alloc_pct"] / 100, 1e-9))
        stop_dist = None
    else:
        d = binance.resample(upstox.klines(upstox.PREFIX + underlying, update=False), "1d")
        stop_dist = p["sl_atr_mult"] * float(_atr(d, p["atr_period"]).dropna().iloc[-1])
        need = max(need, units * stop_dist / max(p["risk_pct"] / 100, 1e-9))
    return float(np.ceil(need / 1000) * 1000), stop_dist


def _atr(d, n):
    pc = d["Close"].shift(1)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(int(n)).mean()  # same as features.build_features


def stamp_scores(sess, sig, now):
    """Notes each daily score and when it was first seen. Needs no Upstox data, so an expired token cannot make it late."""
    scores = sess.setdefault("scores", {})
    fresh = sig["score"].dropna()
    fresh = fresh[fresh.index >= pd.Timestamp(sess["started"]).normalize() - pd.Timedelta(days=7)]
    added = False
    for t, v in fresh.items():
        k = f"{t:%Y-%m-%d}"
        if k not in scores:
            scores[k] = [float(v), now.isoformat(timespec="seconds")]
            added = True
    return added


# ---------------------------------------------------------------- the snapshot the tab shows
def snapshot(sess):
    p = {**DEFAULT_PARAMS, **sess["params"], "use_hmm_gate": False}
    u = sess["underlying"]
    started = pd.Timestamp(sess["started"])
    now = _now()
    stream = ticks.get_stream(upstox.PREFIX + u)
    gold_usd, raw, minfo = macro()
    sig = signal_frame(gold_usd, raw, p)
    d, opens = daily_bars(u, stream)

    # 1. scores: freeze each one the first time it is seen (from a week before the start on)
    if stamp_scores(sess, sig, now):
        store.set_session(sess, SESSION)
    scores = sess["scores"]
    sc = sig["score"].copy()
    seen = pd.Series(pd.NaT, index=sc.index, dtype="datetime64[ns]")
    for k, (v, ts) in scores.items():
        t = pd.Timestamp(k)
        if t in sc.index:
            sc.loc[t], seen.loc[t] = v, pd.Timestamp(ts)

    # 2. one frame for the engine: real MCX OHLC and ATR, the strategy's columns from the signal frame
    f = d.copy()
    f["ATR"] = _atr(f, p["atr_period"])
    extra = [c for c in sig.columns if c not in OHLCV + ["ATR", "score"]]
    pos_ = sig.index.searchsorted(f.index, side="right") - 1  # the latest signal day at or before each MCX day
    ok = pos_ >= 0
    for c in extra:
        col = sig[c].to_numpy()
        f[c] = pd.Series(np.where(ok, col[np.clip(pos_, 0, None)], None), index=f.index).infer_objects()
    score = np.where(ok, sc.to_numpy()[np.clip(pos_, 0, None)], np.nan)
    seen_at = np.where(ok, seen.to_numpy()[np.clip(pos_, 0, None)], np.datetime64("NaT"))
    sig_day = np.where(ok, sig.index.to_numpy()[np.clip(pos_, 0, None)], np.datetime64("NaT"))
    # a score is used on MCX day D only if it was known before the next MCX open; otherwise it waits one day
    nxt_open = np.r_[opens.reindex(f.index).to_numpy()[1:], np.datetime64("NaT")]
    # (only for days the session trades on: before the start every score counts as known in time)
    late = ~pd.isna(seen_at) & ~pd.isna(nxt_open) & (seen_at > nxt_open) & (nxt_open >= np.datetime64(started))
    score[late] = np.nan
    # today's bar is still trading: no decision on it until it has closed
    if len(f) and f.index[-1] == now.normalize() and now < now.normalize() + MCX_CLOSE_UTC:
        score[-1] = np.nan
    f["score"] = score
    f["signal_day"] = sig_day

    # 3. replay the engine from the session start: the day before the first MCX open after the start is the first
    #    decision day (its signal was known before that open); one more day in front because the engine never decides on row 0
    opened = opens.reindex(f.index)
    k = int((opened >= started).to_numpy().argmax()) if (opened >= started).any() else len(f)
    s0 = max(k - 2, 0)
    run = f.iloc[s0:].copy()
    run.iloc[0, run.columns.get_loc("score")] = 0.0 if pd.isna(run["score"].iloc[0]) else run["score"].iloc[0]
    out = dict(feat=f, sig=sig, macro=minfo, stream=stream, started=started, underlying=u, symbol=f"{upstox.PREFIX}{u} daily",
               params=p, late_days=list(f.index[late]))
    lp = last_price(stream)
    out["price"] = (dict(price=lp, bid=stream.bid, ask=stream.ask, source="websocket") if lp is not None else
                    dict(price=float(f["Close"].iloc[-1]), bid=float("nan"), ask=float("nan"), source="last bar"))
    res = None
    if len(run) >= 2:
        try:
            res = engine.run_backtest(None, None, p, sess["costs"], sess["capital"], start=run.index[0], feat=run,
                                      with_gross=False, min_bars=2)
        except ValueError:
            res = None
    position, closed, stop_px, target_px = None, pd.DataFrame(), None, None
    if res is not None:
        tr = res["trades"]
        closed = tr
        if not tr.empty and tr["exit_reason"].iloc[-1] == "End of test":
            position, closed = tr.iloc[-1].to_dict(), tr.iloc[:-1]
            px = out["price"]["price"]
            sgn = 1 if position["side"] == "Long" else -1
            position["live_price"] = px
            position["unrealised_pnl"] = sgn * position["qty"] * (px - position["entry_price"])
            position["lots"] = position["qty"] / p["lot_units"]
            atr_prev = f["ATR"].loc[:position["entry_date"]]
            dist = p["sl_atr_mult"] * (atr_prev.iloc[-2] if len(atr_prev) > 1 else atr_prev.iloc[-1])
            stop_px = position["entry_price"] - sgn * dist if p["use_sl"] else None
            target_px = position["entry_price"] + sgn * features.risk_distances(p, dist / p["sl_atr_mult"])[1] if p["use_tp"] else None
    out.update(res=res, position=position, closed=closed, stop=stop_px, target=target_px,
               equity=res["curves"]["Strategy (net of charges)"] if res is not None else None)
    out["next"] = next_action(f, p, position)
    return out


def next_action(f, p, position):
    """What happens at the next MCX open, from the last day that has a usable score."""
    s = f["score"].dropna()
    if s.empty:
        return "Waiting for the first daily signal."
    day, v = s.index[-1], s.iloc[-1]
    row = f.loc[day]
    long_ok = v >= p["entry_threshold"] and bool(row.get("vol_ok_long", True))
    short_ok = p["allow_short"] and v <= -p["entry_threshold"] and bool(row.get("vol_ok_short", True))
    if position is None:
        what = ("buy" if long_ok else "sell short" if short_ok else
                f"no entry (needs {p['entry_threshold']:+.2f}" + (f" or {-p['entry_threshold']:+.2f} for a short)" if p["allow_short"] else ")"))
    elif position["side"] == "Long" and v <= p["exit_threshold"]:
        what = "exit the long"
    elif position["side"] == "Short" and v >= -p["exit_threshold"]:
        what = "exit the short"
    else:
        what = f"hold the {position['side'].lower()} (stop and target are checked on every live price)"
    sig_txt = f"score {v:+.2f} from the signal of {pd.Timestamp(row['signal_day']):%a %d %b}"
    last = f.index[-1]
    if pd.isna(f["score"].iloc[-1]) and day < last:
        # the newest MCX day has no usable score yet: it is still trading, or its COMEX close has not been downloaded
        return (f"Waiting for the signal of {last:%a %d %b}: it is ready after that day's COMEX close (about 03:30 IST) and "
                f"decides the next MCX open (09:00 IST). Latest known: {sig_txt}, which means: {what}.")
    return f"At the next MCX open (09:00 IST): {what} ({sig_txt}, decided at the MCX close of {day:%a %d %b})."


# ---------------------------------------------------------------- the trader: acts on websocket ticks, not on a timer
class Trader:
    """Runs the session from the Upstox websocket. Every tick is checked against the open position's stop and target at
    the moment it arrives, and the first tick of each MCX day carries out that day's entries and exits at the open.
    Only then is the session recalculated (in a worker thread, so the feed is never held up).
    The one clock here is for data, not trading: once a minute it lets the daily macro data download when a new COMEX
    close is due, and recalculates when a new daily signal has arrived, so the signal is stamped as known before the open.
    Lives in the app's server process, so it keeps trading with no browser open."""

    def __init__(self, sess):
        self.started_key = sess["started"]
        self.underlying = sess["underlying"]
        self.snap, self.error = None, ""
        self.ticks = self.recalcs = 0
        self.last_trigger, self.last_trigger_at, self.last_calc_ms = "", None, 0.0
        self.trigger_log = deque(maxlen=50)  # (IST time, reason, last price)
        self._lights, self._ltt, self._last_err, self._retry = None, 0.0, "", None
        self._want = None
        self._day = None
        self._macro_seen = None
        self._live, self._sig_key, self._sig_at, self._pos_at = None, None, 0.0, 0.0
        if sess.get("mode") == "live":
            from . import mcx_tick
            self._live = mcx_tick.Engine(sess)
        self._wake = threading.Event()
        self._stop = False
        self.stream = ticks.get_stream(upstox.PREFIX + self.underlying)
        self.stream.add_listener(self.on_tick)
        self._thread = threading.Thread(target=self._live_worker if self._live else self._worker, daemon=True, name=f"mcx-trader-{self.underlying}")
        self._thread.start()
        self.request("session start", None)

    def request(self, reason, price):
        self._want = (reason, price, _now())
        self._wake.set()

    def close_now(self):
        """Manual close of the open paper position (live mode). The trader's worker does it on its next step."""
        if not self._live:
            return False
        self._live.request_close()
        self._wake.set()
        return True

    def on_tick(self, stream):
        """Called by the websocket thread on every message: cheap checks only."""
        self.ticks += 1
        px = last_price(stream)
        if stream.ltt != self._ltt and stream.last == stream.last:  # a new exchange trade
            self._ltt = stream.ltt
            journal.record("ticks", dict(session=self.started_key, underlying=self.underlying, contract=stream.contract,
                                         exchange_time=pd.Timestamp(stream.ltt, unit="s"), ltp=stream.last, lots=stream.last_qty,
                                         side=stream.last_side, bid=stream.bid, ask=stream.ask))
        if self._live:  # live mode: wake the worker, which scores the newest price
            self._wake.set()
            return
        if px is None:
            return
        snap = self.snap
        dd = getattr(stream, "day", None)
        # the day's first trade: the exchange's own day bar for today has an open (quotes before 09:00 do not count)
        day = (pd.Timestamp(dd["ts"], unit="s") + upstox.IST).normalize() if dd and dd.get("open") else None
        if day is not None and day == (_now() + upstox.IST).normalize() and self._day != day:
            self._day = day
            self.request("first tick of the MCX day (open: signal entries / exits)", px)
            return
        if snap is None:
            return
        pos = snap.get("position")
        if pos is not None:
            sgn = 1 if pos["side"] == "Long" else -1
            if snap.get("stop") and sgn * (px - snap["stop"]) <= 0:
                self.request("stop touched", px)
            elif snap.get("target") and sgn * (px - snap["target"]) >= 0:
                self.request("target touched", px)

    def _worker(self):
        while not self._stop:
            woke = self._wake.wait(timeout=60)
            if self._stop:
                break
            if woke:
                self._wake.clear()
                want, self._want = self._want, None
                if want:
                    self._safe_recalc(*want)
                continue
            if self._retry is not None:  # the last recalculation failed (data or storage was down): try it again
                self._safe_recalc(*self._retry)
            self._observe()
            # data clock: keep the daily macro data fresh; a new download means a new daily signal
            try:
                _, _, info = macro()
                # a new day makes yesterday's score available without any new download or tick: note it before the
                # MCX open and recalculate
                sess = get()
                if sess and sess["started"] == self.started_key:
                    gold_usd, raw, _ = macro()
                    sig = signal_frame(gold_usd, raw, {**DEFAULT_PARAMS, **sess["params"], "use_hmm_gate": False})
                    if stamp_scores(sess, sig, _now()):
                        store.set_session(sess, SESSION)
                        self._safe_recalc("new daily score available", None, _now())
                if self._macro_seen is not None and info["fetched"] != self._macro_seen:
                    self._safe_recalc("new daily signal data downloaded", None, _now())
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"[:200]

    def _live_worker(self):
        """Live mode: rescore on new ticks (at most once a second; every 5 s when the feed is quiet)."""
        while not self._stop:
            self._wake.wait(timeout=5)
            self._wake.clear()
            if self._stop:
                break
            try:
                self._live_step()
                self.error = self._live.save_error or self._live.base_error
            except Exception as e:
                self.error = journal.mask(f"{type(e).__name__}: {e}")[:300]
            if self.error and self.error != self._last_err:
                journal.activity("error", "error", session=self.started_key, underlying=self.underlying, error=self.error)
            self._last_err = self.error
            time.sleep(15 if self.error and self.snap is None else 1)

    def _live_step(self):
        from . import mcx_tick
        t0 = time.time()
        snap, events = self._live.step(self.stream)
        if snap is None:
            return
        sess = self._live.sess
        self.last_calc_ms, self.recalcs = (time.time() - t0) * 1000, self.recalcs + 1
        self._macro_seen, self.snap = snap["macro"]["fetched"], snap
        key = mcx_tick.record(sess, snap, events)
        now = _now()
        for kind, t in events:
            self.last_trigger = f"paper trade {'opened' if kind == 'open' else 'closed'}: {t['side']}"
            self.last_trigger_at = now
            self.trigger_log.append((now + upstox.IST, self.last_trigger, t["entry_price" if kind == "open" else "exit_price"]))
        # the score is recorded when it changes (at most every 10 s), the checklist when a light changes
        if events or (key != self._sig_key and time.time() - self._sig_at > 10):
            mcx_tick.log_signal(sess, snap, now)
            self._sig_key, self._sig_at = key, time.time()
        self._observe(sess, "paper trade" if events else "light changed", always=bool(events))

    def _safe_recalc(self, reason, price, at):
        """A data or storage failure must not end the trader: it is recorded and retried a minute later."""
        try:
            ok = self._recalc(reason, price, at)
        except Exception as e:
            self.error, ok = journal.mask(f"{type(e).__name__}: {e}")[:300], False
        self._retry = (reason, price, at) if ok is False else None
        if self.error and self.error != self._last_err:
            journal.activity("error", "error", session=self.started_key, underlying=self.underlying, error=self.error, reason=reason)
        self._last_err = self.error

    def _observe(self, sess=None, reason="light changed", always=False):
        """Records the checklist (when a light changed, or always) and the open position. Never affects trading."""
        try:
            snap = self.snap
            sess = sess or get()
            if snap is None or sess is None or sess["started"] != self.started_key:
                return
            px = last_price(self.stream)
            fdf, gdf, verdict = checklist(snap, sess, px)
            px = px if px is not None else snap["price"]["price"]
            lights = (tuple(fdf[""]), tuple(zip(gdf["Check"], gdf[""])), verdict)
            if always or lights != self._lights:
                journal.log_checks(sess, fdf, gdf, verdict, px, reason)
            self._lights = lights
            pos = position_details(snap, sess, px)
            if pos is not None and self.stream.fresh(120) and (not self._live or time.time() - self._pos_at >= 60):
                self._pos_at = time.time()
                journal.log_position(sess, snap, pos, px)
        except Exception as e:
            journal.activity("recorder error", "error", session=self.started_key, error=f"{type(e).__name__}: {e}"[:300])

    def _recalc(self, reason, price, at):
        sess = get()
        if sess is None or sess["started"] != self.started_key:
            return
        t0 = time.time()
        try:
            snap = snapshot(sess)
        except Exception as e:
            self.error = journal.mask(f"{type(e).__name__}: {e}")[:300]
            return False
        self.last_calc_ms = (time.time() - t0) * 1000
        self.error = ""
        self._macro_seen = snap["macro"]["fetched"]
        self.recalcs += 1
        self.last_trigger, self.last_trigger_at = reason, at
        self.trigger_log.append((at + upstox.IST, reason, price))
        snap["trigger"] = dict(reason=reason, price=price, at=at)
        self.snap = snap
        journal.log_snapshot(sess, snap, reason, price, at)
        self._observe(sess, reason, always=True)
        log_trades(snap, at)
        return True

    def stop(self):
        self._stop = True
        if self._live:
            self._live.stop()
        self._wake.set()
        self.stream.remove_listener(self.on_tick)


def log_trades(snap, at):
    """New entries / exits go to the trade log, stamped with the tick that triggered them (IST and UTC)."""
    res = snap.get("res")
    if res is None or res["trades"].empty:
        return []
    seen = store.event_keys()
    rows = []
    ist = at + upstox.IST
    for _, t in res["trades"].iterrows():
        k_in = f"{snap['symbol']}|in|{t['entry_date']}"
        if k_in not in seen:
            rows.append(dict(key=k_in, time=at, time_ist=ist, bar=t["entry_date"], event=f"Open {t['side']}",
                             price=t["entry_price"], qty=t["qty"], pnl=None))
        if t["exit_reason"] != "End of test":
            k_out = f"{snap['symbol']}|out|{t['exit_date']}|{t['entry_date']}"
            if k_out not in seen:
                rows.append(dict(key=k_out, time=at, time_ist=ist, bar=t["exit_date"], event=f"Close {t['side']} ({t['exit_reason']})",
                                 price=t["exit_price"], qty=t["qty"], pnl=t["net_pnl"]))
    if rows:
        store.add_events(rows)
    return rows


_TRADER = {}


def trader(sess):
    """The running trader for this session (started on first use, replaced when a new session starts)."""
    t = _TRADER.get("t")
    if t is not None and (t.started_key != sess["started"] or not t._thread.is_alive()):
        t.stop()
        t = None
    if t is None:
        t = _TRADER["t"] = Trader(sess)
    return t


# ---------------------------------------------------------------- dashboard analytics
def trade_stats(t):
    """Summary of closed trades (needs net_pnl, exit_date; uses charges, r_multiple, bars when present).
    Returns (numbers, the trades in exit order with 'cumulative' and 'drawdown' columns)."""
    t = t.copy()
    t["exit_date"] = pd.to_datetime(t["exit_date"])
    for k in ("net_pnl", "charges", "r_multiple", "bars"):
        t[k] = pd.to_numeric(t[k], errors="coerce") if k in t else np.nan
    t = t.sort_values(["exit_date", "entry_date"] if "entry_date" in t else ["exit_date"]).reset_index(drop=True)
    pnl = t["net_pnl"].fillna(0.0)
    t["cumulative"] = pnl.cumsum()
    t["drawdown"] = t["cumulative"] - t["cumulative"].cummax().clip(lower=0)
    win, loss = pnl[pnl > 0], pnl[pnl <= 0]
    streak = 0
    for v in pnl.iloc[::-1]:
        if streak and (v > 0) != (streak > 0):
            break
        streak += 1 if v > 0 else -1
    n = len(t)
    return dict(trades=n, wins=len(win), losses=len(loss), net=float(pnl.sum()), charges=float(t["charges"].sum()),
                win_rate=len(win) / n * 100 if n else np.nan,
                profit_factor=float(win.sum() / -loss.sum()) if loss.sum() < 0 else np.nan,
                avg_win=float(win.mean()) if len(win) else np.nan, avg_loss=float(loss.mean()) if len(loss) else np.nan,
                expectancy=float(pnl.mean()) if n else np.nan, avg_r=float(t["r_multiple"].mean()),
                best=float(pnl.max()) if n else np.nan, worst=float(pnl.min()) if n else np.nan,
                max_dd=float(t["drawdown"].min()) if n else 0.0, avg_bars=float(t["bars"].mean()), streak=streak), t


# ---------------------------------------------------------------- reference views: settings, live checklist, open position
GREEN, RED, GREY, AMBER = "🟢", "🔴", "⚪", "🟡"
LIVE_GROUPS = ["Feature engineering", "ATR / Volume / Z-score", "Macro and flow inputs", "Entry and exit", "Risk management",
               "Position sizing", "Volume filter (RVOL z-score + dry-up)", "Regime filter (Phase 1, rule based)"]


def settings_tables(sess):
    """(factor table, every other setting the live session uses, session table) from the frozen session settings."""
    from .config import FACTORS, PARAMS
    p = {**DEFAULT_PARAMS, **sess["params"]}
    fac = pd.DataFrame([{
        "Factor": FACTORS[k]["label"], "Used": GREEN if p[f"inc_{k}"] and p[f"w_{k}"] > 0 else GREY,
        "Score weight (0-10)": p[f"w_{k}"], "Direction": "rising = bullish" if p[f"dir_{k}"] == 1 else "rising = bearish",
        "Look-back (days)": p[f"win_{k}"]} for k in FACTORS])
    used_w = sum(p[f"w_{k}"] for k in FACTORS if p[f"inc_{k}"])
    fac["Share of score %"] = [round(p[f"w_{k}"] / used_w * 100, 1) if p[f"inc_{k}"] and used_w else 0.0 for k in FACTORS]
    off = {"Volume filter (RVOL z-score + dry-up)": not (p["use_rvol"] or p["use_vdu"]),
           "Regime filter (Phase 1, rule based)": not p["use_regime"]}
    rows = []
    for k, label in (("use_rvol", "Volume filter: RVOL spike"), ("use_vdu", "Volume filter: dry-up"),
                     ("use_regime", "Regime filter"), ("use_hmm_gate", "HMM gate (never used live)")):
        rows.append({"Group": "Filters switched on", "Setting": label, "Value": "on" if p[k] else "off"})
    tfs = [k for k in ("15m", "1h", "4h", "1d") if p.get(f"inc_tf_{k}")]
    rows.append({"Group": "Filters switched on", "Setting": "Timeframe ticks (15m / 1h / 4h / Daily)",
                 "Value": f"ignored here: this is the daily strategy (ticked in the sidebar: {', '.join(tfs) or 'none'}; "
                          "they only matter in the Multi-timeframe and Live (paper) tabs)"})
    for g in LIVE_GROUPS:
        for k, s in PARAMS.items():
            if s["group"] == g and not k.startswith("win_"):
                rows.append({"Group": g + (" (OFF)" if off.get(g) else ""), "Setting": s["label"], "Value": str(p[k])})
    other = pd.DataFrame(rows)
    c = sess["costs"]
    spec = sess.get("contract_spec") or upstox.contract_specs(sess["underlying"])
    ses = pd.DataFrame([
        ("Contract", f"MCX {sess['underlying']} (front month, rolled {upstox.ROLL_DAYS} days before expiry)"),
        ("Position size", f"fixed {p['fixed_lots']} lot(s)" if p.get("fixed_lots") else "from capital with the sizing rule, whole lots"),
        ("One lot", f"{p['lot_units']} quote units ({spec.get('grams_per_lot', '?')} g, source: {spec.get('source', 'upstox')})"),
        ("Paper capital", f"Rs {sess['capital']:,.0f}"),
        ("Started", f"{pd.Timestamp(sess['started']) + upstox.IST:%d %b %Y %H:%M} IST"), ("Strategy name", sess["strategy"]),
        ("Upstox auto mode", "ON (live specs, margin leverage, charges & depth slippage)" if sess.get("upstox_auto") else "OFF (manual/preset)"),
        ("Charges", f"spread {c['spread']}, slippage {c['slippage_bps']} bp, buy {c['pct_buy']}% / sell {c['pct_sell']}%, "
                    f"Rs {c['fixed_per_order']} an order, Rs {c['commission_per_lot']} a lot, financing {c['financing_long_pct']}% a year"),
    ], columns=["Session", "Value"])
    return fac, other, ses


def _lots_now(p, f, price, equity):
    lot = p["lot_units"]
    if p.get("fixed_lots"):
        return int(p["fixed_lots"])
    atr = float(f["ATR"].dropna().iloc[-1])
    base = float(p.get("deployed_capital") or 0) or equity
    if p["sizing_mode"] == "allocation":
        units = base * p["alloc_pct"] / 100 / price
    else:
        units = base * p["risk_pct"] / 100 / max(p["sl_atr_mult"] * atr, 1e-9)
    return int(min(units, equity * p["max_leverage"] / price) // lot)


def checklist(snap, sess, price):
    """Every condition the trader checks, each with a light. Returns (factor rows, gate rows, (light, verdict))."""
    if snap.get("mode") == "live":
        from . import mcx_tick
        return mcx_tick.checklist(snap, sess, price)
    if price is None or price != price:  # no live tick: the last bar's price
        price = snap["price"]["price"]
    from .config import FACTORS
    p = {**DEFAULT_PARAMS, **sess["params"]}
    f, sig, pos = snap["feat"], snap["sig"], snap["position"]
    st_ = snap["stream"].status()
    scored = f["score"].dropna()
    s_day = sig["score"].last_valid_index()
    srow = sig.loc[s_day]
    drow = f.loc[scored.index[-1]] if len(scored) else f.iloc[-1]
    s = float(scored.iloc[-1]) if len(scored) else float(srow["score"])
    if len(scored):
        s_day = pd.Timestamp(drow["signal_day"])
        srow = sig.loc[s_day]
    side = pos["side"] if pos is not None else ("Short" if p["allow_short"] and s <= -p["entry_threshold"] else "Long")
    want = 1 if side == "Long" else -1
    used_w = sum(p[f"w_{k}"] for k in FACTORS if p[f"inc_{k}"])
    frows = []
    for k in FACTORS:
        on = p[f"inc_{k}"] and p[f"w_{k}"] > 0
        v = srow.get(f"sig_{k}", np.nan)
        light = GREY if not on or pd.isna(v) or v == 0 else GREEN if np.sign(v) == want else RED
        reading = "off" if not on else "no data" if pd.isna(v) else "bullish" if v > 0 else "bearish" if v < 0 else "neutral"
        frows.append({"": light, "Factor": FACTORS[k]["label"], "Reading": reading,
                      "Raw value": srow.get(f"raw_{k}", np.nan), "Z-score": srow.get(f"z_{k}", np.nan), "Signal (-1..+1)": v,
                      "Adds to score": (p[f"w_{k}"] * v / used_w) if on and used_w and pd.notna(v) else 0.0})
    fdf = pd.DataFrame(frows)

    now_ist = _now() + upstox.IST
    open_now = now_ist.dayofweek < 5 and 9 * 60 <= now_ist.hour * 60 + now_ist.minute < 23 * 60 + 30
    m = snap["macro"]
    late = [d for d in snap["late_days"] if d >= pd.Timestamp(sess["started"]).normalize()]
    g = []

    def add(stage, check, now, need, light):
        g.append({"": light, "Stage": stage, "Check": check, "Now": now, "Needed": need})

    add("Feed", "Upstox websocket", "connected" if st_["connected"] else f"down ({st_['error'] or 'connecting'})", "connected",
        GREEN if st_["connected"] else RED)
    add("Feed", "Tick age", f"{st_['age']:.1f} s" if st_["age"] != float("inf") else "-", "messages arriving",
        GREEN if st_["age"] < 60 else AMBER if st_["age"] < 300 else RED)
    add("Feed", "MCX market", "open" if open_now else "closed", "open (09:00-23:30 IST, weekdays)", GREEN if open_now else GREY)
    add("Signal", "Daily data up to date", f"up to {m['last_day']:%a %d %b}" + (" (downloading)" if m["updating"] else ""),
        "the last COMEX close", GREEN if not m["stale"] else AMBER if m["updating"] else RED)
    add("Signal", "Signal known before the MCX open", ("late: " + ", ".join(f"{d:%d %b}" for d in late)) if late else "on time",
        "known before 09:00 IST", RED if late else GREEN)
    add("Signal", f"Final score (signal of {s_day:%d %b})", f"{s:+.3f}",
        f">= {p['entry_threshold']:+.2f} to buy" + (f", <= {-p['entry_threshold']:+.2f} to short" if p["allow_short"] else ""),
        GREEN if s >= p["entry_threshold"] or (p["allow_short"] and s <= -p["entry_threshold"]) else RED)
    add("Signal", "Shorts", "allowed" if p["allow_short"] else "off (long only)", "-", GREEN if p["allow_short"] else GREY)
    if p["use_rvol"] or p["use_vdu"]:
        ok = bool(drow.get("vol_ok_long" if want > 0 else "vol_ok_short", True))
        add("Filter", "Volume filter (RVOL / dry-up)", f"volume z {float(drow.get('rv_z', np.nan)):+.2f}: " + ("passes" if ok else "blocks"),
            "passes", GREEN if ok else RED)
    else:
        add("Filter", "Volume filter (RVOL / dry-up)", "off", "-", GREY)
    if p["use_regime"] and "rg_trend" in f:
        conf = drow.get("rg_confirm_up" if want > 0 else "rg_confirm_dn", False)
        mult = features.regime_gate(float(drow["rg_trend"]), bool(drow["rg_hivol"]), bool(conf), want, s, p)
        add("Filter", "Regime filter", f"{drow.get('regime_label', '?')}: size x{mult:g}", "size above 0", GREEN if mult > 0 else RED)
    else:
        add("Filter", "Regime filter", "off", "-", GREY)
    add("Filter", "HMM gate", "not used live", "-", GREY)
    closed = snap["closed"]
    cool_left = 0
    if p["cooldown_bars"] and not closed.empty:
        lt = closed.iloc[-1]
        if lt["exit_reason"] in ("Stop loss", "Take profit"):
            cool_left = max(0, int(p["cooldown_bars"]) - int((f.index > lt["exit_date"]).sum()) + 1)
    add("Filter", "Cooldown after a stop / target", f"{cool_left} day(s) left" if cool_left else "clear",
        f"wait {p['cooldown_bars']} day(s) after a stop / target", RED if cool_left else GREEN)
    eq = sess["capital"] + (closed["net_pnl"].sum() if not closed.empty else 0.0)
    lots = _lots_now(p, f, price, eq)
    add("Size", "Lots for the next trade", f"{lots} lot(s)", "1 or more", GREEN if lots >= 1 else RED)
    if pos is None:
        add("Position", "Position slot", "flat: free for an entry", "flat", GREEN)
    else:
        sgn = 1 if pos["side"] == "Long" else -1
        add("Position", "Position slot", f"holding {pos['side'].lower()} (no new entry)", "flat", GREY)
        ex = (s <= p["exit_threshold"]) if sgn > 0 else (s >= -p["exit_threshold"])
        add("Exit", "Signal exit", f"score {s:+.3f}", f"exit when {'<=' if sgn > 0 else '>='} {sgn * p['exit_threshold']:+.2f}",
            RED if ex else GREEN)
        if snap["stop"]:
            add("Exit", "Stop loss", f"{price:,.0f} vs stop {snap['stop']:,.0f} ({sgn * (price - snap['stop']):+,.0f})",
                "price stays on the safe side", GREEN if sgn * (price - snap["stop"]) > 0 else RED)
        if snap["target"]:
            add("Exit", "Take profit", f"{price:,.0f} vs target {snap['target']:,.0f} ({sgn * (snap['target'] - price):,.0f} to go)",
                "reached = book profit", GREEN if sgn * (price - snap["target"]) >= 0 else GREY)
    gdf = pd.DataFrame(g)
    if pos is not None:
        sig_exit = ((gdf["Check"] == "Signal exit") & (gdf[""] == RED)).any()
        verdict = (RED, f"Exit the {pos['side'].lower()} at the next MCX open") if sig_exit else (GREEN, f"Hold the {pos['side'].lower()}")
    else:
        blocks = gdf[(gdf[""] == RED) & gdf["Stage"].isin(["Signal", "Filter", "Size"])]
        verdict = ((GREEN, f"{'Buy' if want > 0 else 'Short'} at the next MCX open") if blocks.empty else
                   (RED, "No entry at the next open: blocked by " + ", ".join(blocks["Check"])))
    return fdf, gdf, verdict


def position_details(snap, sess, price):
    """Everything about the open position at the latest tick, or None when flat."""
    if snap.get("mode") == "live":
        from . import mcx_tick
        return mcx_tick.position_details(snap, sess, price)
    if price is None or price != price:  # no live tick: the last bar's price
        price = snap["price"]["price"]
    pos = snap["position"]
    if pos is None:
        return None
    p = {**DEFAULT_PARAMS, **sess["params"]}
    f = snap["feat"]
    sgn = 1 if pos["side"] == "Long" else -1
    qty, entry = pos["qty"], pos["entry_price"]
    atr_prev = f["ATR"].loc[:pos["entry_date"]]
    atr_e = float(atr_prev.iloc[-2] if len(atr_prev) > 1 else atr_prev.iloc[-1])
    risk = qty * p["sl_atr_mult"] * atr_e
    pnl = sgn * qty * (price - entry)
    since = f.loc[pos["entry_date"]:]
    best = since["High"].max() if sgn > 0 else since["Low"].min()
    worst = since["Low"].min() if sgn > 0 else since["High"].max()
    closed = snap["closed"]
    eq = sess["capital"] + (closed["net_pnl"].sum() if not closed.empty else 0.0) + pnl
    stop, target = snap["stop"], snap["target"]
    r_ = (lambda x: x / risk) if risk else (lambda x: 0.0)
    rows = [
        ("Contract", snap["stream"].status().get("contract") or sess["underlying"]),
        ("Side", pos["side"]),
        ("Size", f"{pos['lots']:g} lot(s) = {qty:g} x 10 g = {qty * 10 / 1000:g} kg of gold"),
        ("Entered", f"{pd.Timestamp(pos['entry_date']):%a %d %b %Y} at the MCX open"),
        ("Days held", f"{len(since)} MCX day(s)"),
        ("Entry price", f"Rs {entry:,.2f} (spread and slippage included)"),
        ("Last traded price", f"Rs {price:,.2f} ({sgn * (price / entry - 1) * 100:+.2f}% in the trade's favour)"),
        ("Unrealised P&L", f"Rs {pnl:+,.0f} = {r_(pnl):+.2f} R ({pnl / sess['capital'] * 100:+.2f}% of capital)"),
        ("Stop loss", "off" if not stop else f"Rs {stop:,.0f}: {sgn * (price - stop):,.0f} away ({abs(price - stop) / price * 100:.2f}%); "
                                              f"P&L there about Rs {sgn * qty * (stop - entry):+,.0f}"),
        ("Take profit", "off" if not target else f"Rs {target:,.0f}: {sgn * (target - price):,.0f} to go ({abs(target - price) / price * 100:.2f}%); "
                                                  f"P&L there about Rs {sgn * qty * (target - entry):+,.0f}"),
        ("Risk at entry (1 R)", f"Rs {risk:,.0f} = {p['sl_atr_mult']} x ATR ({atr_e:,.0f} per 10 g) x {qty:g}"),
        ("Best price since entry", f"Rs {best:,.0f} ({r_(sgn * qty * (best - entry)):+.2f} R)"),
        ("Worst price since entry", f"Rs {worst:,.0f} ({r_(sgn * qty * (worst - entry)):+.2f} R)"),
        ("Gold value held", f"Rs {qty * price:,.0f} ({qty * price / max(eq, 1):.2f}x the paper equity)"),
        ("Exit rules", f"stop or target on any tick; signal exit at the next open once the score "
                       f"{'falls to' if sgn > 0 else 'rises to'} {sgn * p['exit_threshold']:+.2f}"),
    ]
    return dict(table=pd.DataFrame(rows, columns=["Open position", "Value"]), stop=stop, target=target, entry=entry,
                best=best, worst=worst, pnl=pnl, r=r_(pnl), side=pos["side"])

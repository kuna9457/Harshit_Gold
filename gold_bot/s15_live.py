"""Live PAPER trading of the MCX technical 15m strategies (S2 VWAP reclaim, S5 Z-score pullback, S6 Stochastic turn).

Each ticked strategy trades on its own: its own position slot, its own stop and trail, its own trade list.
The rules are the same as the backtest (strategies15.simulate):
  - on every closed 15m bar the signals are rebuilt from closed bars only (1h / 4h / daily aligned to the MCX session);
  - a signal is filled at the live price at the moment its bar closes;
  - stops are checked on every live price, the 1h trend flip / time / contract roll on each bar close;
  - after 1R in profit the stop moves to breakeven, then trails 2.5 x 1h ATR behind the best price (from the next bar).

PAPER ONLY: this module never sends an order to any broker.
State lives in the store (session "s15_live"), so a restart resumes open positions.
"""
import threading
import time
import traceback

import numpy as np
import pandas as pd

from . import journal, mcx_session as MS, strategies15 as S
from . import store as _stmod

KEY = "s15_live"
POLL = 5            # seconds between live prices
M15 = pd.Timedelta(minutes=15)
_lock = threading.RLock()
_thread = None
_status = dict(at=None, price=None, error="", market_open=False)


def now_utc():
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


# ---------------------------------------------------------------- state
def _store():
    return _stmod.store


def get():
    return _store().get_session(KEY)


def _save(st):
    _store().set_session(st, KEY)


def blank(instrument="GOLDM", lots=1, params=None, setting=""):
    p = {**S.DEFAULTS, **(params or {}), "instrument": instrument}
    return dict(on=True, instrument=instrument, lots=int(lots), setting=setting, params=p, started=str(now_utc()),
                last_bar="", positions={s: None for s in S.STRATEGIES}, trades=[], signals=[], filters={},
                own_bars=[], pending={}, flow=None)


# ---------------------------------------------------------------- prices
def quote(instrument):
    """(last, bid, ask, source). Upstox first, Kotak Neo as the backup."""
    from . import kotak, upstox
    sp = upstox.contract_specs(instrument)
    err = ""
    try:
        q = upstox.quote_now(sp["instrument_key"])
        if q.get("price") and q["price"] == q["price"]:
            last = float(q["price"])
            bid, ask = q.get("bid"), q.get("ask")
            return last, float(bid) if bid == bid and bid else last, float(ask) if ask == ask and ask else last, "upstox", sp
    except Exception as e:
        err = journal.mask(e)[:120]
    if kotak.configured():
        tok = kotak.token_for(instrument, sp["expiry"])
        q = kotak.parse(kotak.quotes([tok]).get(tok, {}))
        if q["time"] == q["time"] and time.time() - q["time"] > 600:
            raise RuntimeError("Kotak: last trade is more than 10 minutes old (market closed or holiday)")
        last = float(q["last"])
        return last, q["bid"] if q["bid"] == q["bid"] else last, q["ask"] if q["ask"] == q["ask"] else last, "kotak", sp
    raise RuntimeError(f"no live price (Upstox: {err or 'empty'}; Kotak not configured)")


def bars(st):
    """Closed 15m bars (UTC): Upstox history, topped up with bars this runner built from live prices
    when Upstox history is behind (for example an expired token)."""
    from . import upstox
    try:
        b = upstox.klines(upstox.PREFIX + st["instrument"], update=True)
    except Exception:
        b = upstox.klines(upstox.PREFIX + st["instrument"], update=False)
    b = b[b["Volume"] > 0] if "Volume" in b else b
    own = pd.DataFrame(st.get("own_bars") or [], columns=["t", "Open", "High", "Low", "Close", "Volume"])
    if len(own):
        own.index = pd.to_datetime(own.pop("t"))
        own = own[own.index > b.index[-1]]
        b = pd.concat([b, own]).sort_index()
    return b[~b.index.duplicated(keep="first")]


# ---------------------------------------------------------------- trading
def _units(st):
    from . import upstox
    return float(upstox.contract_specs(st["instrument"])["lot_units"]) * int(st["lots"])


def _close(st, name, price, reason, t):
    pos = st["positions"][name]
    side = 1 if pos["side"] == "Long" else -1
    r = S._rupees(side, pos["entry"], price, pos["units"], S.mcx_costs())
    tr = dict(strategy=name, side=pos["side"], signal_time=pos["signal_time"], entry_time=pos["entry_time"],
              exit_time=str(t), entry=pos["entry"], exit=float(price), stop_dist=pos["dist"], atr_1h=pos["A"],
              R=(side * (price - pos["entry"])) / pos["dist"], exit_reason=reason, bars=pos["bars"], lots=st["lots"],
              contract=pos.get("contract"), source=pos.get("source"),
              **{k: pos[k] for k in ("of", "of_ok", "of_checks") if k in pos}, **{k: round(float(v), 2) for k, v in r.items()})
    tr["R_net"] = tr["net_pnl"] / (pos["dist"] * pos["units"])
    st["trades"].append(tr)
    st["positions"][name] = None
    st.setdefault("exit_bar", {})[name] = st.get("last_bar", "")
    journal.record("s15_trade", tr)
    journal.activity("s15 exit", strategy=name, side=pos["side"], reason=reason, price=float(price),
                     net=round(tr["net_pnl"], 0), instrument=st["instrument"])


def on_price(st, last, t):
    """Stops on every live price."""
    for name, pos in st["positions"].items():
        if not pos:
            continue
        side = 1 if pos["side"] == "Long" else -1
        if side * (last - pos["stop"]) <= 0:
            stop = pos["stop"]
            why = "Stop" if side * (stop - pos["entry"]) < 0 else ("Breakeven" if stop == pos["entry"] else "Trail")
            _close(st, name, last, why, t)
        elif pos.get("target") and side * (last - pos["target"]) >= 0:
            _close(st, name, pos["target"], "Take profit", t)  # a resting limit order fills at the target


def of_mode(st):
    """Sessions started before the order-flow check existed only watch: nothing is blocked until it is switched on."""
    return st["params"].get("s15_of_mode") or "watch"


def read_flow(st, t):
    """Order-flow readings now, from the tick recorder's memory. None = no data (the trade then goes ahead as usual)."""
    if of_mode(st) == "off":
        return None
    from . import flow_check, recorder
    try:
        ms = t.timestamp() * 1000
        gold = recorder.recent("GOLD")[1] if st["instrument"] != "GOLD" else None
        m = flow_check.metrics(recorder.recent(st["instrument"])[1], gold, ms)
    except Exception as e:  # a problem here must never stop the trading loop
        journal.activity("s15 order flow error", "error", error=journal.mask(e)[:200])
        m = None
    st["flow"] = dict(at=str(t), readings=m)
    for pos in st["positions"].values():
        if pos:
            pos["flow_now"] = flow_check.holding(m, 1 if pos["side"] == "Long" else -1)
    return m


def _enter(st, name, side, k_time, entry, swing, A, t, source, contract, tag, h1_with=True):
    """Opens the paper position; returns why not, or an empty string."""
    p = st["params"]
    dist = max(side * (entry - swing) + p["s15_stop_pad_atr"] * A, p["s15_stop_min_atr"] * A)
    if not np.isfinite(dist) or dist > p["s15_stop_max_atr"] * A:
        return "stop too wide (> 4 ATR)"
    tp = float(p.get("s15_tp_r") or 0)
    st["positions"][name] = dict(side="Long" if side > 0 else "Short", signal_time=k_time, entry_time=str(t),
                                 h1_with=bool(h1_with), entry=entry, dist=float(dist), A=A, stop=entry - side * dist, best=entry,
                                 bars=0, units=_units(st), contract=contract, source=source,
                                 target=(entry + side * tp * dist) if tp > 0 else None, **tag)
    journal.activity("s15 entry", strategy=name, side="Long" if side > 0 else "Short", price=entry, stop=round(entry - side * dist, 1),
                     instrument=st["instrument"], order_flow=tag.get("of", ""))
    return ""


def _pending(st, last, t, source, contract):
    """Entries that passed the check but wait (2 minutes at most) for a normal spread."""
    for name, w in list((st.get("pending") or {}).items()):
        late = t >= pd.Timestamp(w["until"])
        m = None if late else read_flow(st, t)
        if not late and m and m["wide"] and of_mode(st) == "on":
            continue
        why = "spread stayed wide" if late else _enter(st, name, w["side"], w["bar"], float(last), w["swing"], w["A"], t, source, contract, w["tag"], w.get("h1_with", True))
        del st["pending"][name]
        for sg in st["signals"]:
            if sg["strategy"] == name and sg["bar"] == w["bar"]:
                sg.update(taken=not why, blocked=why, price=float(last))
                journal.record("s15_signal", dict(sg))


def on_bar(st, b, last, t, source, contract):
    """A new 15m bar has closed: manage open positions on it, then look for new signals."""
    p = st["params"]
    f = S.features(b, p, "mcx")
    row = f.iloc[-1]
    k_time = f.index[-1]
    long_ok, short_ok = S.filters(f, p)
    lo, so = bool(long_ok[-1]), bool(short_ok[-1])
    st["filters"] = dict(bar=str(k_time), long_ok=lo, short_ok=so, long_why=S.why_not(f, p, 1), short_why=S.why_not(f, p, -1),
                         m15_trend=float(row.get("m15_trend", 0) or 0),
                         h4_long=row.get("h4_long") == 1, h4_short=row.get("h4_short") == 1,
                         h1_trend=float(row["h1_trend"]) if row["h1_trend"] == row["h1_trend"] else None,
                         h1_ext=None if row["h1_ext"] != row["h1_ext"] else round(float(row["h1_ext"]), 2),
                         h1_atr=None if row["h1_atr"] != row["h1_atr"] else round(float(row["h1_atr"]), 1),
                         d1_short=row.get("d1_short") == 1, close=float(row["Close"]),
                         signals={s: _sig(row, s) for s in S.STRATEGIES},
                         next_close=str(k_time + 2 * M15))
    A_now = float(row["h1_atr"])
    trend = row["h1_trend"]
    # 1) manage open positions (same order as the backtest; the stop itself is checked on live prices)
    for name, pos in st["positions"].items():
        if not pos:
            continue
        side = 1 if pos["side"] == "Long" else -1
        pos["bars"] += 1
        if side > 0 and row["Low"] <= pos["stop"]:
            _close(st, name, min(pos["stop"], float(row["Open"])), "Stop (bar)", t); continue
        if side < 0 and row["High"] >= pos["stop"]:
            _close(st, name, max(pos["stop"], float(row["Open"])), "Stop (bar)", t); continue
        if trend == -side and pos.get("h1_with", True):
            _close(st, name, last, "1h trend flip", t); continue
        if t - pd.Timestamp(pos["entry_time"]) >= pd.Timedelta(days=float(p["s15_max_hold_days"])):
            _close(st, name, last, "Time (10 days)", t); continue
        if contract and pos.get("contract") and contract != pos["contract"]:
            _close(st, name, last, "Contract roll", t); continue
        old = pos["stop"]
        if side > 0:
            pos["best"] = max(pos["best"], float(row["High"]))
            if pos["best"] - pos["entry"] >= p["s15_be_at_r"] * pos["dist"]:
                pos["stop"] = max(pos["stop"], pos["entry"], pos["best"] - p["s15_trail_atr"] * pos["A"])
        else:
            pos["best"] = min(pos["best"], float(row["Low"]))
            if pos["entry"] - pos["best"] >= p["s15_be_at_r"] * pos["dist"]:
                pos["stop"] = min(pos["stop"], pos["entry"], pos["best"] + p["s15_trail_atr"] * pos["A"])
        if pos["stop"] != old:
            journal.activity("s15 stop moved", strategy=name, old=round(old, 1), new=round(pos["stop"], 1))
    # 2) new signals, each strategy on its own
    from . import flow_check
    m = read_flow(st, t)
    for name in S.STRATEGIES:
        if not p.get(f"s15_use_{name.lower()}") or st["positions"].get(name):
            continue
        sig = _sig(row, name)
        if not sig:
            continue
        side = 1 if (sig > 0 and lo) else (-1 if (sig < 0 and so) else 0)
        why = ""
        if side == 0:
            why = "trend filter: " + S.why_not(f, p, 1 if sig > 0 else -1)
        elif st.get("exit_bar", {}).get(name) == str(k_time):
            why = "exited on this bar"
        elif not np.isfinite(A_now) or A_now <= 0:
            why = "no 1h ATR"
        entry, mode = float(last), of_mode(st)
        v = flow_check.verdict(m, 1 if sig > 0 else -1, p)
        tag = flow_check.tags(v) if mode != "off" else {}
        if not why:
            swing = float(np.nanmin([row["swing_low"], row["h1_low_n"]]) if side > 0 else np.nanmax([row["swing_high"], row["h1_high_n"]]))
            if mode == "on" and not v["ok"]:
                why = f"order flow {v['text']}, needs {v['need']}"
            elif mode == "on" and v["wide"]:
                why = "waiting for a normal spread"
                st.setdefault("pending", {})[name] = dict(side=side, bar=str(k_time), swing=swing, A=A_now, tag=tag, h1_with=trend == side,
                                                          until=str(t + pd.Timedelta(seconds=flow_check.WAIT)))
            else:
                why = _enter(st, name, side, str(k_time), entry, swing, A_now, t, source, contract, tag, trend == side)
        sg = dict(strategy=name, bar=str(k_time), side="Long" if sig > 0 else "Short", price=entry,
                  taken=not why, blocked=why, **tag)
        st["signals"] = (st.get("signals") or [])[-199:] + [sg]
        if name not in (st.get("pending") or {}):  # a waiting entry is recorded once it is decided
            journal.record("s15_signal", dict(sg))


def _sig(row, s):
    v = row[f"sig_{s}"]
    return 0 if v != v else int(np.sign(v))


class Bar:
    """15m bar built from live prices (used only when Upstox history is behind)."""
    def __init__(self):
        self.start = None

    def add(self, st, price, t):
        start = t.floor("15min")
        if self.start is None:
            self.start, self.o, self.h, self.l, self.c, self.partial = start, price, price, price, price, True
            return
        if start != self.start:
            if not self.partial:
                st["own_bars"] = (st.get("own_bars") or [])[-400:] + [
                    dict(t=str(self.start), Open=self.o, High=self.h, Low=self.l, Close=self.c, Volume=0.0)]
            self.start, self.o, self.h, self.l, self.c, self.partial = start, price, price, price, price, False
            return
        self.h, self.l, self.c = max(self.h, price), min(self.l, price), price


def step(st, live_bar, t):
    """One loop: live price, stops, and (once per closed bar) bar management + signals."""
    last, bid, ask, source, sp = quote(st["instrument"])
    _status.update(price=last, source=source)
    live_bar.add(st, last, t)
    on_price(st, last, t)
    _pending(st, last, t, source, sp.get("instrument_key"))
    fl = st.get("flow") or {}
    if of_mode(st) != "off" and t - pd.Timestamp(fl.get("at") or "2000") >= pd.Timedelta(seconds=300 if fl.get("readings") else 30):
        read_flow(st, t)  # every 5 minutes; sooner while there is no reading (just after a restart the feed is not back yet)
    expect = t.floor("15min") - M15  # the bar that has just closed
    if st.get("last_bar") and pd.Timestamp(st["last_bar"]) >= expect:
        return
    b = bars(st)
    if b.index[-1] < expect:  # Upstox not caught up yet: wait (up to 2 minutes), then use our own bars
        if t - t.floor("15min") < pd.Timedelta(minutes=2):
            return
    newest = b.index[-1]
    if st.get("last_bar") and newest <= pd.Timestamp(st["last_bar"]):
        st["last_bar"] = str(expect)
        return
    st["last_bar"] = str(newest)
    if t - (newest + M15) > pd.Timedelta(minutes=20):  # stale history (first bar after a gap): no new entries on it
        return
    on_bar(st, b, last, t, source, sp.get("instrument_key"))


def _loop():
    live_bar = Bar()
    while True:
        try:
            with _lock:
                st = get()
                if not st or not st.get("on"):
                    _status.update(error="", market_open=False)
                    return
                t = now_utc()
                is_open = MS.is_open(t)
                _status.update(at=str(t), market_open=is_open)
                if is_open:
                    step(st, live_bar, t)
                    _status["error"] = ""
                else:
                    live_bar.start = None
                _save(st)
        except Exception as e:
            _status["error"] = f"{type(e).__name__}: {journal.mask(e)}"[:300]
            journal.activity("s15 loop error", "error", error=_status["error"], trace=traceback.format_exc()[-600:])
            time.sleep(25)
        time.sleep(POLL)


def ensure():
    """Start the loop thread if a session is switched on (called at API startup and after Start)."""
    global _thread
    st = get()
    if st and st.get("on") and (_thread is None or not _thread.is_alive()):
        _thread = threading.Thread(target=_loop, name="s15-live", daemon=True)
        _thread.start()
    return _thread is not None and _thread.is_alive()


def start(instrument="GOLDM", lots=1, params=None, setting=""):
    with _lock:
        old = get()
        if old and old.get("on"):
            raise RuntimeError("A 15m paper session is already running. Stop it first.")
        st = blank(instrument, lots, params, setting)
        if old:  # keep the history of earlier runs
            st["trades"] = old.get("trades", [])
        _save(st)
    journal.activity("s15 paper session started", instrument=instrument, lots=lots, setting=setting,
                     strategies=[s for s in S.STRATEGIES if st["params"].get(f"s15_use_{s.lower()}")])
    ensure()
    return st


TREND = ("s15_tf_h4", "s15_tf_h1", "s15_tf_ext", "s15_tf_m15", "s15_short_needs_daily")


def set_options(opts):
    """Changes the order-flow check or the parts of the trend filter, also while a session runs. Open trades are not touched."""
    from . import flow_check
    with _lock:
        st = get()
        if not st:
            raise RuntimeError("Start a 15m paper session first")
        new = {k: opts[k] for k in (*flow_check.DEFAULTS, *TREND) if k in opts}
        if new.get("s15_of_mode", "off") not in flow_check.MODES:
            raise RuntimeError("Mode must be off, watch or on")
        for k in new:
            if k == "s15_of_min":
                new[k] = min(max(int(new[k]), 1), len(flow_check.CHECKS))
            elif k != "s15_of_mode":
                new[k] = bool(new[k])
        st["params"].update(new)
        if of_mode(st) == "off":
            st["flow"] = None
            for pos in st["positions"].values():
                if pos:
                    pos.pop("flow_now", None)
        _save(st)
    journal.activity("s15 checks changed", **new)


def stop(close_positions=True):
    with _lock:
        st = get()
        if not st:
            return None
        st["pending"] = {}
        if close_positions and any(st["positions"].values()):
            try:
                last = quote(st["instrument"])[0]
            except Exception:
                last = None
            for name, pos in list(st["positions"].items()):
                if pos:
                    _close(st, name, last if last is not None else pos["entry"], "Stopped by user", now_utc())
        st["on"] = False
        st["stopped"] = str(now_utc())
        _save(st)
    journal.activity("s15 paper session stopped")
    return st


def view():
    st = get() or {}
    tr = pd.DataFrame(st.get("trades") or [])
    by = []
    if len(tr):
        for k, g in tr.groupby("strategy"):
            by.append(dict(strategy=k, Trades=len(g), **{"Net P&L": round(g["net_pnl"].sum(), 0)},
                           **{"Win %": round((g["net_pnl"] > 0).mean() * 100, 1)},
                           **{"Profit factor": S.pf(g["net_pnl"])}))
    alive = _thread is not None and _thread.is_alive()
    from . import flow_check
    of = {**flow_check.DEFAULTS, **{k: v for k, v in (st.get("params") or {}).items() if k in flow_check.DEFAULTS}}
    of["s15_of_mode"] = of_mode(st) if st.get("params") else "watch"
    m = (st.get("flow") or {}).get("readings")
    pr = {**S.DEFAULTS, **(st.get("params") or {})}
    return dict(trend={k: bool(pr[k]) for k in TREND}, order_flow=dict(settings=of, checks=flow_check.CHECKS, at=(st.get("flow") or {}).get("at"), readings=m,
                                long=flow_check.verdict(m, 1, of), short=flow_check.verdict(m, -1, of)), state={k: v for k, v in st.items() if k != "own_bars"}, running=alive, status=dict(_status),
                by_strategy=by, net=round(float(tr["net_pnl"].sum()), 0) if len(tr) else 0.0,
                close_ist=str(MS.close_ist((now_utc() + MS.IST).normalize())))

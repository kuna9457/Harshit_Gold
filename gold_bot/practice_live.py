"""Live PRACTICE trader: several versions of the practice strategy trade side by side on paper ("shadow trading").

    python -m gold_bot.practice_live

Prices are polled from Kotak (else Upstox's quote API) every few seconds. It never opens the Upstox websocket, never
orders, and writes only to data/research/practice/ on this PC, so the server's session is not touched.
  settings.json  the versions being run        state.json  open paper positions
  bars.csv       15m bars it has seen          diary.jsonl every signal (taken or blocked) and every closed trade
"""
import json
import os
import time
from pathlib import Path

import pandas as pd

from . import kotak, practice as pr, upstox

DIR = Path(os.environ.get("PRACTICE_DIR") or Path(__file__).resolve().parents[1] / "data" / "research" / "practice")
POLL = 3.0
UNDERLYING = "GOLDM"

DEFAULT_VARIANTS = {
    "Trend fast": dict(window=32, entry_z=1.5, sl_atr=3.0, tp_rr=3.0),
    "Trend slow": dict(window=64, entry_z=1.5, sl_atr=3.0, tp_rr=3.0),
    "Trend near target": dict(window=32, entry_z=1.5, sl_atr=3.0, tp_rr=2.0),
}


def now_ist():
    return pd.Timestamp.now(tz="UTC").tz_localize(None) + upstox.IST


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def variants():
    f = DIR / "settings.json"
    v = _read_json(f, None)
    if not v:
        v = DEFAULT_VARIANTS
        _write_json(f, v)
    return {name: {**pr.BASE, **p} for name, p in v.items()}


def add_variant(name, params):
    v = _read_json(DIR / "settings.json", DEFAULT_VARIANTS)
    _write_json(DIR / "settings.json", {**v, name: params})


def diary(**row):
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / "diary.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def read_diary(kind=None):
    try:
        lines = (DIR / "diary.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for x in lines:
        try:
            r = json.loads(x)
        except ValueError:
            continue
        if kind is None or r.get("kind") == kind:
            out.append(r)
    return out


def own_bars():
    f = DIR / "bars.csv"
    if not f.exists():
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    d = pd.read_csv(f, index_col=0, parse_dates=True)
    return d[~d.index.duplicated(keep="last")].sort_index()


def all_bars(update=False):
    """Upstox history (IST) plus the bars this runner has built itself."""
    try:
        h = upstox.klines(upstox.PREFIX + UNDERLYING, update=update)
    except Exception:
        h = upstox.klines(upstox.PREFIX + UNDERLYING, update=False)
    h = h[["Open", "High", "Low", "Close"]].copy()
    h.index = h.index + upstox.IST
    d = pd.concat([h, own_bars()])
    return d[~d.index.duplicated(keep="first")].sort_index()


def quote():
    """(last, bid, ask). Kotak first: its quote API needs no daily login and uses no websocket slot."""
    sp = upstox.contract_specs(UNDERLYING)
    if kotak.configured():
        tok = kotak.token_for(UNDERLYING, sp["expiry"])
        q = kotak.parse(kotak.quotes([tok]).get(tok, {}))
        last, bid, ask, stamp = q["last"], q["bid"], q["ask"], q["time"]
        if stamp == stamp and time.time() - stamp > 600:
            raise RuntimeError("the last trade is more than 10 minutes old (market closed or a holiday)")
    else:
        q = upstox.quote_now(sp["instrument_key"])
        last, bid, ask = q["price"], q["bid"], q["ask"]
    if not last or last != last:
        raise RuntimeError("no price")
    return last, bid if bid == bid else last, ask if ask == ask else last


class Runner:
    def __init__(self, history=None):
        self.bars = all_bars(update=True) if history is None else history
        self.bar, self.partial = None, True  # the first bar is joined mid-way: no decision on it
        self.state = _read_json(DIR / "state.json", {})

    def _st(self, name):
        return self.state.setdefault(name, dict(position=None, day="", count=0, wait_until=""))

    def _close(self, name, price, reason, t):
        st = self._st(name)
        pos = st["position"]
        exit_ = pr.fill(price, -pos["side"])
        diary(kind="trade", variant=name, time=pos["time"], exit_time=str(t), side=pos["side"], entry=pos["entry"],
              exit=exit_, reason=reason, net=round(pr.net_pnl(pos["side"], pos["entry"], exit_), 1), **pos["cond"])
        st["position"] = None
        st["wait_until"] = str(t + pd.Timedelta(minutes=15 * pr.BASE["cooldown_bars"]))

    def _exits(self, name, p, last, bid, ask, t):
        pos = self._st(name)["position"]
        if not pos:
            return
        side = pos["side"]
        if pd.Timestamp(pos["time"]).normalize() != t.normalize():  # the app was off at square-off time
            day = self.bars[self.bars.index.normalize() == pd.Timestamp(pos["time"]).normalize()]
            self._close(name, float(day["Close"].iloc[-1]) if len(day) else last, "Square off (app was off)", t)
            return
        if side * (last - pos["stop"]) <= 0:
            self._close(name, last, "Stop loss", t)
        elif side * (last - pos["target"]) >= 0:
            self._close(name, pos["target"], "Take profit", t)
        elif f"{t:%H:%M}" >= p["square_off"]:
            self._close(name, last, "Square off", t)

    def _decide(self, last, bid, ask, t):
        """Called once a 15m bar has finished: each version looks at it."""
        f = pr.features(self.bars.tail(900))
        i = len(f) - 1
        bar_time = f.index[i]
        for name, p in variants().items():
            st = self._st(name)
            day = str(bar_time.date())
            if st["day"] != day:
                st["day"], st["count"] = day, 0
            side = pr.signal(pr.zscore(f, p["window"]).iat[i], p)
            atr = f["atr"].iat[i]
            if not side or atr != atr or not pr.in_hours(bar_time, p):
                continue
            cond = pr.conditions(f.iloc[i], side, bar_time)
            if st["position"]:
                continue
            why = ("daily limit" if st["count"] >= p["max_per_day"] else
                   "cooldown" if st["wait_until"] and t < pd.Timestamp(st["wait_until"]) else
                   f"rule: skip {pr.blocked_by(cond, p)}" if pr.blocked_by(cond, p) else "")
            diary(kind="signal", variant=name, time=str(bar_time), side=side, taken=not why, blocked=why, price=last, **cond)
            if why:
                continue
            entry = pr.fill(last, side)  # same cost model as the backtest
            st["position"] = dict(side=side, time=str(t), entry=entry, stop=entry - side * p["sl_atr"] * atr,
                                  target=entry + side * p["sl_atr"] * p["tp_rr"] * atr, cond=cond)
            st["count"] += 1

    def step(self, last, bid, ask, t):
        """One price. `t` is IST."""
        for name, p in variants().items():
            self._exits(name, p, last, bid, ask, t)
        start = t.floor("15min")
        if self.bar is None or self.bar["start"] != start:
            done, was_partial = self.bar, self.partial
            if done is not None:
                row = pd.DataFrame([[done["o"], done["h"], done["l"], done["c"]]], index=[done["start"]],
                                   columns=["Open", "High", "Low", "Close"])
                if not was_partial:
                    DIR.mkdir(parents=True, exist_ok=True)
                    f = DIR / "bars.csv"
                    row.to_csv(f, mode="a", header=not f.exists())
                self.bars = pd.concat([self.bars[self.bars.index != done["start"]], row]).sort_index()
                self.partial = False
                if not was_partial and start - done["start"] <= pd.Timedelta(minutes=15):
                    self._decide(last, bid, ask, t)
            self.bar = dict(start=start, o=last, h=last, l=last, c=last)
        else:
            self.bar.update(h=max(self.bar["h"], last), l=min(self.bar["l"], last), c=last)
        _write_json(DIR / "state.json", self.state)


def market_open(t):
    return t.dayofweek < 5 and "09:00" <= f"{t:%H:%M}" < "23:30"


def status():
    return _read_json(DIR / "status.json", {})


def run():
    from . import practice_learn
    r, noted = Runner(), ""
    while True:
        t, err, price = now_ist(), "", None
        try:
            if market_open(t):
                price, bid, ask = quote()
                r.step(price, bid, ask, t)
            else:
                r.bar, r.partial = None, True
                day = str(t.date())
                if noted != day and t.dayofweek < 5 and f"{t:%H:%M}" >= "23:30":
                    practice_learn.learn()
                    practice_learn.daily_note()
                    noted = day
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:200]
        _write_json(DIR / "status.json", dict(at=str(t), price=price, error=err, market_open=market_open(t),
                                              history_to=str(r.bars.index[-1])))
        time.sleep(POLL if not err else 30)


if __name__ == "__main__":
    run()

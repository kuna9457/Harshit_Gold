"""Records every Upstox feed update of the chosen MCX gold contracts, for backtesting later. Start / stop from the app;
it runs on its own (no trading session needed) and carries on after a restart.

Storage: MongoDB collection "tickdata", one document per contract per minute holding that minute's rows as zlib-compressed
CSV (about 20 bytes a row, against about 300 as one document per tick). Nothing expires. Without MongoDB the same
documents go to data/live/tickdata/. Recording stops by itself at the size limit, so it cannot fill the database the
trade journal needs. Read it back with load(day, contract).

Upstox sends a snapshot whenever something changes; it does not promise every single exchange trade. Day volume (vtt)
lets a backtest recover the volume traded between two rows.
"""
import base64
import io
import json
import threading
import time
import uuid
import zlib
from datetime import datetime, timezone

import pandas as pd

from . import journal, store, ticks, upstox

FIELDS = ["recv_ms", "ltt_ms", "ltp", "ltq", "volume_day", "bid", "bid_qty", "ask", "ask_qty", "total_buy_qty", "total_sell_qty",
          "oi", "atp"]
COLL = "tickdata"
DEFAULT = dict(on=False, underlyings=["GOLDM"], limit_mb=300)
FLUSH = 10  # seconds between writes of the minute in progress

_LOCK = threading.RLock()
_BUF = {}  # chunk id -> dict(contract, underlying, minute, rows)
_ATTACHED = {}  # underlying -> (stream, listener)
_LAST = {}  # underlying -> the last row written, to skip messages that changed nothing recorded
_RUN = uuid.uuid4().hex[:6]  # a restart inside a minute must not overwrite the rows written before it
STATE = dict(rows=0, last_row=0.0, error="", written_at=None, checked=0.0)
_THREAD = None


def _mongo():
    return store.store.db if isinstance(store.store, store.MongoStore) else None


def _dir():
    return store.DATA / "live" / "tickdata"


def config():
    db = _mongo()
    if db is not None:
        d = db.recorder.find_one({"_id": "config"}) or {}
    else:
        f = _dir() / "config.json"
        d = json.loads(f.read_text()) if f.exists() else {}
    return {k: d.get(k, v) for k, v in DEFAULT.items()}


def _save_config(c):
    db = _mongo()
    if db is not None:
        db.recorder.replace_one({"_id": "config"}, dict(c, _id="config"), upsert=True)
    else:
        _dir().mkdir(parents=True, exist_ok=True)
        (_dir() / "config.json").write_text(json.dumps(c))


def row_from(f, now):
    """One row from an Upstox feed message, or None when it carries no market data."""
    if f is None:
        return None
    full = f.HasField("fullFeed")
    ff = f.fullFeed.marketFF if full else None
    lt = ff.ltpc if full else f.ltpc
    if not lt.ltp:
        return None
    q = ff.marketLevel.bidAskQuote[0] if full and len(ff.marketLevel.bidAskQuote) else None
    g = (lambda k: getattr(ff, k)) if full else (lambda k: 0)
    return [int(now * 1000), int(lt.ltt), lt.ltp, int(lt.ltq), int(g("vtt")),
            q.bidP if q else 0, int(q.bidQ) if q else 0, q.askP if q else 0, int(q.askQ) if q else 0,
            int(g("tbq")), int(g("tsq")), int(g("oi")), g("atp")]


def add(underlying, contract, row):
    if row is None or _LAST.get(underlying) == row[1:]:
        return
    _LAST[underlying] = row[1:]
    minute = row[0] // 60000 * 60000
    key = f"{contract}|{minute}|{_RUN}"
    with _LOCK:
        c = _BUF.get(key)
        if c is None:
            c = _BUF[key] = dict(contract=contract, underlying=underlying, minute=minute, rows=[], dirty=True)
        c["rows"].append(row)
        c["dirty"] = True
        STATE["rows"] += 1
        STATE["last_row"] = row[0] / 1000


def _listener(underlying):
    def on_message(stream):
        if getattr(stream, "backup", False):  # recordings stay Upstox-only
            return
        try:
            add(underlying, stream.contract or underlying, row_from(getattr(stream, "raw", None), stream.last_msg))
        except Exception as e:
            STATE["error"] = f"{type(e).__name__}: {e}"[:200]
    return on_message


def _attach(wanted):
    for u in list(_ATTACHED):
        if u not in wanted:
            s, fn = _ATTACHED.pop(u)
            s.remove_listener(fn)
    for u in wanted:
        s = ticks.get_stream(upstox.PREFIX + u)
        old = _ATTACHED.get(u)
        if old is None or old[0] is not s:  # first time, or the feed was restarted
            fn = _listener(u)
            s.add_listener(fn)
            _ATTACHED[u] = (s, fn)


def _doc(key, c):
    text = "\n".join(",".join(f"{v:.10g}" if isinstance(v, float) else str(v) for v in r) for r in c["rows"])
    data = zlib.compress(text.encode(), 6)
    t = datetime.fromtimestamp(c["minute"] / 1000, timezone.utc).replace(tzinfo=None)
    day = f"{pd.Timestamp(t) + upstox.IST:%Y-%m-%d}"
    return dict(_id=key, contract=c["contract"], underlying=c["underlying"], day=day, minute=t, rows=len(c["rows"]),
                bytes=len(data), data=data)


def flush():
    """Writes every changed minute; finished minutes leave memory only once they are safely stored."""
    with _LOCK:
        todo = [(k, _doc(k, c), len(c["rows"])) for k, c in _BUF.items() if c["dirty"]]
    now_min = int(time.time() * 1000) // 60000 * 60000
    try:
        db = _mongo()
        for key, d, n in todo:
            if db is not None:
                db[COLL].replace_one({"_id": key}, d, upsert=True)
            else:
                folder = _dir() / d["day"]
                folder.mkdir(parents=True, exist_ok=True)
                out = dict(d, minute=d["minute"].isoformat(), data=base64.b64encode(d["data"]).decode())
                (folder / (key.replace("|", "_").replace(" ", "-") + ".json")).write_text(json.dumps(out))
            with _LOCK:
                c = _BUF.get(key)
                if c and len(c["rows"]) == n:
                    c["dirty"] = False
        if todo:
            STATE["written_at"] = datetime.now(timezone.utc).replace(tzinfo=None)
        STATE["error"] = ""
    except Exception as e:
        STATE["error"] = journal.mask(f"tick data not saved yet, retrying: {type(e).__name__}: {e}")[:250]
    with _LOCK:
        for key in [k for k, c in _BUF.items() if c["minute"] < now_min and not c["dirty"]]:
            del _BUF[key]
        while len(_BUF) > 1500:  # a day of unsaved minutes: drop the oldest rather than run out of memory
            del _BUF[min(_BUF, key=lambda k: _BUF[k]["minute"])]


def _chunks(day=None, contract=None, data=True):
    db = _mongo()
    if db is not None:
        q = {k: v for k, v in (("day", day), ("contract", contract)) if v}
        return db[COLL].find(q, None if data else {"data": 0}).sort("minute", 1)
    out = []
    for f in _dir().glob(f"{day or '*'}/*.json"):
        d = json.loads(f.read_text())
        if not contract or d["contract"] == contract:
            d["data"] = base64.b64decode(d["data"]) if data else None
            out.append(d)
    return sorted(out, key=lambda d: str(d["minute"]))


def days():
    """One line per recorded day (IST) and contract, newest first."""
    g = {}
    for d in _chunks(data=False):
        k = (d["day"], d["contract"])
        x = g.setdefault(k, dict(day=k[0], contract=k[1], rows=0, bytes=0, first=d["minute"], last=d["minute"]))
        x["rows"] += d["rows"]
        x["bytes"] += d["bytes"]
        x["last"] = d["minute"]
    return sorted(g.values(), key=lambda x: (x["day"], x["contract"]), reverse=True)


def database_mb():
    """Space the whole database uses (data and indexes), or the files without MongoDB."""
    db = _mongo()
    if db is None:
        return sum(f.stat().st_size for f in _dir().glob("*/*.json")) / 1e6 if _dir().exists() else 0.0
    s = db.command("dbStats")
    return (s["dataSize"] + s["indexSize"]) / 1e6


def csv_lines(day, contract):
    """The day's rows as CSV text, a piece at a time."""
    yield ",".join(["time_ist"] + FIELDS) + "\n"
    for d in _chunks(day, contract):
        out = []
        for line in zlib.decompress(d["data"]).decode().splitlines():
            t = pd.Timestamp(int(line.split(",", 1)[0]), unit="ms") + upstox.IST
            out.append(f"{t:%Y-%m-%d %H:%M:%S.%f}"[:-3] + "," + line)
        yield "\n".join(out) + "\n"


def load(day, contract):
    """One recorded day as a DataFrame for backtesting."""
    return pd.read_csv(io.StringIO("".join(csv_lines(day, contract))), parse_dates=["time_ist"])


def _run():
    while True:
        try:
            c = config()
            if c["on"] and time.time() - STATE["checked"] > 60:
                STATE["checked"] = time.time()
                used = database_mb()
                if used >= c["limit_mb"]:
                    c["on"] = False
                    _save_config(c)
                    journal.activity("tick recording stopped: size limit reached", "warning", used_mb=round(used, 1),
                                     limit_mb=c["limit_mb"])
            _attach(c["underlyings"] if c["on"] and upstox.configured() else [])
            flush()
        except Exception as e:
            STATE["error"] = journal.mask(f"{type(e).__name__}: {e}")[:250]
        time.sleep(FLUSH)


def ensure():
    """Starts the background writer (once). Recording itself follows the saved on / off switch."""
    global _THREAD
    with _LOCK:
        if _THREAD is None or not _THREAD.is_alive():
            _THREAD = threading.Thread(target=_run, daemon=True, name="tick-recorder")
            _THREAD.start()


def start(underlyings, limit_mb):
    c = dict(on=True, underlyings=list(underlyings), limit_mb=float(limit_mb))
    _save_config(c)
    STATE.update(rows=0, error="", checked=0.0)
    _attach(c["underlyings"])
    ensure()
    journal.activity("tick recording started", contracts=", ".join(c["underlyings"]), limit_mb=c["limit_mb"])


def stop():
    c = dict(config(), on=False)
    _save_config(c)
    _attach([])
    flush()
    journal.activity("tick recording stopped", rows=STATE["rows"])


def status():
    c = config()
    feeds = []
    for u, (s, _) in _ATTACHED.items():
        st = s.status()
        feeds.append(dict(underlying=u, contract=st.get("contract"), connected=st["connected"],
                          age=None if st["age"] == float("inf") else st["age"], error=st["error"]))
    return dict(c, rows_this_run=STATE["rows"], error=STATE["error"], written_at=STATE["written_at"], feeds=feeds,
                last_row_age=time.time() - STATE["last_row"] if STATE["last_row"] else None)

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
import zipfile
import zlib
from collections import deque
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import journal, store, ticks, upstox

FIELDS = ["recv_ms", "ltt_ms", "ltp", "ltq", "volume_day", "bid", "bid_qty", "ask", "ask_qty", "total_buy_qty", "total_sell_qty",
          "oi", "atp"]
LEVELS = 5  # price levels per side; levels 2-5 are recorded since Dec 2026, older rows simply end after "atp"
FIELDS += [f"{side}{n}{q}" for n in range(2, LEVELS + 1) for side in ("bid", "ask") for q in ("", "_qty")]
COLL = "tickdata"
DEFAULT = dict(on=False, underlyings=["GOLDM"], limit_mb=300)
FLUSH = 10  # seconds between writes of the minute in progress

_LOCK = threading.RLock()
_BUF = {}  # chunk id -> dict(contract, underlying, minute, rows)
_ATTACHED = {}  # underlying -> (stream, listener)
_LAST = {}  # underlying -> the last row written, to skip messages that changed nothing recorded
_RECENT = {}  # underlying -> [contract, deque of the last rows], for the live Market Depth page
RECENT_ROWS = 4000  # a little over an hour at about one update a second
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
    book = list(ff.marketLevel.bidAskQuote[:LEVELS]) if full else []
    q = book[0] if book else None
    deep = []
    for n in range(1, LEVELS):
        x = book[n] if n < len(book) else None
        deep += [x.bidP, int(x.bidQ), x.askP, int(x.askQ)] if x else [0, 0, 0, 0]
    g = (lambda k: getattr(ff, k)) if full else (lambda k: 0)
    return [int(now * 1000), int(lt.ltt), lt.ltp, int(lt.ltq), int(g("vtt")),
            q.bidP if q else 0, int(q.bidQ) if q else 0, q.askP if q else 0, int(q.askQ) if q else 0,
            int(g("tbq")), int(g("tsq")), int(g("oi")), g("atp")] + deep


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
        rec = _RECENT.get(underlying)
        if rec is None or rec[0] != contract:
            rec = _RECENT[underlying] = [contract, deque(_stored_tail(contract, row[0]), maxlen=RECENT_ROWS)]
        rec[1].append(row)
        STATE["rows"] += 1
        STATE["last_row"] = row[0] / 1000


def _pad(line):
    """A stored row with the empty columns that rows recorded before the 5-level upgrade do not have."""
    return line + "," * (len(FIELDS) - 1 - line.count(","))


def _stored_tail(contract, before_ms, minutes=60):
    """Rows saved just before a restart, so the live page does not start empty."""
    db = _mongo()
    if db is None:
        return []
    try:
        since = datetime.fromtimestamp(before_ms / 1000, timezone.utc).replace(tzinfo=None) - timedelta(minutes=minutes)
        out = []
        for d in db[COLL].find({"contract": contract, "minute": {"$gte": since}}).sort("minute", 1):
            out += [[float(v) if v else float("nan") for v in _pad(x).split(",")]
                    for x in zlib.decompress(d["data"]).decode().splitlines()]
        return [r for r in out if r[0] < before_ms]
    except Exception:
        return []


def recent(underlying):
    """(contract, the last rows as a DataFrame) from memory; (None, None) before the first update."""
    with _LOCK:
        rec = _RECENT.get(underlying)
        if rec is None:
            return None, None
        contract, rows = rec[0], list(rec[1])
    return contract, pd.DataFrame(rows, columns=FIELDS, dtype=float)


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
            out.append(f"{t:%Y-%m-%d %H:%M:%S.%f}"[:-3] + "," + _pad(line))
        yield "\n".join(out) + "\n"


def between(underlying, t0, t1):
    """Rows with t0 < recv_ms <= t1 (epoch ms) as a DataFrame; during a contract change the newer contract only."""
    at = lambda ms: datetime.fromtimestamp(ms // 60000 * 60, timezone.utc).replace(tzinfo=None)
    db = _mongo()
    if db is not None:
        docs = list(db[COLL].find({"minute": {"$gte": at(t0), "$lte": at(t1)}, "underlying": underlying}).sort("minute", 1))
    else:
        docs = [d for d in _chunks() if d["underlying"] == underlying and at(t0) <= pd.Timestamp(d["minute"]) <= at(t1)]
    if not docs:
        return pd.DataFrame(columns=FIELDS, dtype=float)
    text = [_pad(x) for d in docs if d["contract"] == docs[-1]["contract"] for x in zlib.decompress(d["data"]).decode().splitlines()]
    f = pd.read_csv(io.StringIO("\n".join(text)), names=FIELDS, header=None).sort_values("recv_ms", kind="stable")
    return f[(f.recv_ms > t0) & (f.recv_ms <= t1)].reset_index(drop=True)


class _Pipe:
    """What zipfile writes to: hands the bytes on at once, so the zip never sits in memory."""
    def __init__(self):
        self.parts = []

    def write(self, b):
        self.parts.append(bytes(b))
        return len(b)

    def flush(self):
        pass

    def take(self):
        out, self.parts = b"".join(self.parts), []
        return out


def zip_all():
    """Every recorded day as one zip (a CSV per day and contract), a piece at a time."""
    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for d in days():
            with z.open(csv_name(d["day"], d["contract"]), "w", force_zip64=True) as f:
                for text in csv_lines(d["day"], d["contract"]):
                    f.write(text.encode())
                    if pipe.parts:
                        yield pipe.take()
    yield pipe.take()


def csv_name(day, contract):
    return f"ticks_{contract.replace(' ', '-')}_{day}.csv"


def delete(day, contract):
    """Removes one recorded day of one contract for good. Returns the number of rows removed."""
    if not day or not contract:
        raise ValueError("day and contract are both needed")
    if config()["on"] and day == f"{pd.Timestamp.now(tz='UTC').tz_localize(None) + upstox.IST:%Y-%m-%d}":
        raise ValueError("Today is still being recorded: stop recording first, or delete it tomorrow")
    rows = sum(d["rows"] for d in _chunks(day, contract, data=False))
    db = _mongo()
    if db is not None:
        db[COLL].delete_many({"day": day, "contract": contract})
    else:
        for f in _dir().glob(f"{day}/*.json"):
            if json.loads(f.read_text())["contract"] == contract:
                f.unlink()
    journal.activity("recorded ticks deleted", "warning", day=day, contract=contract, rows=rows)
    return rows


def load(day, contract):
    """One recorded day as a DataFrame for backtesting."""
    return pd.read_csv(io.StringIO("".join(csv_lines(day, contract))), parse_dates=["time_ist"])


def pieces(day, contract, minutes=60):
    """The same day in small DataFrames (about an hour each), without the text time column."""
    text, n = [], 0
    def frame():
        return pd.read_csv(io.StringIO("\n".join(text)), names=FIELDS, header=None)
    for d in _chunks(day, contract):
        text += [_pad(x) for x in zlib.decompress(d["data"]).decode().splitlines()]
        n += 1
        if n >= minutes:
            yield frame()
            text, n = [], 0
    if text:
        yield frame()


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

"""Records everything the Gold MCX live trader sees and does. MongoDB when MONGODB_URI is set, else data/live/journal/*.jsonl.

  activity   session start / stop, feed up / down, new token, every recalculation and its reason, errors
  signals    each daily score when first seen: score, every factor's raw value, z-score and signal (never changed afterwards)
  checks     the red / green checklist: after each recalculation and whenever a light changes
  trades     one document per trade, open then closed
  positions  the open position once a minute while the market sends ticks
  ticks      every exchange trade with its bid / ask (MongoDB only; deleted after MONGODB_TICK_DAYS days, default 30)

Nothing here may slow or stop trading: records go into a queue and one background thread writes them. If MongoDB is down
they go to data/live/journal/spool.jsonl and are sent when it is back. Every record has its own _id, so a resend never
makes a duplicate. Times are UTC. Tokens and passwords are never recorded.
"""
import atexit
import json
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from . import store, upstox

KINDS = ["activity", "signals", "checks", "trades", "positions", "ticks"]
DIR = store.DATA / "live" / "journal"
TICK_DAYS = int(os.environ.get("MONGODB_TICK_DAYS") or 30)
MAX_QUEUE = 50_000
_Q, _LOCK, _WLOCK = deque(), threading.Lock(), threading.Lock()
STATE = dict(written=0, dropped=0, error="", last_write=None)
_T, _INDEXED = {}, set()


def mongo():
    return getattr(store.store, "db", None)


def mask(s):
    s = re.sub(r"//[^@/\s]+@", "//***@", str(s))
    return re.sub(r"(eyJ[\w\-]+(\.[\w\-]+)*|Bearer\s+\S+)", "***", s)


def clean(v):
    """Plain values MongoDB accepts; NaN / NaT become None, timestamps become UTC datetimes."""
    if isinstance(v, dict):
        return {str(k).replace(".", "_").replace("$", "_"): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [clean(x) for x in v]
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, np.datetime64):
        v = pd.Timestamp(v)
        if v is pd.NaT:
            return None
    if isinstance(v, pd.Timestamp):
        v = v.floor("ms").to_pydatetime()
    if isinstance(v, datetime):
        return v.astimezone(timezone.utc).replace(tzinfo=None) if v.tzinfo else v
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, str):
        return mask(v)
    return v if isinstance(v, (bool, int, float)) else mask(v)


def _utc():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def record(kind, doc, key=None, once=False):
    """Queue one record. key = fixed _id (the document is replaced; with once=True only the first is kept)."""
    try:
        if kind == "ticks" and mongo() is None:
            return
        d = clean(doc)
        d.setdefault("time", _utc())
        mode = "insert" if key is None else "once" if once else "replace"
        with _LOCK:
            if len(_Q) >= MAX_QUEUE:
                STATE["dropped"] += 1
                if kind == "ticks":
                    return
                _Q.popleft()
            _Q.append((kind, mode, {"_id": key or uuid.uuid4().hex, **d}))
        if not (_T.get("t") and _T["t"].is_alive()):
            with _LOCK:
                if not (_T.get("t") and _T["t"].is_alive()):
                    _T["t"] = threading.Thread(target=_run, daemon=True, name="journal")
                    _T["t"].start()
    except Exception as e:  # recording must never break trading
        STATE["error"] = mask(f"{type(e).__name__}: {e}")[:200]


def activity(event, level="info", **info):
    record("activity", dict(event=event, level=level, **info))


# ---------------------------------------------------------------- writing
def _dump(items):
    return "".join(json.dumps(dict(k=k, m=m, d=d), default=lambda x: {"$t": x.isoformat()}) + "\n" for k, m, d in items)


def _load(line):
    r = json.loads(line, object_hook=lambda o: datetime.fromisoformat(o["$t"]) if set(o) == {"$t"} else o)
    return r["k"], r["m"], r["d"]


def _indexes(db):
    if id(db) in _INDEXED:
        return
    for k in KINDS:
        if k == "ticks":
            db[k].create_index("time", expireAfterSeconds=TICK_DAYS * 86400)
        else:
            db[k].create_index([("time", -1)])
        db[k].create_index([("session", 1), ("time", -1)])
    _INDEXED.add(id(db))


def _write_mongo(db, items):
    from pymongo import InsertOne, ReplaceOne, UpdateOne
    from pymongo.errors import BulkWriteError
    _indexes(db)
    by = {}
    for k, m, d in items:
        if m == "insert":
            op = InsertOne(d)
        elif m == "replace":
            op = ReplaceOne({"_id": d["_id"]}, d, upsert=True)
        else:
            op = UpdateOne({"_id": d["_id"]}, {"$setOnInsert": {a: b for a, b in d.items() if a != "_id"}}, upsert=True)
        by.setdefault(k, []).append(op)
    for k, ops in by.items():
        try:
            db[k].bulk_write(ops, ordered=(k == "trades"))
        except BulkWriteError as e:
            if any(x.get("code") != 11000 for x in e.details.get("writeErrors", [])) or e.details.get("writeConcernErrors"):
                raise  # 11000 = already stored by an earlier attempt


def flush():
    with _WLOCK:
        with _LOCK:
            items = list(_Q)
            _Q.clear()
        db = mongo()
        spool = DIR / "spool.jsonl"
        if db is not None:
            try:
                if spool.exists():  # what could not be sent earlier goes first
                    old = [_load(x) for x in spool.read_text(encoding="utf-8").splitlines() if x.strip()]
                    for i in range(0, len(old), 1000):
                        _write_mongo(db, old[i:i + 1000])
                    spool.unlink()
                    STATE["written"] += len(old)
                if items:
                    _write_mongo(db, items)
                STATE["error"] = ""
            except Exception as e:
                STATE["error"] = mask(f"MongoDB write failed, kept in a local file until it works: {type(e).__name__}: {e}")[:250]
                if items:
                    DIR.mkdir(parents=True, exist_ok=True)
                    with spool.open("a", encoding="utf-8") as fh:
                        fh.write(_dump(items))
                return False
        elif items:
            DIR.mkdir(parents=True, exist_ok=True)
            for it in items:
                with (DIR / f"{it[0]}.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(_dump([it]))
        if items:
            STATE["written"] += len(items)
            STATE["last_write"] = _utc()
        return True


def _run():
    wait = 2
    while True:
        time.sleep(wait)
        try:
            wait = 2 if flush() else 30
        except Exception as e:
            STATE["error"] = mask(f"{type(e).__name__}: {e}")[:200]
            wait = 30


def _exit():
    try:
        flush()
    except Exception:
        pass


atexit.register(_exit)


# ---------------------------------------------------------------- reading (for the app)
def read(kind, limit=500, session=None):
    """Newest first."""
    db = mongo()
    if db is not None:
        q = {"session": session} if session else {}
        rows = list(db[kind].find(q).sort("time", -1).limit(int(limit)))
    else:
        f = DIR / f"{kind}.jsonl"
        if not f.exists():
            return pd.DataFrame()
        keep = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                _, m, d = _load(line)
            except ValueError:
                continue  # a line cut off by a power loss
            if (session and d.get("session") != session) or (m == "once" and d["_id"] in keep):
                continue
            keep[d["_id"]] = d
        rows = sorted(keep.values(), key=lambda d: d["time"], reverse=True)[:int(limit)]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.insert(0, "time_ist", pd.to_datetime(df["time"]) + upstox.IST)
    return df.drop(columns=["_id", "time"])


def counts():
    db = mongo()
    if db is not None:
        return {k: db[k].estimated_document_count() for k in KINDS}
    return {k: sum(1 for _ in (DIR / f"{k}.jsonl").open(encoding="utf-8")) if (DIR / f"{k}.jsonl").exists() else 0 for k in KINDS}


# ---------------------------------------------------------------- what the trader records
def log_snapshot(sess, snap, reason, price, at):
    """After a recalculation: new signals and the state of every trade."""
    sid, u = sess["started"], sess["underlying"]
    start = pd.Timestamp(sid).normalize() - pd.Timedelta(days=7)
    sig = snap["sig"]
    from .config import FACTORS
    for t in sig.index[(sig.index >= start) & sig["score"].notna()]:
        r = sig.loc[t]
        fr = sess.get("scores", {}).get(f"{t:%Y-%m-%d}")
        record("signals", dict(session=sid, underlying=u, signal_day=t, score=fr[0] if fr else r["score"],
                               first_seen=pd.Timestamp(fr[1]) if fr else None, time=pd.Timestamp(fr[1]) if fr else at,
                               entry_threshold=snap["params"]["entry_threshold"], exit_threshold=snap["params"]["exit_threshold"],
                               factors={k: dict(raw=r.get(f"raw_{k}"), z=r.get(f"z_{k}"), signal=r.get(f"sig_{k}"),
                                                used=bool(snap["params"][f"inc_{k}"]), weight=snap["params"][f"w_{k}"])
                                        for k in FACTORS}),
               key=f"{sid}|{u}|{t:%Y-%m-%d}", once=True)
    res = snap.get("res")
    if res is not None:
        for _, t in res["trades"].iterrows():
            d = t.to_dict()
            is_open = d["exit_reason"] == "End of test"
            if is_open:
                d = {k: v for k, v in d.items() if k in ("side", "qty", "entry_date", "entry_price", "entry_score")}
            record("trades", dict(d, session=sid, underlying=u, status="open" if is_open else "closed", time=t["entry_date"],
                                  updated=at, lots=t["qty"] / snap["params"]["lot_units"], stop=snap["stop"] if is_open else None,
                                  target=snap["target"] if is_open else None),
                   key=f"{sid}|{u}|{t['side']}|{t['entry_date']}")
    activity("recalculated", session=sid, underlying=u, reason=reason, price=price, next=snap["next"],
             position=snap["position"]["side"] if snap["position"] else "flat")


def log_checks(sess, fdf, gdf, verdict, price, reason):
    record("checks", dict(session=sess["started"], underlying=sess["underlying"], reason=reason, price=price,
                          verdict=verdict[1], verdict_light=verdict[0],
                          passed=int((gdf[""] == "🟢").sum()), blocked=int((gdf[""] == "🔴").sum()),
                          gates=[dict(light=r[""], stage=r["Stage"], check=r["Check"], now=r["Now"], needed=r["Needed"])
                                 for _, r in gdf.iterrows()],
                          factors=[dict(light=r[""], factor=r["Factor"], reading=r["Reading"], raw=r["Raw value"], z=r["Z-score"],
                                        signal=r["Signal (-1..+1)"], adds=r["Adds to score"]) for _, r in fdf.iterrows()]))


def log_position(sess, snap, pd_, price):
    record("positions", dict(session=sess["started"], underlying=sess["underlying"], side=pd_["side"], price=price,
                             entry=pd_["entry"], stop=pd_["stop"], target=pd_["target"], pnl=pd_["pnl"], r=pd_["r"],
                             best=pd_["best"], worst=pd_["worst"], lots=snap["position"]["lots"]))


upstox.on_event = activity  # feed up / down, new token

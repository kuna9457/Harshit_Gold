"""Web API for the frontend (frontend/). Run:  uvicorn api:app --host 127.0.0.1 --port 8000

This process hosts the Gold MCX live paper trader: it resumes a running session on startup, so a restart or reboot does
not stop trading. Everything the trader sees and does is recorded by gold_bot/journal.py (MongoDB when MONGODB_URI is set).
Only ONE process may host the trader (Upstox allows one market-data websocket per account): when this API runs, start the
Streamlit app with MCX_TRADER_OFF=1.
Login: set APP_PASSWORD in .env to require one; without it the API is open. Paper only: no order is ever sent.
"""
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
import warnings
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from gold_bot import depth, journal, kotak, macro, mcx_live, recorder, store, upstox
from gold_bot.config import CATEGORY_ORDER, COST_FIELDS, COST_PRESETS, DEFAULT_PARAMS, FACTORS, GROUP_ORDER, PARAMS

warnings.filterwarnings("ignore")
VERSION = "1.0"
app = FastAPI(title="Gold MCX bot", docs_url=None, redoc_url=None)
# A frontend on another address (e.g. Vercel with VITE_API_URL set) may call the API directly.
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origin_regex=os.environ.get("CORS_ORIGINS", r"https://[a-z0-9-]+\.vercel\.app|http://localhost:5173"),
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
_CACHE = {}


# ---------------------------------------------------------------- helpers
def js(v):
    """JSON-safe copy: NaN / inf -> None, timestamps -> ISO text (UTC unless said otherwise), frames -> list of rows."""
    if isinstance(v, pd.DataFrame):
        return [js(r) for r in v.to_dict("records")]
    if isinstance(v, pd.Series):
        return js(v.to_dict())
    if isinstance(v, dict):
        return {str(k): js(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [js(x) for x in v]
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, np.datetime64):
        v = pd.Timestamp(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return None if pd.isna(v) else pd.Timestamp(v).isoformat(timespec="seconds")
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def cached(key, seconds, fn):
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < seconds:
        return hit[1]
    try:
        val = fn()
    except Exception as e:
        val = {"error": journal.mask(f"{e}")[:200]}
    _CACHE[key] = (time.time(), val)
    return val


def ist_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None) + upstox.IST


def market_open():
    n = ist_now()
    return bool(n.dayofweek < 5 and 9 * 60 <= n.hour * 60 + n.minute < 23 * 60 + 30)


# ---------------------------------------------------------------- login (only when APP_PASSWORD is set)
def _pw():
    return os.environ.get("APP_PASSWORD", "").strip()


def _token():
    return hmac.new(_pw().encode(), b"gold-mcx-session", hashlib.sha256).hexdigest()


def auth(request: Request):
    if not _pw():
        return
    got = request.cookies.get("gold_session") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not got or not hmac.compare_digest(got, _token()):
        raise HTTPException(401, "Please log in")


def write_guard(request: Request):
    """State-changing calls must come from the app (a plain cross-site form cannot set this header)."""
    if request.headers.get("x-requested-with") != "nexus":
        raise HTTPException(403, "Refused")


@app.post("/api/login")
def login(request: Request, response: Response, body: dict = Body(...)):
    if not _pw():
        return {"ok": True, "token": ""}
    if not hmac.compare_digest(str(body.get("password", "")), _pw()):
        time.sleep(1)
        raise HTTPException(401, "Wrong password")
    https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie("gold_session", _token(), httponly=True, samesite="lax", secure=https, max_age=365 * 86400)
    return {"ok": True, "token": _token()}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("gold_session")
    return {"ok": True}


@app.get("/api/me", dependencies=[Depends(auth)])
def me():
    return {"role": "admin", "control": True, "demo": False, "login": bool(_pw())}


# ---------------------------------------------------------------- live state
def trader():
    sess = mcx_live.get()
    return (sess, mcx_live.trader(sess)) if sess else (None, None)


def token_state():
    def check():
        if not upstox.configured():
            return {"ok": False, "text": "no token"}
        exp = None
        try:
            import base64, json
            part = upstox.token().split(".")[1]
            exp = json.loads(base64.urlsafe_b64decode(part + "==")).get("exp")
        except Exception:
            pass
        try:
            return {"ok": True, "text": "connected", "account": upstox.check(), "expires": exp}
        except Exception as e:
            msg = journal.mask(e)
            if "401" in msg:
                return {"ok": False, "text": "token expired or invalid", "expires": exp}
            # Analytics tokens cannot read the profile without a whitelisted static IP, but market data still works
            return {"ok": True, "text": "connected (profile not readable)", "note": msg[:160], "expires": exp}
    return cached("token", 60, check)


def feed(stream):
    st = stream.status()
    buy_lv = getattr(stream, "depth_buy", [])[:5]
    sell_lv = getattr(stream, "depth_sell", [])[:5]
    slip = stream.estimate_fill(+1, 1.0) if (buy_lv or sell_lv) else None
    return dict(connected=st["connected"], source=st.get("source"), tick_age=None if st["age"] == float("inf") else st["age"],
                trade_age=None if st["trade_age"] == float("inf") else st["trade_age"],
                latency_ms=st["latency"] * 1000 if st["latency"] == st["latency"] else None, rate=st["rate"],
                messages=st["messages"], trades=st["trades"], reconnects=st["reconnects"], contract=st["contract"],
                market=st["market"], error=st["error"], ltp=stream.last, ltq=stream.last_qty, bid=stream.bid, ask=stream.ask,
                ltt=pd.Timestamp(stream.ltt, unit="s") if stream.ltt else None, day=stream.day,
                depth_buy=buy_lv, depth_sell=sell_lv,
                slippage_1lot_bps=slip["slippage_bps"] if slip else None,
                spread=slip["spread"] if slip else (stream.ask - stream.bid if stream.bid == stream.bid and stream.ask == stream.ask else None))


def money(sess, snap, trd):
    pos, closed = snap["position"], snap["closed"]
    lp = mcx_live.last_price(trd.stream)
    px = lp if lp is not None else snap["price"]["price"]
    unreal = (1 if pos["side"] == "Long" else -1) * pos["qty"] * (px - pos["entry_price"]) if pos is not None else 0.0
    realised = float(closed["net_pnl"].sum()) if not closed.empty else 0.0
    cap = sess["capital"]
    eq = cap + realised + unreal
    before = snap["equity"][snap["equity"].index < ist_now().normalize()] if snap["equity"] is not None else []
    day = eq - (float(before.iloc[-1]) if len(before) else cap)
    return dict(price=px, capital=cap, realised=realised, unrealised=unreal, total=realised + unreal, today=day, equity=eq,
                total_pct=(realised + unreal) / cap * 100, closed=len(closed))


@app.get("/api/overview", dependencies=[Depends(auth)])
def overview():
    sess, trd = trader()
    out = dict(version=VERSION, market_open=market_open(), now_ist=ist_now(), storage=store.store.name,
               storage_error=store.error, journal=dict(journal.STATE), token=token_state(), session=None)
    if sess is None:
        return js(out)
    sp = {**DEFAULT_PARAMS, **sess["params"]}
    out["session"] = dict(strategy=sess["strategy"], underlying=sess["underlying"], started=sess["started"],
                          mode=sess.get("mode", "daily"), capital=sess["capital"], fixed_lots=sp.get("fixed_lots"),
                          lot_units=sp["lot_units"], upstox_auto=bool(sess.get("upstox_auto")),
                          contract_spec=sess.get("contract_spec"), upstox_meta=sess.get("upstox_meta"))
    out["feed"] = feed(trd.stream)
    out["trader"] = dict(ticks=trd.ticks, recalcs=trd.recalcs, error=trd.error, last=trd.last_trigger,
                         last_at=trd.last_trigger_at, calc_ms=trd.last_calc_ms,
                         log=[dict(time=t, reason=r, price=p) for t, r, p in list(trd.trigger_log)[::-1][:20]])
    snap = trd.snap
    if snap is None:
        out["state"] = "starting"
        return js(out)
    out["state"] = "running"
    out["money"] = money(sess, snap, trd)
    out["next"] = snap["next"]
    px = out["money"]["price"]
    pdt = mcx_live.position_details(snap, sess, px)
    if pdt is not None:
        out["position"] = dict({k: v for k, v in pdt.items() if k != "table"}, lots=snap["position"]["lots"],
                               entry_date=snap["position"]["entry_date"], qty=snap["position"]["qty"],
                               rows=pdt["table"].values.tolist())
    m = snap["macro"]
    out["data"] = dict(last_day=m["last_day"], fetched=m["fetched"], updating=m["updating"], stale=m["stale"], error=m.get("error"))
    out["late_days"] = [d for d in snap["late_days"] if d >= pd.Timestamp(sess["started"]).normalize()]
    return js(out)


@app.get("/api/live", dependencies=[Depends(auth)])
def live(seconds: int = 300):
    """Everything for the Live page: overview + checklist + tape + recent ticks + daily bars."""
    out = overview()
    sess, trd = trader()
    if sess is None or trd.snap is None:
        return out
    snap, s = trd.snap, trd.stream
    fdf, gdf, verdict = mcx_live.checklist(snap, sess, mcx_live.last_price(s))
    out["checklist"] = js(dict(factors=fdf.rename(columns={"": "light"}), gates=gdf.rename(columns={"": "light"}),
                               verdict=dict(light=verdict[0], text=verdict[1]), score=float(fdf["Adds to score"].sum())))
    lt, md = s.recent_ltp(min(seconds, 3600)), s.recent_mid(min(seconds, 3600))
    out["ticks"] = js(dict(ltp=[[t.isoformat(), p] for t, p in zip(lt["time"] + upstox.IST, lt["ltp"])],
                           mid=[[t.isoformat(), p] for t, p in zip(md["time"] + upstox.IST, md["mid"])]))
    out["tape"] = js(s.tape(15).rename(columns={"Time (IST)": "time", "Price": "price", "Lots": "lots", "Aggressor": "side"}))
    f = snap["feat"]
    w = f[f.index >= f.index[-1] - pd.Timedelta(days=90)]
    out["bars"] = js([dict(t=t, o=r.Open, h=r.High, l=r.Low, c=r.Close, s=r.score) for t, r in w.iterrows()])
    res = snap["res"]
    tr = res["trades"] if res is not None else pd.DataFrame()
    out["marks"] = js(tr[["entry_date", "entry_price", "exit_date", "exit_price", "side", "exit_reason"]]) if not tr.empty else []
    out["stop"], out["target"] = js(snap["stop"]), js(snap["target"])
    if snap.get("mode") == "live":
        out["signal"] = js({k: v for k, v in snap["info"].items() if k != "factors"})
        out["trade_log"] = js((sess.get("live") or {}).get("trades", [])[::-1][:50])
    return out


# ---------------------------------------------------------------- analytics and records
@app.get("/api/analytics", dependencies=[Depends(auth)])
def analytics(scope: str = "session"):
    sess, trd = trader()
    if scope == "session" and sess is not None and trd.snap is not None:
        trades = trd.snap["closed"]
        eq = trd.snap["equity"]
        equity = [] if eq is None else [[t, v] for t, v in eq.items()]
    else:
        scope, equity = "all", []
        trades = journal.read("trades", 10000)
        trades = trades[trades["status"] == "closed"] if not trades.empty else trades
    out = dict(scope=scope, equity=js(equity), stats=None, trades=[], by_reason=[], by_side=[], by_month=[])
    if trades is None or trades.empty:
        return out
    m, t = mcx_live.trade_stats(trades)
    t["month"] = t["exit_date"].dt.strftime("%Y-%m")

    def group(col):
        if col not in t:
            return []
        g = t.groupby(col)["net_pnl"].agg(trades="size", wins=lambda x: int((x > 0).sum()), net="sum", avg="mean").reset_index()
        return js(g.rename(columns={col: "key"}))

    keep = [c for c in ("entry_date", "exit_date", "side", "lots", "qty", "entry_price", "exit_price", "bars", "exit_reason",
                        "gross_pnl", "charges", "net_pnl", "r_multiple", "cumulative", "drawdown", "session") if c in t]
    out.update(stats=js(m), trades=js(t[keep].iloc[::-1]), by_reason=group("exit_reason"), by_side=group("side"),
               by_month=group("month"))
    return out


@app.get("/api/records/{kind}", dependencies=[Depends(auth)])
def records(kind: str, limit: int = 500, session_only: bool = False):
    if kind not in journal.KINDS:
        raise HTTPException(404, "Unknown record type")
    sess = mcx_live.get()
    df = journal.read(kind, min(max(limit, 1), 10000), sess["started"] if session_only and sess else None)
    return js(dict(rows=df, counts=cached("counts", 15, journal.counts), storage=store.store.name,
                   error=journal.STATE["error"]))


# ---------------------------------------------------------------- session control
def _named(name):
    try:
        d = store.load_settings() if name == "__startup__" else store.load_named(name)
    except FileNotFoundError:
        d = None
    if not d:
        raise HTTPException(404, "No such settings")
    return d


@app.get("/api/session/options", dependencies=[Depends(auth)])
def session_options():
    names = store.list_named()
    specs = cached("upx_underlyings", 300, upstox.underlyings)
    if isinstance(specs, dict) and specs.get("error"):
        specs = [dict(underlying=k, label=upstox.UNDERLYINGS[k], lot_units=v, qty_multiplier=v)
                 for k, v in mcx_live.LOT_UNITS.items()]
    underlyings = [dict(key=s["underlying"], **{k: v for k, v in s.items() if k != "underlying"}) for s in specs]
    return js(dict(settings=["__startup__"] + names, underlyings=underlyings,
                   presets=[k for k in COST_PRESETS if k.startswith("MCX")], default_preset="MCX gold, Upstox data (INR per 10 g)"))


@app.get("/api/settings/{name}", dependencies=[Depends(auth)])
def settings_view(name: str):
    d = _named(name)
    p = {**DEFAULT_PARAMS, **{k: v for k, v in (d.get("params") or {}).items() if k in DEFAULT_PARAMS}}
    fake = dict(params={**p, "lot_units": 1}, underlying="GOLDM", capital=float(d.get("capital") or 0), started="2026-01-01",
                strategy=name, costs={**COST_PRESETS["MCX gold, Upstox data (INR per 10 g)"], **(d.get("costs") or {})})
    fac, other, _ = mcx_live.settings_tables(fake)
    return js(dict(name=name, saved=d.get("saved"), factors=fac.rename(columns={"Used": "used"}), other=other,
                   summary=dict(entry=p["entry_threshold"], exit=p["exit_threshold"], stop=p["sl_atr_mult"], target=p["tp_rr"],
                                use_sl=p["use_sl"], use_tp=p["use_tp"], shorts=p["allow_short"], sizing=p["sizing_mode"],
                                alloc=p["alloc_pct"], risk=p["risk_pct"], lev=p["max_leverage"],
                                factors=[FACTORS[k]["label"] for k in FACTORS if p[f"inc_{k}"] and p[f"w_{k}"] > 0])))


@app.post("/api/session/preview", dependencies=[Depends(auth)])
def session_preview(body: dict = Body(...)):
    """Lots or capital at today's price, plus live Upstox specs, margin leverage, brokerage, and depth slippage."""
    d = _named(body.get("settings", "__startup__"))
    p = {**DEFAULT_PARAMS, **{k: v for k, v in (d.get("params") or {}).items() if k in DEFAULT_PARAMS}}
    und = body.get("underlying", "GOLDM")
    spec = upstox.contract_specs(und)
    lot = float(spec["qty_multiplier"])
    auto_upx = bool(body.get("auto_upstox", False))
    auto_lev = bool(body.get("auto_leverage", True))
    use_broker_cap = bool(body.get("use_broker_capital", False))
    try:
        q = upstox.live_price(upstox.PREFIX + und)
        contract = spec["trading_symbol"] or upstox.front(und)["trading_symbol"]
    except Exception as e:
        return {"error": f"No live MCX quote: {journal.mask(e)[:160]}"}
    out = dict(price=q["price"], bid=q.get("bid"), ask=q.get("ask"), contract=contract,
               lot_value=q["price"] * lot, spec=spec, auto_upstox=auto_upx)

    # 1. Fetch 1-lot Upstox margin so effective exchange leverage is known before capital-mode sizing
    mg1 = None
    try:
        mg1 = upstox.margin_details(und, 1, price=q["price"])
        out["effective_leverage"] = mg1.get("effective_leverage")
    except Exception as e:
        out["margin_error"] = journal.mask(e)[:160]

    # 2. Fetch available commodity funds when logged in (optional capital source)
    if upstox.configured():
        try:
            fnd = upstox.funds()
            out["funds"] = fnd.get("commodity")
        except Exception as e:
            out["funds_error"] = journal.mask(e)[:160]

    if auto_upx and auto_lev and mg1 and mg1.get("effective_leverage"):
        p["max_leverage"] = float(mg1["effective_leverage"])
    out["effective_max_leverage"] = float(p["max_leverage"])

    if body.get("mode") == "lots":
        lots = max(int(body.get("lots") or 1), 1)
        out["capital"], _ = mcx_live.capital_for_lots(p, und, lots, q["price"])
        out["lots"] = lots
    else:
        cap = float((out.get("funds") or {}).get("available_margin") or 0) if use_broker_cap else 0.0
        if cap <= 0:
            cap = float(body.get("capital") or 0)
        units = cap * p["alloc_pct"] / 100 / q["price"] if p["sizing_mode"] == "allocation" else \
            cap * p["risk_pct"] / 100 / mcx_live.capital_for_lots(p, und, 1, q["price"])[1]
        units = min(units, cap * p["max_leverage"] / q["price"])
        out["capital"], out["lots"] = cap, int(units // lot)

    n_lots = max(int(out["lots"]), 1)
    try:
        mg = mg1 if (mg1 and n_lots == 1) else upstox.margin_details(und, n_lots, price=q["price"])
        out["margin"] = mg["required_margin"]
        out["margin_details"] = mg
    except Exception as e:
        out["margin_error"] = journal.mask(e)[:160]

    try:
        out["brokerage"] = upstox.brokerage(und, n_lots, price=q["price"])
    except Exception as e:
        out["brokerage_error"] = journal.mask(e)[:160]

    try:
        out["slippage"] = upstox.live_slippage(und, n_lots)
    except Exception as e:
        out["slippage_error"] = journal.mask(e)[:160]
    return js(out)


@app.post("/api/session/start", dependencies=[Depends(auth), Depends(write_guard)])
def session_start(body: dict = Body(...)):
    if mcx_live.get() is not None:
        raise HTTPException(409, "A session is already running. Stop it first.")
    if _pw() and not hmac.compare_digest(str(body.get("password", "")).encode(), _pw().encode()):
        time.sleep(1)
        raise HTTPException(403, "Wrong password: it is needed to start a new session")
    if not (upstox.configured() or kotak.configured()):
        raise HTTPException(400, "Add the Upstox token first (Broker page).")
    name = body.get("settings", "__startup__")
    d = _named(name)
    und = body.get("underlying", "GOLDM")
    if und not in upstox.UNDERLYINGS and und not in mcx_live.LOT_UNITS:
        raise HTTPException(400, "Unknown contract")
    preset = body.get("preset") or "MCX gold, Upstox data (INR per 10 g)"
    costs = {**COST_PRESETS[preset]}
    pv = session_preview(dict(body, settings=name))
    if pv.get("error"):
        raise HTTPException(400, pv["error"])
    params = {**DEFAULT_PARAMS, **(d.get("params") or {})}
    auto_upx = bool(body.get("auto_upstox", False))
    if auto_upx:
        if body.get("auto_leverage", True) and pv.get("effective_max_leverage"):
            params["max_leverage"] = float(pv["effective_max_leverage"])
        if (pv.get("brokerage") or {}).get("costs"):
            costs = {**costs, **pv["brokerage"]["costs"]}
        if pv.get("slippage"):
            costs["spread"] = float(pv["slippage"].get("spread") or costs["spread"])
            costs["slippage_bps"] = float(pv["slippage"].get("slippage_bps") or 0.0)
            costs["auto_slippage"] = True
    fixed = int(body.get("lots") or 1) if body.get("mode") == "lots" else None
    label = "Startup settings" if name == "__startup__" else name
    kind = "daily" if body.get("signal") == "daily" else "live"
    rules = {k: max(int(body[k]), 1 if k == "max_entries_per_day" else 0) for k in
             ("confirm_seconds", "reentry_minutes", "max_entries_per_day") if body.get(k) not in (None, "")}
    meta = {k: pv[k] for k in ("spec", "margin_details", "brokerage", "slippage", "effective_max_leverage") if k in pv}
    mcx_live.start(params, und, costs, float(pv["capital"]), label, fixed_lots=fixed,
                   mode=kind, rules=rules, upstox_auto=auto_upx, upstox_meta=meta)
    trader()
    return {"ok": True}


@app.post("/api/position/close", dependencies=[Depends(auth), Depends(write_guard)])
def position_close():
    """Close the open paper position by hand, at the latest price."""
    sess, trd = trader()
    if sess is None:
        raise HTTPException(409, "No session is running.")
    if not trd._live:
        raise HTTPException(400, "Manual close works in live mode only.")
    cur = trd._live.sess  # the engine keeps the running session in memory; the stored copy can lag a few seconds
    if not (cur.get("live") or {}).get("position"):
        raise HTTPException(409, "There is no open position.")
    trd.close_now()
    for _ in range(40):  # the trader closes it on its next step (well under a second)
        time.sleep(0.25)
        if not (cur.get("live") or {}).get("position"):
            return {"ok": True}
    raise HTTPException(504, "The close request was sent but is not done yet. Check the Trades page.")


@app.post("/api/session/stop", dependencies=[Depends(auth), Depends(write_guard)])
def session_stop():
    mcx_live.stop()
    return {"ok": True}


# ---------------------------------------------------------------- settings editor and backtest (replaces the Streamlit sidebar)
MARKETS = {"MCX": "Gold MCX: INR per 10 g (rupee-converted XAUUSD incl. import duty, 2003 on)",
           "XAUUSD": "XAUUSD: gold in USD per oz (COMEX GC=F daily, 2000 on)"}
DIR_TEXT = {1: "+1  rising is bullish for gold", -1: "-1  rising is bearish for gold"}


def _full(d):
    """A saved settings document with every field present (defaults fill anything missing)."""
    d = d or {}
    p = {**DEFAULT_PARAMS, **{k: v for k, v in (d.get("params") or {}).items() if k in DEFAULT_PARAMS}}
    pre = d.get("cost_preset") if d.get("cost_preset") in COST_PRESETS else "MCX gold, Upstox data (INR per 10 g)"
    costs = {**COST_PRESETS[pre], **{k: v for k, v in (d.get("costs") or {}).items() if k in COST_FIELDS}}
    return dict(params=p, cost_preset=pre, costs=costs, capital=float(d.get("capital") or 1_000_000),
                rf_pct=float(d.get("rf_pct") if d.get("rf_pct") is not None else 4.0),
                bt_market=d.get("bt_market") if d.get("bt_market") in MARKETS else "MCX", saved=d.get("saved"))


def _clean_doc(body):
    p = body.get("params") or {}
    out = {}
    for k, spec in PARAMS.items():
        v = p.get(k, DEFAULT_PARAMS[k])
        try:
            v = bool(v) if spec["kind"] == "bool" else type(DEFAULT_PARAMS[k])(v)
        except (TypeError, ValueError):
            raise HTTPException(400, f"{spec['label']}: not a valid value")
        if spec["kind"] in ("int", "float") and spec["lo"] is not None and not (spec["lo"] <= v <= spec["hi"]):
            raise HTTPException(400, f"{spec['label']}: must be between {spec['lo']} and {spec['hi']}")
        if spec.get("choices") and v not in spec["choices"]:
            raise HTTPException(400, f"{spec['label']}: not one of the choices")
        out[k] = v
    costs = {k: float((body.get("costs") or {}).get(k, 0.0)) for k in COST_FIELDS}
    pre = body.get("cost_preset") if body.get("cost_preset") in COST_PRESETS else "MCX gold, Upstox data (INR per 10 g)"
    mk = body.get("bt_market") if body.get("bt_market") in MARKETS else "MCX"
    return dict(params=out, cost_preset=pre, costs=costs, capital=float(body.get("capital") or 1_000_000),
                rf_pct=float(body.get("rf_pct") or 0.0), bt_market=mk)


@app.get("/api/config", dependencies=[Depends(auth)])
def config_spec():
    groups = [dict(name=g, items=[dict(key=k, **{a: s[a] for a in ("label", "kind", "lo", "hi", "step", "choices", "help")},
                                        default=DEFAULT_PARAMS[k]) for k, s in PARAMS.items() if s["group"] == g]) for g in GROUP_ORDER]
    return js(dict(groups=groups, costs=[dict(key=k, label=v[0], lo=v[1], hi=v[2], step=v[3]) for k, v in COST_FIELDS.items()],
                   presets={k: v for k, v in COST_PRESETS.items()}, markets=MARKETS, dir_text=DIR_TEXT))


@app.get("/api/settings-doc/{name}", dependencies=[Depends(auth)])
def settings_doc(name: str):
    return js(_full(store.load_settings() if name == "__startup__" else _named(name)))


@app.put("/api/settings-doc/{name}", dependencies=[Depends(auth), Depends(write_guard)])
def settings_save(name: str, body: dict = Body(...)):
    doc = _clean_doc(body)
    if name == "__startup__":
        store.save_settings(doc)
        saved = name
    else:
        if not name.strip():
            raise HTTPException(400, "Give the settings a name")
        saved = store.save_named(name.strip(), doc)
    journal.activity("settings saved", name=saved)
    return {"ok": True, "name": saved}


@app.delete("/api/settings-doc/{name}", dependencies=[Depends(auth), Depends(write_guard)])
def settings_delete(name: str):
    if name == "__startup__":
        raise HTTPException(400, "The startup settings cannot be deleted")
    store.delete_named(name)
    journal.activity("settings deleted", name=name)
    return {"ok": True}


def _market(mk):
    g, raw, _ = mcx_live.macro()
    if mk == "MCX":
        from gold_bot import mcx
        return mcx.daily(g, raw["usdinr"])[["Open", "High", "Low", "Close", "Volume"]], raw
    return g, raw


@app.post("/api/backtest", dependencies=[Depends(auth)])
def backtest(body: dict = Body(...)):
    """The daily strategy on the chosen market with these settings (the same engine as the live trader)."""
    from gold_bot import engine
    doc = _clean_doc(body)
    gold, raw = _market(doc["bt_market"])
    start = body.get("start") or str(gold.index[0].date())
    end = body.get("end") or str(gold.index[-1].date())
    t0 = time.time()
    try:
        res = engine.run_backtest(gold, raw, {**doc["params"], "use_hmm_gate": False}, doc["costs"], doc["capital"], start, end,
                                  doc["rf_pct"] / 100)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cur = res["curves"]
    wk = cur.resample("W").last().dropna(how="all")
    dd = cur["Strategy (net of charges)"] / cur["Strategy (net of charges)"].cummax() - 1
    tr = res["trades"]
    yearly = cur["Strategy (net of charges)"].resample("YE").last()
    yr = (yearly / yearly.shift(1).fillna(doc["capital"]) - 1) * 100
    return js(dict(seconds=round(time.time() - t0, 1), first=gold.index[0], last=gold.index[-1], start=start, end=end,
                   metrics=res["metrics"].reset_index().rename(columns={"index": "metric"}),
                   extra=res["extra"], curve=[dict(t=t, net=r.iloc[0], gross=r.iloc[1], bh=r.iloc[2]) for t, r in wk.iterrows()],
                   drawdown=[dict(t=t, v=v * 100) for t, v in dd.resample("W").min().items()],
                   years=[dict(y=t.year, v=v) for t, v in yr.items()],
                   trades=tr.drop(columns=[c for c in ("regime", "hmm_state", "size_mult") if c in tr]).iloc[::-1]))


# ---------------------------------------------------------------- MCX technical 15m strategies (S2 / S5 / S6), backtest only
S15_DEFAULT = "MCX Technical 15m (S2+S5+S6)"


def _s15_doc(name=S15_DEFAULT):
    """A saved setting by name (database first, then the file shipped in data/saved_settings), with 15m defaults filled in."""
    from gold_bot import strategies15 as S
    try:
        d = store.load_named(name)
    except Exception:
        path = store.DATA / "saved_settings" / f"{name}.json"
        if not path.exists():
            raise HTTPException(404, f"No saved setting '{name}'")
        d = json.loads(path.read_text())
    p = d.get("params") or {}
    return dict(name=name, params={k: p.get(k, v) for k, v in S.DEFAULTS.items()}, saved=d.get("saved"))


@app.get("/api/s15/setting", dependencies=[Depends(auth)])
def s15_setting(name: str = S15_DEFAULT):
    from gold_bot import strategies15 as S
    names = [S15_DEFAULT] + [n for n in store.list_named() if n != S15_DEFAULT]
    return js(dict(**_s15_doc(name), names=names, strategies=S.STRATEGIES,
                   specs={k: dict(PARAMS[k], key=k) for k in S.DEFAULTS}))


@app.get("/api/s15/data", dependencies=[Depends(auth)])
def s15_data():
    """15m data status per instrument: range, bar count, roll points, longest gap inside a session."""
    from gold_bot import mcx_session, strategies15 as S
    out = {}
    for u in ("GOLDM", "GOLD"):
        try:
            b = S.load_mcx(u)
            day = mcx_session.session_day(b.index)
            gaps = pd.Series(b.index[1:] - b.index[:-1])[day[1:] == day[:-1]]
            out[u] = dict(first=b.index[0], last=b.index[-1], bars=len(b), sessions=int(day.nunique()),
                          rolls=S.roll_points(u), longest_gap_min=float(gaps.max().total_seconds() / 60) if len(gaps) else 0.0)
        except Exception as e:
            out[u] = dict(error=str(e)[:200])
    return js(out)


@app.post("/api/s15/backtest", dependencies=[Depends(auth)])
def s15_backtest(body: dict = Body(...)):
    """Backtest S2/S5/S6 on the continuous MCX series (session aligned, MCX charges). Paper research only."""
    from gold_bot import strategies15 as S
    p = {k: body.get("params", {}).get(k, v) for k, v in S.DEFAULTS.items()}
    inst = body.get("instrument") or p["instrument"]
    if inst not in ("GOLD", "GOLDM"):
        raise HTTPException(400, "Instrument must be GOLD or GOLDM")
    if not any(p[f"s15_use_{s.lower()}"] for s in S.STRATEGIES):
        raise HTTPException(400, "Tick at least one of S2 / S5 / S6")
    t0 = time.time()
    try:
        r = S.run(inst, body.get("start") or None, body.get("end") or None, p, lots=int(body.get("lots") or p["s15_lots"]),
                  cost_mult=float(body.get("cost_mult") or 1.0), capital=float(body.get("capital") or 300000))
    except Exception as e:
        raise HTTPException(400, str(e)[:300])
    tr, f = r["trades"], r["features"]
    # price chart: the 15m closes of the tested range (thinned to <= 4000 points) + every entry / exit
    lo = pd.Timestamp(body.get("start") or f.index[0]); hi = pd.Timestamp(body.get("end") or f.index[-1]) + pd.Timedelta(days=1)
    px = f.loc[(f.index >= lo) & (f.index < hi), ["Close", "vwap"]]
    step = max(len(px) // 4000, 1)
    eq = r["equity"]
    return js(dict(seconds=round(time.time() - t0, 1), instrument=inst, lots=r["lots"], units=r["units"], first=r["first"], last=r["last"],
                   stats=r["stats"], by_strategy=r["by_strategy"], by_side=r["by_side"], by_month=r["by_month"],
                   equity=[dict(t=t, v=v - eq.iloc[0]) for t, v in eq.items()] if len(eq) else [],
                   price=[dict(t=t, c=row.Close) for t, row in px.iloc[::step].iterrows()],
                   trades=tr.drop(columns=[c for c in ("units",) if c in tr]).iloc[::-1] if len(tr) else [],
                   costs=r["costs"], flow=r["flow"]))


# ---------------------------------------------------------------- macro and correlation view (information only)
# ---------------------------------------------------------------- 15m strategies: live PAPER trading (no broker orders)
@app.get("/api/s15/live", dependencies=[Depends(auth)])
def s15_live_view():
    from gold_bot import s15_live
    return js(s15_live.view())


@app.post("/api/s15/live/start", dependencies=[Depends(auth)])
def s15_live_start(body: dict = Body(...)):
    from gold_bot import s15_live
    name = body.get("setting") or S15_DEFAULT
    p = {**_s15_doc(name)["params"], **(body.get("params") or {})}
    inst = body.get("instrument") or p.get("instrument") or "GOLDM"
    if inst not in ("GOLD", "GOLDM"):
        raise HTTPException(400, "Instrument must be GOLD or GOLDM")
    try:
        s15_live.start(inst, int(body.get("lots") or p.get("s15_lots") or 1), p, name)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return js(s15_live.view())


@app.post("/api/s15/live/options", dependencies=[Depends(auth), Depends(write_guard)])
@app.post("/api/s15/live/orderflow", dependencies=[Depends(auth), Depends(write_guard)])
def s15_live_orderflow(body: dict = Body(...)):
    """Order-flow check and trend-filter parts of the running paper session."""
    from gold_bot import s15_live
    try:
        s15_live.set_options(body)
    except (RuntimeError, ValueError) as e:
        raise HTTPException(400, str(e))
    return js(s15_live.view())


@app.post("/api/s15/live/stop", dependencies=[Depends(auth)])
def s15_live_stop(body: dict = Body(default={})):
    from gold_bot import s15_live
    s15_live.stop(close_positions=body.get("close_positions", True))
    return js(s15_live.view())


@app.get("/api/macro", dependencies=[Depends(auth)])
def macro_view(settings: str = "__startup__", market: str = "MCX", basis: str = "change", horizon: int = 1,
               years: int = 5, window: int = 60, off: str = ""):
    if market not in MARKETS or basis not in ("change", "level") or horizon not in (1, 5, 21) or window not in (60, 120, 252):
        raise HTTPException(400, "Unknown option")
    if settings == "__running__":
        sess = mcx_live.get()
        if not sess:
            raise HTTPException(404, "No session is running")
        p = {**DEFAULT_PARAMS, **{k: v for k, v in sess["params"].items() if k in DEFAULT_PARAMS}}
    else:
        p = _full(store.load_settings() if settings == "__startup__" else _named(settings))["params"]

    unticked = sorted(k for k in off.split(",") if k in macro.PRESSURE)

    def build():
        gold, raw = _market(market)
        today = pd.Timestamp(datetime.now(timezone.utc).date())
        gold = gold[gold.index < today]  # finished days only
        _, _, info = mcx_live.macro()
        status = mcx_live._DATA.get("status", {})
        start = gold.index[0] if years <= 0 else max(gold.index[0], gold.index[-1] - pd.DateOffset(years=years))
        start, end = str(start.date()), str(gold.index[-1].date())
        factors, day, score = macro.factor_table(gold, raw, p)
        corr, rolling = macro.correlation(gold, raw, p, start, end, basis, horizon, window)
        extra, errors = macro.extra_series()
        return dict(start=start, end=end, day=day, score=score, updating=info["updating"], categories=CATEGORY_ORDER,
                    inputs=macro.inputs_table(raw, status), factors=factors, correlation=corr, rolling=rolling,
                    pressure=macro.pressure(gold, raw, p, extra, market, unticked), extra_errors=errors,
                    entry=p["entry_threshold"])

    key = "macro|" + "|".join(map(str, (market, basis, horizon, years, window, unticked, sorted(p.items()))))
    out = cached(key, 120, build)
    if "error" in out:
        _CACHE.pop(key, None)
        raise HTTPException(500, out["error"])
    return js(out)


@app.get("/api/macro/input", dependencies=[Depends(auth)])
def macro_input(key: str, market: str = "MCX", years: int = 5, flow_window: int = 20):
    gold, raw = _market(market if market in MARKETS else "MCX")
    if key not in raw and key != "gold":
        raise HTTPException(404, "That input is not loaded")
    start = gold.index[0] if years <= 0 else gold.index[-1] - pd.DateOffset(years=years)
    return js(macro.input_history(gold, raw, {"flow_window": max(2, min(flow_window, 250))}, key, str(start.date())))


# ---------------------------------------------------------------- tick data recorder (for later backtests)
@app.get("/api/ticks", dependencies=[Depends(auth)])
def tick_status():
    return js(dict(recorder.status(), days=cached("tickdays", 20, recorder.days), used_mb=cached("tickmb", 20, recorder.database_mb),
                   storage=store.store.name, contracts=list(mcx_live.LOT_UNITS)))


@app.post("/api/ticks/start", dependencies=[Depends(auth), Depends(write_guard)])
def tick_start(body: dict = Body(...)):
    names = [u for u in body.get("underlyings") or [] if u in mcx_live.LOT_UNITS]
    if not names:
        raise HTTPException(400, "Pick at least one contract")
    if not upstox.configured():
        raise HTTPException(400, "Add the Upstox token first (Broker page).")
    limit = min(max(float(body.get("limit_mb") or 300), 10), 100000)
    if recorder.database_mb() >= limit:
        raise HTTPException(400, f"The database already uses more than {limit:.0f} MB: raise the limit or free some space")
    recorder.start(names, limit)
    _CACHE.pop("tickmb", None)
    return {"ok": True}


@app.post("/api/ticks/stop", dependencies=[Depends(auth), Depends(write_guard)])
def tick_stop():
    recorder.stop()
    _CACHE.pop("tickdays", None)
    return {"ok": True}


@app.get("/api/ticks/download", dependencies=[Depends(auth)])
def tick_download(day: str, contract: str):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or not re.fullmatch(r"[A-Z0-9 ]{3,40}", contract):
        raise HTTPException(400, "Bad day or contract")
    return StreamingResponse(recorder.csv_lines(day, contract), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{recorder.csv_name(day, contract)}"'})


@app.get("/api/ticks/download_all", dependencies=[Depends(auth)])
def tick_download_all():
    return StreamingResponse(recorder.zip_all(), media_type="application/zip",
                             headers={"Content-Disposition": 'attachment; filename="ticks_all.zip"'})


@app.post("/api/ticks/delete", dependencies=[Depends(auth), Depends(write_guard)])
def tick_delete(body: dict = Body(...)):
    day, contract = str(body.get("day") or ""), str(body.get("contract") or "")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or not re.fullmatch(r"[A-Z0-9 ]{3,40}", contract):
        raise HTTPException(400, "Bad day or contract")
    try:
        rows = recorder.delete(day, contract)
    except ValueError as e:
        raise HTTPException(400, str(e))
    for k in [k for k in list(_CACHE) if k in ("tickdays", "tickmb") or k.startswith("depthday|")]:
        _CACHE.pop(k, None)
    if not rows:
        raise HTTPException(404, "Nothing is stored for that day")
    return {"ok": True, "rows": rows}


# ---------------------------------------------------------------- market depth and order flow (read-only research)
_DEPTH_LOCK = threading.Lock()  # one day at a time: the server has little memory


def _depth_window(w):
    if w not in depth.WINDOWS:
        raise HTTPException(400, "Window must be 10, 60 or 300 seconds")
    return w


@app.get("/api/depth/live", dependencies=[Depends(auth)])
def depth_live(window: int = 60, underlying: str = "GOLDM"):
    w = _depth_window(window)
    if underlying not in mcx_live.LOT_UNITS:
        raise HTTPException(400, "Unknown contract")
    out = cached(f"depth|{underlying}|{w}", 2, lambda: depth.live(underlying, w))
    return js(dict(out, recording=cached("depthrec", 10, recorder.config)))


@app.get("/api/depth/day", dependencies=[Depends(auth)])
def depth_day(day: str, contract: str, window: int = 60):
    w = _depth_window(window)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or not re.fullmatch(r"[A-Z0-9 ]{3,40}", contract):
        raise HTTPException(400, "Bad day or contract")
    with _DEPTH_LOCK:
        for k in [k for k in _CACHE if k.startswith("depthday|") and k != f"depthday|{day}|{contract}|{w}"]:
            _CACHE.pop(k, None)  # keep one day in memory
        out = cached(f"depthday|{day}|{contract}|{w}", 120, lambda: depth.day(recorder.pieces(day, contract), w))
    if "error" in out:
        raise HTTPException(500, out["error"])
    return js(out)


@app.get("/api/depth/research", dependencies=[Depends(auth)])
def depth_research():
    f = store.DATA / "research" / "market_depth" / "summary.json"
    return js(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})


# ---------------------------------------------------------------- broker (Upstox token)
@app.get("/api/broker", dependencies=[Depends(auth)])
def broker():
    red = os.environ.get("UPSTOX_REDIRECT_URI", "")
    return js(dict(configured=upstox.configured(), token=token_state(), login_url=upstox.login_url(), redirect=red,
                   keys=dict(api_key=bool(os.environ.get("UPSTOX_API_KEY")), api_secret=bool(os.environ.get("UPSTOX_API_SECRET")))))


@app.post("/api/broker/token", dependencies=[Depends(auth), Depends(write_guard)])
def broker_token(body: dict = Body(...)):
    """Accepts an access / Analytics token, a login code, or the whole redirect address that holds ?code=."""
    v = str(body.get("value", "")).strip()
    if "code=" in v:
        v = v.split("code=", 1)[1].split("&")[0]
    if v.count(".") == 2 and len(v) > 100:
        upstox.save_token(v)
    elif 3 < len(v) < 40:
        try:
            upstox.exchange_code(v)
        except Exception as e:
            raise HTTPException(400, f"Upstox did not accept the login code: {journal.mask(e)[:200]}. A code works once, for a few minutes.")
    else:
        raise HTTPException(400, "That is not an Upstox token (a long text with two dots) or a login code.")
    _CACHE.pop("token", None)
    return js(dict(ok=True, token=token_state()))


def _safe_upx(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs), None
    except Exception as e:
        return None, journal.mask(e)[:220]


@app.get("/api/broker/funds", dependencies=[Depends(auth)])
def broker_funds():
    if not upstox.configured():
        raise HTTPException(400, "Add the Upstox token first.")
    data, err = _safe_upx(upstox.funds)
    return js(dict(funds=data, error=err))


@app.get("/api/broker/orders", dependencies=[Depends(auth)])
def broker_orders():
    if not upstox.configured():
        raise HTTPException(400, "Add the Upstox token first.")
    orders, o_err = _safe_upx(upstox.orders)
    trades, t_err = _safe_upx(upstox.trades)
    return js(dict(orders=orders or [], trades=trades or [], errors={k: v for k, v in (("orders", o_err), ("trades", t_err)) if v}))


@app.get("/api/broker/positions", dependencies=[Depends(auth)])
def broker_positions():
    if not upstox.configured():
        raise HTTPException(400, "Add the Upstox token first.")
    pos, err = _safe_upx(upstox.positions)
    return js(dict(positions=pos or [], error=err))


@app.get("/api/broker/summary", dependencies=[Depends(auth)])
def broker_summary(refresh_specs: bool = False):
    """Read-only Upstox snapshot: MCX contract specs, funds/margin, orders, executed trades, and open positions."""
    specs, sp_err = _safe_upx(upstox.underlyings, refresh=refresh_specs)
    out = dict(configured=upstox.configured(), token=token_state(), specs=specs or [], errors={})
    if sp_err:
        out["errors"]["specs"] = sp_err
    if not upstox.configured():
        return js(out)
    fnd, f_err = _safe_upx(upstox.funds)
    ord_, o_err = _safe_upx(upstox.orders)
    trd, t_err = _safe_upx(upstox.trades)
    pos, p_err = _safe_upx(upstox.positions)
    out.update(funds=fnd, orders=ord_ or [], trades=trd or [], positions=pos or [])
    for k, v in (("funds", f_err), ("orders", o_err), ("trades", t_err), ("positions", p_err)):
        if v:
            out["errors"][k] = v
    # Enrich MCX specs with 1-lot live margin & leverage when token is active
    enriched = []
    for sp in (specs or []):
        item = dict(sp)
        mg, m_err = _safe_upx(upstox.margin_details, sp["underlying"], 1)
        if mg:
            item.update(required_margin=mg["required_margin"], span_margin=mg["span_margin"],
                        exposure_margin=mg["exposure_margin"], notional=mg["notional"],
                        effective_leverage=mg["effective_leverage"])
        elif m_err:
            item["margin_error"] = m_err
        enriched.append(item)
    out["specs"] = enriched
    return js(out)


@app.get("/api/broker/quote-details", dependencies=[Depends(auth)])
def broker_quote_details(underlying: str = "GOLDM", lots: int = 1):
    """Live Upstox contract specs, 5-level depth slippage, margin & leverage, and brokerage charges for `lots`."""
    if not upstox.configured():
        raise HTTPException(400, "Add the Upstox token first.")
    spec = upstox.contract_specs(underlying)
    q, q_err = _safe_upx(upstox.live_price, upstox.PREFIX + spec["underlying"])
    px = q["price"] if q else None
    mg, m_err = _safe_upx(upstox.margin_details, spec["underlying"], lots, "BUY", px)
    brk, b_err = _safe_upx(upstox.brokerage, spec["underlying"], lots, px) if px else (None, q_err)
    slip, s_err = _safe_upx(upstox.live_slippage, spec["underlying"], lots)
    return js(dict(spec=spec, quote=q, margin=mg, brokerage=brk, slippage=slip,
                   errors={k: v for k, v in (("quote", q_err), ("margin", m_err), ("brokerage", b_err), ("slippage", s_err)) if v}))


# ---------------------------------------------------------------- AI trader supervisor (advice only)
@app.get("/api/ai", dependencies=[Depends(auth)])
def ai_view(limit: int = 30):
    from gold_bot import ai_watch as aw
    return js(dict(status=aw.status(), reports=aw.read("ai_reports", 10), observations=aw.read("ai_observations", limit),
                   reviews=aw.read("ai_trade_reviews", limit), proposals=aw.read("ai_proposals", 20),
                   experiments=aw.read("ai_experiments", 200)))


@app.post("/api/ai/run", dependencies=[Depends(auth), Depends(write_guard)])
def ai_run(body: dict = Body(...)):
    from gold_bot import ai_watch as aw
    return {"message": aw.run_now(body.get("what", "live"))}


@app.post("/api/ai/proposal/{pid}", dependencies=[Depends(auth), Depends(write_guard)])
def ai_proposal(pid: str, body: dict = Body(...)):
    from gold_bot import ai_watch as aw
    if body.get("action") == "accept":
        try:
            name = aw.accept(pid)
        except KeyError:
            raise HTTPException(404, "No such proposal")
        journal.activity("ai proposal accepted", proposal=pid, saved_as=name)
        return {"saved_as": name}
    aw.reject(pid)
    return {"ok": True}


# ---------------------------------------------------------------- startup: resume a running session
@app.on_event("startup")
def resume():
    try:
        from gold_bot import ai_watch
        ai_watch.ensure()
    except Exception as e:
        journal.activity("ai watcher failed to start", "error", error=journal.mask(e)[:300])
    try:
        from gold_bot import s15_live
        if s15_live.ensure():
            journal.activity("15m paper session resumed")
    except Exception as e:
        journal.activity("15m paper session failed to resume", "error", error=journal.mask(e)[:300])
    try:
        recorder.ensure()
    except Exception as e:
        journal.activity("tick recorder failed to start", "error", error=journal.mask(e)[:300])
    try:
        if mcx_live.get() is not None:
            trader()
            journal.activity("api started, session resumed")
        else:
            journal.activity("api started")
    except Exception as e:
        journal.activity("resume failed", "error", error=journal.mask(e)[:300])


# ---------------------------------------------------------------- the built frontend (same address as the API)
DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")
if os.path.isdir(os.path.join(DIST, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(DIST, "assets")), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    if path.startswith("api/"):
        raise HTTPException(404, "Not found")
    f = os.path.join(DIST, path)
    if path and os.path.isfile(f) and os.path.realpath(f).startswith(os.path.realpath(DIST)):
        return FileResponse(f)
    index = os.path.join(DIST, "index.html")
    if not os.path.isfile(index):
        return Response("Frontend not built: cd frontend && npm install && npm run build", media_type="text/plain")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})

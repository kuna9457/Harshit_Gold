"""MCX gold from Upstox: 15m history (stitched across futures contracts), live quotes, and the OAuth login helper.

Keys live in the .env file in the project folder (see .env.example), or in the host's environment variables:
  UPSTOX_ACCESS_TOKEN   the token used for every data call. Easiest: the Analytics Token (read-only, valid 1 year),
                        from Upstox Developer Apps > Analytics > Generate. A normal daily token also works.
  UPSTOX_API_KEY, UPSTOX_API_SECRET, UPSTOX_REDIRECT_URI
                        only needed to make a daily token through the login flow (the Login button in the app).
Live prices come from Upstox's Market Data Feed V3 websocket (pushed, not polled).
Read-only: nothing here places orders.

Limits that matter (Upstox, Nov 2026):
- Expired MCX contracts are NOT available from Upstox; only contracts trading today. So the history is as long as the
  oldest live contract has existed (about a year for GOLD). Each contract downloaded is kept in data/upstox/, so the
  history grows as you keep using the app: contracts that expire later stay in the cache.
- 15m candles: from Jan 2022 at most, one month per request.
Prices are MCX quotes: rupees per 10 grams. Times are converted from IST to UTC like every other source in the app.
"""
import gzip
import io
import json
import os
import threading
import time
import uuid
from collections import deque
from urllib.parse import quote, urlencode

import pandas as pd
import requests
import websocket

from .data import ROOT

PREFIX = "UPX:"
API = "https://api.upstox.com"
INSTRUMENTS_URL = "https://assets.upstox.com/market-quote/instruments/exchange/MCX.json.gz"
STORE = ROOT / "data" / "upstox"
CONTRACTS = STORE / "contracts"
CONTRACTS.mkdir(parents=True, exist_ok=True)
ENV_FILE = ROOT / ".env"
UNDERLYINGS = {  # MCX gold contracts; all quoted in Rs per 10 g except Guinea (8 g) and Petal (1 g)
    "GOLD": "Gold, 1 kg (monthly every 2 months)",
    "GOLDM": "Gold Mini, 100 g (monthly)",
    "GOLDTEN": "Gold Ten, 10 g",
    "GOLDGUINEA": "Gold Guinea, 8 g (quote per 8 g)",
    "GOLDPETAL": "Gold Petal, 1 g (quote per 1 g)",
}
FALLBACK_LOT_UNITS = {"GOLD": 100, "GOLDM": 10, "GOLDTEN": 1, "GOLDGUINEA": 1, "GOLDPETAL": 1}
ROLL_DAYS = 10  # switch to the next contract this many days before expiry (before the tender / delivery period)
IST = pd.Timedelta(hours=5, minutes=30)


# ---------------------------------------------------------------- settings from .env
def load_env(override=False):
    """Reads KEY=VALUE lines from .env into the environment (existing variables win unless override)."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if v and (override or not os.environ.get(k)):
            os.environ[k] = v


load_env()


on_event = None  # journal.py sets this: on_event(event, level, **info) records feed and login activity


def _event(event, level="info", **info):
    try:
        if on_event is not None:
            on_event(event, level, **info)
    except Exception:
        pass


def token():
    return os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()


def configured():
    return bool(token())


def is_upstox(symbol):
    return str(symbol).startswith(PREFIX)


def name_of(symbol):
    return symbol[len(PREFIX):] if is_upstox(symbol) else symbol


def save_token(tok):
    """Writes the token into .env (keeps the other lines) and uses it straight away."""
    lines = ENV_FILE.read_text(encoding="utf-8").splitlines() if ENV_FILE.exists() else []
    lines = [l for l in lines if not l.strip().startswith("UPSTOX_ACCESS_TOKEN=")] + [f"UPSTOX_ACCESS_TOKEN={tok}"]
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ["UPSTOX_ACCESS_TOKEN"] = tok
    _event("new Upstox token saved")


# ---------------------------------------------------------------- login flow (daily token), optional
def login_url():
    key, redirect = os.environ.get("UPSTOX_API_KEY", ""), os.environ.get("UPSTOX_REDIRECT_URI", "")
    if not key or not redirect:
        return None
    return f"{API}/v2/login/authorization/dialog?" + urlencode(dict(response_type="code", client_id=key, redirect_uri=redirect))


def exchange_code(code):
    """The ?code=... from the redirect after login -> access token (valid until about 3:30 am the next day)."""
    r = requests.post(f"{API}/v2/login/authorization/token", timeout=30,
                      headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
                      data=dict(code=code.strip(), client_id=os.environ.get("UPSTOX_API_KEY", ""),
                                client_secret=os.environ.get("UPSTOX_API_SECRET", ""),
                                redirect_uri=os.environ.get("UPSTOX_REDIRECT_URI", ""), grant_type="authorization_code"))
    d = r.json()
    if r.status_code != 200 or "access_token" not in d:
        raise RuntimeError(f"Upstox login failed ({r.status_code}): {_err(d)}")
    save_token(d["access_token"])
    return d


# ---------------------------------------------------------------- HTTP
def _err(d):
    try:
        e = d.get("errors") or []
        return "; ".join(f"{x.get('errorCode')}: {x.get('message')}" for x in e) or str(d)[:200]
    except Exception:
        return str(d)[:200]


def _request(method, path, params=None, json_body=None, tries=3):
    if not token():
        raise RuntimeError("No Upstox token. Put UPSTOX_ACCESS_TOKEN in the .env file (see .env.example).")
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token()}"}
    if json_body is not None:
        headers["Content-Type"] = "application/json"
    for k in range(tries):
        r = requests.request(method, API + path, params=params, json=json_body, timeout=30, headers=headers)
        if r.status_code == 429:
            time.sleep(1 + k)
            continue
        if r.status_code == 401:
            raise RuntimeError("Upstox says the token is invalid or expired (401). Make a new one and put it in .env.")
        try:
            d = r.json()
        except Exception:
            d = {"message": r.text[:200]}
        if r.status_code != 200:
            raise RuntimeError(f"Upstox error {r.status_code}: {_err(d)}")
        return d
    raise RuntimeError("Upstox rate limit; try again in a minute.")


def _get(path, params=None, tries=3):
    return _request("GET", path, params=params, tries=tries)


def _post(path, json_body=None, tries=3):
    return _request("POST", path, json_body=json_body, tries=tries)


def check():
    """Quick test of the token: returns the user profile name, or raises."""
    d = _get("/v2/user/profile")["data"]
    return d.get("user_name") or d.get("email") or "ok"


# ---------------------------------------------------------------- instruments
def contracts(underlying="GOLD", refresh=False):
    """Live MCX futures for one gold product, nearest expiry first (from Upstox's daily instrument file, no login needed)."""
    path = STORE / "MCX_instruments.json"
    stale = not path.exists() or time.time() - path.stat().st_mtime > 12 * 3600
    tried_recently = time.time() - _MEM.get("inst_try", 0) < 300
    if refresh or (stale and not tried_recently):
        _MEM["inst_try"] = time.time()
        try:
            r = requests.get(INSTRUMENTS_URL, timeout=15)
            r.raise_for_status()
            rows = json.load(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(r.content)), encoding="utf-8"))
            keep = [x for x in rows if x.get("instrument_type") == "FUT" and x.get("segment") == "MCX_FO"
                    and str(x.get("underlying_symbol", "")).upper() in UNDERLYINGS]
            path.write_text(json.dumps(keep))
        except Exception:
            if not path.exists():
                raise
    rows = [x for x in json.loads(path.read_text()) if str(x.get("underlying_symbol", "")).upper() == underlying]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["expiry"] = pd.to_datetime(df["expiry"], unit="ms")
    return df.sort_values("expiry").reset_index(drop=True)


# ---------------------------------------------------------------- candles
def _parse(candles):
    if not candles:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "OI"])
    df = pd.DataFrame(candles, columns=["time", "Open", "High", "Low", "Close", "Volume", "OI"])
    t = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)  # +05:30 stamps -> UTC
    df = df.drop(columns="time").astype(float)
    df.index = pd.DatetimeIndex(t)
    return df.sort_index()


def candles(key, start, end):
    """15m candles for one instrument between two dates (inclusive), in one-month requests."""
    out, cur = [], pd.Timestamp(end).normalize()
    start = pd.Timestamp(start).normalize()
    empty_run = 0
    while cur >= start:
        # Upstox allows at most one calendar month per request (30 days across February is rejected)
        frm = max(start, cur - pd.DateOffset(months=1) + pd.Timedelta(days=1))
        d = _get(f"/v3/historical-candle/{quote(key, safe='')}/minutes/15/{cur:%Y-%m-%d}/{frm:%Y-%m-%d}")
        part = _parse(d.get("data", {}).get("candles"))
        if part.empty:
            empty_run += 1
            if empty_run >= 2:  # two empty months in a row: the contract had not started trading yet
                break
        else:
            empty_run = 0
            out.append(part)
        cur = frm - pd.Timedelta(days=1)
    return pd.concat(out).sort_index() if out else _parse([])


def intraday(key):
    """Today's 15m candles (the historical endpoint stops at yesterday)."""
    d = _get(f"/v3/historical-candle/intraday/{quote(key, safe='')}/minutes/15")
    return _parse(d.get("data", {}).get("candles"))


def _closed(df):
    return df[df.index + pd.Timedelta(minutes=15) <= pd.Timestamp.now(tz="UTC").tz_localize(None)]


def _contract_file(row):
    return CONTRACTS / f"{row['trading_symbol'].replace(' ', '_')}.csv"


def update_contracts(underlying="GOLD", how_many=3, progress=None):
    """Downloads / tops up the nearest `how_many` live contracts into data/upstox/contracts/."""
    cs = contracts(underlying)
    if cs.empty:
        raise RuntimeError(f"No live MCX futures found for {underlying}.")
    cs = cs.head(how_many)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None) + IST
    for i, row in cs.iterrows():
        path = _contract_file(row)
        old = pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else None
        start = pd.Timestamp("2022-01-01") if old is None or old.empty else old.index[-1].normalize() - pd.Timedelta(days=1)
        new = candles(row["instrument_key"], start, today)
        try:
            new = pd.concat([new, intraday(row["instrument_key"])])
        except Exception:
            pass
        df = new if old is None else pd.concat([old, new])
        df = _closed(df[~df.index.duplicated(keep="last")].sort_index())
        meta = dict(instrument_key=row["instrument_key"], expiry=str(row["expiry"]), lot_size=row.get("lot_size"),
                    underlying=underlying)
        df.to_csv(path)
        (path.with_suffix(".json")).write_text(json.dumps(meta))
        if progress:
            progress((i + 1) / len(cs))
    return cs


def _cached(underlying):
    out = []
    for f in CONTRACTS.glob("*.json"):
        m = json.loads(f.read_text())
        if m.get("underlying") == underlying and f.with_suffix(".csv").exists():
            out.append((pd.Timestamp(m["expiry"]), f.with_suffix(".csv"), m))
    return sorted(out, key=lambda x: x[0])


def stitch(underlying="GOLD", roll_days=ROLL_DAYS, adjust=True):
    """One continuous 15m series from the cached contracts.

    At each moment the nearest contract that is still more than `roll_days` from expiry is used. At a roll the older
    prices are multiplied by (new contract close / old contract close) at the switch, so returns stay true and there is
    no fake jump (back-adjustment). The most recent contract is never adjusted, so recent prices are the real quotes."""
    cached = _cached(underlying)
    if not cached:
        raise RuntimeError("No MCX history yet. Press 'Download / update' in the MCX (Upstox) tab.")
    frames = [(exp, pd.read_csv(p, index_col=0, parse_dates=True)) for exp, p, _ in cached]
    frames = [(e, f) for e, f in frames if not f.empty]
    pieces, fulls, prev_cut = [], [], None
    for j, (exp, df) in enumerate(frames):
        last = j == len(frames) - 1
        seg = df if last else df[df.index < exp - pd.Timedelta(days=roll_days)]
        if prev_cut is not None:
            seg = seg[seg.index >= prev_cut]
        if len(seg):
            pieces.append(seg)
            fulls.append(df)
            prev_cut = seg.index[-1] + pd.Timedelta(minutes=15)
    if not pieces:
        raise RuntimeError("Cached MCX contracts have no usable data.")
    if adjust:
        for k in range(len(pieces) - 1, 0, -1):  # newest roll first, so older pieces collect every ratio
            old, new_full = pieces[k - 1], fulls[k]
            t = old.index[-1]
            # both contracts' closes at the same moment; fall back to the new contract's first bar
            new_px = new_full["Close"].loc[t] if t in new_full.index else pieces[k]["Open"].iloc[0]
            ratio = new_px / old["Close"].iloc[-1] if old["Close"].iloc[-1] else 1.0
            for kk in range(k):
                pieces[kk] = pieces[kk].assign(**{c: pieces[kk][c] * ratio for c in ("Open", "High", "Low", "Close")})
    out = pd.concat(pieces)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[["Open", "High", "Low", "Close", "Volume"]]


def contract_table(underlying="GOLD"):
    rows = []
    for exp, p, m in _cached(underlying):
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        rows.append({"Contract": p.stem.replace("_", " "), "Expiry": exp.date(), "Bars": len(df),
                     "From (UTC)": df.index[0] if len(df) else None, "To (UTC)": df.index[-1] if len(df) else None})
    return pd.DataFrame(rows)


_MEM = {}


def klines(symbol, update=True):
    """Closed 15m bars for 'UPX:<GOLD|GOLDM|...>', back-adjusted continuous series. Same shape as binance.klines."""
    u = name_of(symbol)
    if update and configured():
        last = _MEM.get(("upd", u), 0)
        if time.time() - last > 60:  # top up the two nearest contracts at most once a minute
            try:
                update_contracts(u, how_many=2)
            except Exception:
                if not _cached(u):
                    raise
            _MEM[("upd", u)] = time.time()
    return stitch(u)


def front(underlying="GOLD", roll_days=ROLL_DAYS):
    """The contract the live bot follows right now (same roll rule as the history)."""
    cs = contracts(underlying)
    if cs.empty:
        raise RuntimeError(f"No live MCX futures found for {underlying}.")
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    live = cs[cs["expiry"] - pd.Timedelta(days=roll_days) > now]
    return (live if len(live) else cs).iloc[0]


def contract_specs(underlying="GOLD", refresh=False):
    """Live contract specifications directly from Upstox's MCX instrument master (no login required)."""
    u = name_of(str(underlying)).upper()
    if refresh:
        contracts(u, refresh=True)
    try:
        fr = front(u)
        lot_size = int(float(fr.get("lot_size") or 1) or 1)
        qty_mult = float(fr.get("qty_multiplier") or FALLBACK_LOT_UNITS.get(u, 1) or 1.0)
        tick_raw = float(fr.get("tick_size") or 100.0)
        tick_size = tick_raw / 100.0 if tick_raw >= 100 else tick_raw
        freeze_qty = float(fr.get("freeze_quantity") or 0.0)
        freeze_lots = int(freeze_qty // lot_size) if lot_size and freeze_qty else 0
        grams = int(round(qty_mult * 10)) if lot_size == 1 and qty_mult > 1 else lot_size
        return {
            "underlying": u,
            "label": UNDERLYINGS.get(u, u),
            "instrument_key": str(fr["instrument_key"]),
            "trading_symbol": str(fr["trading_symbol"]),
            "expiry": pd.Timestamp(fr["expiry"]).date().isoformat(),
            "lot_size": lot_size,
            "qty_multiplier": qty_mult,
            "lot_units": qty_mult,
            "grams_per_lot": grams,
            "tick_size": tick_size,
            "tick_size_raw": tick_raw,
            "freeze_quantity": freeze_qty,
            "freeze_lots": freeze_lots,
            "price_quote_unit": str(fr.get("price_quote_unit") or "GRMS"),
            "source": "upstox",
        }
    except Exception:
        qty_mult = float(FALLBACK_LOT_UNITS.get(u, 1))
        return {
            "underlying": u,
            "label": UNDERLYINGS.get(u, u),
            "instrument_key": "",
            "trading_symbol": u,
            "expiry": "",
            "lot_size": {"GOLD": 1, "GOLDM": 100, "GOLDTEN": 10, "GOLDGUINEA": 8, "GOLDPETAL": 1}.get(u, 1),
            "qty_multiplier": qty_mult,
            "lot_units": qty_mult,
            "grams_per_lot": int(qty_mult * 10) if u in ("GOLD", "GOLDM", "GOLDTEN") else (8 if u == "GOLDGUINEA" else 1),
            "tick_size": 1.0,
            "tick_size_raw": 100.0,
            "freeze_quantity": 0.0,
            "freeze_lots": 0,
            "price_quote_unit": "GRMS",
            "source": "fallback",
        }


def lot_units(underlying="GOLD"):
    """Price multiplier per 1 lot directly from Upstox (qty_multiplier), with offline fallback."""
    return float(contract_specs(underlying)["qty_multiplier"])


def underlyings(refresh=False):
    """All MCX gold products with live specs from Upstox."""
    if refresh:
        contracts("GOLD", refresh=True)
    return [contract_specs(k) for k in UNDERLYINGS]


def _norm_depth_levels(rows, lot_size=1.0):
    out = []
    for x in rows or []:
        p = float(x.get("price") or 0)
        q = float(x.get("quantity") or 0)
        if p > 0 and q > 0:
            lots = q / lot_size if (lot_size > 1 and q >= lot_size) else q
            out.append((p, float(lots)))
    return out


def estimate_depth_fill(buy_levels, sell_levels, side, lots=1.0, fallback_price=None):
    """Walks Upstox order-book depth for `lots` lots. Returns VWAP fill, L1 spread, and impact slippage (bps)."""
    lots = max(float(lots or 1.0), 1e-6)
    best_bid = float(buy_levels[0][0]) if buy_levels else float("nan")
    best_ask = float(sell_levels[0][0]) if sell_levels else float("nan")
    has_l1 = best_bid == best_bid and best_ask == best_ask and best_bid > 0 and best_ask > 0
    mid = (best_bid + best_ask) / 2.0 if has_l1 else (float(fallback_price) if fallback_price else float("nan"))
    spread = (best_ask - best_bid) if has_l1 else 0.0
    book = sell_levels if side > 0 else buy_levels
    if not book:
        px = best_ask if (side > 0 and best_ask == best_ask) else best_bid if (side < 0 and best_bid == best_bid) else mid
        return dict(vwap=px, best=px, mid=mid, spread=spread, slippage_pts=0.0, slippage_bps=0.0,
                    half_spread_bps=(spread / 2 / mid * 1e4) if (mid and mid == mid) else 0.0,
                    levels_used=0, depth_covered=False)
    rem, cost, filled, levels = lots, 0.0, 0.0, 0
    for px, q in book:
        if px <= 0 or q <= 0:
            continue
        take = min(rem, q)
        cost += take * px
        filled += take
        rem -= take
        levels += 1
        if rem <= 1e-9:
            break
    if rem > 1e-9 and book:
        cost += rem * book[-1][0]
        filled += rem
    vwap = cost / filled if filled > 0 else float(book[0][0])
    best = float(book[0][0])
    slip_pts = abs(vwap - best)
    slip_bps = (slip_pts / mid * 1e4) if (mid and mid == mid and mid > 0) else 0.0
    half_bps = (spread / 2 / mid * 1e4) if (mid and mid == mid and mid > 0) else 0.0
    return dict(vwap=float(vwap), best=best, mid=float(mid) if mid == mid else best, spread=float(spread),
                slippage_pts=float(slip_pts), slippage_bps=float(slip_bps), half_spread_bps=float(half_bps),
                levels_used=levels, depth_covered=(rem <= 1e-9))


def quote_now(key, lot_size=1.0):
    d = _get("/v2/market-quote/quotes", dict(instrument_key=key)).get("data") or {}
    q = next(iter(d.values()), None)
    if not q:
        raise RuntimeError("Upstox returned no quote.")
    ltp = float(q.get("last_price") or 0)
    depth = q.get("depth") or {}
    buy_levels = _norm_depth_levels(depth.get("buy"), lot_size)
    sell_levels = _norm_depth_levels(depth.get("sell"), lot_size)
    bid = buy_levels[0][0] if buy_levels else float((depth.get("buy") or [{}])[0].get("price") or 0) or ltp
    ask = sell_levels[0][0] if sell_levels else float((depth.get("sell") or [{}])[0].get("price") or 0) or ltp
    return dict(price=ltp, bid=bid, ask=ask, volume=float(q.get("volume") or 0),
                depth_buy=buy_levels, depth_sell=sell_levels,
                time=pd.Timestamp.now(tz="UTC").tz_localize(None))


def _api_quantity(spec, lots):
    """Upstox charges/order APIs expect quantity as lots * lot_size (e.g. 100 for 1 lot of GOLDM, 1 for GOLD)."""
    return max(int(lots), 1) * max(int(spec["lot_size"]), 1)


def margin_details(underlying, lots=1, side="BUY", price=None, product="D"):
    """Upstox margin breakdown (SPAN, exposure, required/final) + computed effective leverage for `lots` lots."""
    spec = contract_specs(underlying)
    n_lots = max(int(lots), 1)
    d = _post("/v2/charges/margin", {
        "instruments": [{
            "instrument_key": spec["instrument_key"],
            "quantity": _api_quantity(spec, n_lots),
            "transaction_type": side,
            "product": product,
        }]
    }).get("data") or {}
    req = float(d.get("required_margin") or 0.0)
    fin = float(d.get("final_margin") or req)
    first = (d.get("margins") or [{}])[0]
    px = float(price) if price else None
    if px is None:
        try:
            q = quote_now(spec["instrument_key"], spec["lot_size"])
            px = (q["bid"] + q["ask"]) / 2 if q["bid"] and q["ask"] else q["price"]
        except Exception:
            px = None
    notional = (px * spec["qty_multiplier"] * n_lots) if px else None
    eff_lev = (notional / req) if (notional and req > 0) else None
    return {
        "underlying": spec["underlying"],
        "contract": spec["trading_symbol"],
        "lots": n_lots,
        "api_quantity": _api_quantity(spec, n_lots),
        "required_margin": req,
        "final_margin": fin,
        "margin_per_lot": req / n_lots if req else 0.0,
        "span_margin": float(first.get("span_margin") or 0.0),
        "exposure_margin": float(first.get("exposure_margin") or 0.0),
        "additional_margin": float(first.get("additional_margin") or 0.0),
        "tender_margin": float(first.get("tender_margin") or 0.0),
        "notional": notional,
        "effective_leverage": round(eff_lev, 2) if eff_lev else None,
        "product": product,
    }


def margin(underlying, lots=1, side="BUY"):
    """Upstox's margin requirement (Rs) for `lots` lots of the front contract, overnight (product D). Read only."""
    return margin_details(underlying, lots, side)["required_margin"]


def brokerage(underlying, lots=1, price=None, product="D"):
    """Fetches exact Upstox brokerage + statutory charges (BUY & SELL) and maps them into the engine's `costs` dict."""
    spec = contract_specs(underlying)
    n_lots = max(int(lots), 1)
    api_qty = _api_quantity(spec, n_lots)
    if price is None:
        q = quote_now(spec["instrument_key"], spec["lot_size"])
        price = (q["bid"] + q["ask"]) / 2 if q["bid"] and q["ask"] else q["price"]
    price = float(price)

    def one(side):
        d = _get("/v2/charges/brokerage", {
            "instrument_token": spec["instrument_key"],
            "quantity": api_qty,
            "product": product,
            "transaction_type": side,
            "price": price,
        }).get("data", {}).get("charges") or {}
        taxes = d.get("taxes") or {}
        other = d.get("other_taxes") or {}
        brok = float(d.get("brokerage") or 0.0)
        gst = float(taxes.get("gst") or 0.0)
        stt = float(taxes.get("stt") or 0.0)
        stamp = float(taxes.get("stamp_duty") or 0.0)
        txn = float(other.get("transaction") or 0.0)
        clr = float(other.get("clearing") or 0.0)
        sebi = float(other.get("sebi_turnover") or 0.0)
        tot = float(d.get("total") or 0.0)
        return dict(total=tot, brokerage=brok, gst=gst, stt=stt, stamp_duty=stamp,
                    transaction=txn, clearing=clr, sebi_turnover=sebi)

    buy, sell = one("BUY"), one("SELL")
    notional = price * spec["qty_multiplier"] * n_lots
    # Engine formula: px * qty * pct / 100 + qty / lot_size * commission_per_lot + fixed_per_order
    # Keep fixed brokerage + its 18% GST in fixed_per_order, and map all turnover-scaled fees/taxes into pct_buy/pct_sell.
    brok_buy = buy["brokerage"] * 1.18
    brok_sell = sell["brokerage"] * 1.18
    fixed = round((brok_buy + brok_sell) / 2.0, 2)
    pct_buy = max(0.0, (buy["total"] - brok_buy) / notional * 100.0) if notional > 0 else 0.0
    pct_sell = max(0.0, (sell["total"] - brok_sell) / notional * 100.0) if notional > 0 else 0.0
    costs = dict(
        spread=0.0,
        slippage_bps=0.0,
        commission_per_lot=0.0,
        lot_size=float(spec["qty_multiplier"]),
        pct_buy=round(pct_buy, 6),
        pct_sell=round(pct_sell, 6),
        fixed_per_order=fixed,
        financing_long_pct=0.0,
        financing_short_pct=0.0,
    )
    return dict(underlying=spec["underlying"], contract=spec["trading_symbol"], lots=n_lots, price=price,
                notional=notional, buy=buy, sell=sell, round_trip=buy["total"] + sell["total"], costs=costs)


def live_slippage(underlying, lots=1, stream=None):
    """Computes live spread & order-book impact slippage (bps) from Upstox depth (websocket first, else REST quote)."""
    spec = contract_specs(underlying)
    n_lots = max(float(lots or 1), 1.0)
    if stream is not None and stream.fresh() and (getattr(stream, "depth_buy", None) or getattr(stream, "depth_sell", None)):
        buy_lv, sell_lv = stream.depth_buy, stream.depth_sell
        px, src = stream.mid if stream.mid == stream.mid else stream.last, "websocket"
    else:
        q = quote_now(spec["instrument_key"], spec["lot_size"])
        buy_lv, sell_lv = q.get("depth_buy", []), q.get("depth_sell", [])
        px, src = (q["bid"] + q["ask"]) / 2 if q["bid"] and q["ask"] else q["price"], "rest"
    est_buy = estimate_depth_fill(buy_lv, sell_lv, +1, n_lots, px)
    est_sell = estimate_depth_fill(buy_lv, sell_lv, -1, n_lots, px)
    slip_bps = max(est_buy["slippage_bps"], est_sell["slippage_bps"])
    return dict(source=src, lots=n_lots, spread=est_buy["spread"], slippage_bps=round(slip_bps, 3),
                half_spread_bps=round(est_buy["half_spread_bps"], 3), buy_vwap=est_buy["vwap"], sell_vwap=est_sell["vwap"],
                depth_covered=est_buy["depth_covered"] and est_sell["depth_covered"],
                depth_buy=buy_lv[:5], depth_sell=sell_lv[:5])


def live_price(symbol):
    spec = contract_specs(name_of(symbol))
    q = quote_now(spec["instrument_key"], spec["lot_size"])
    return dict(price=(q["bid"] + q["ask"]) / 2 if q["bid"] and q["ask"] else q["price"],
                bid=q["bid"], ask=q["ask"], time=q["time"],
                depth_buy=q.get("depth_buy", []), depth_sell=q.get("depth_sell", []))


# ---------------------------------------------------------------- account, funds, orders, trades, positions (read-only)
def _symbol_lookup():
    """Map instrument_key -> spec dict from MCX_instruments.json for enriching Upstox orders/positions."""
    path = STORE / "MCX_instruments.json"
    if not path.exists():
        return {}
    try:
        return {x["instrument_key"]: x for x in json.loads(path.read_text()) if x.get("instrument_key")}
    except Exception:
        return {}


def funds():
    """Live Upstox account funds and margin (commodity & equity). Requires daily OAuth login token."""
    d = _get("/v2/user/get-funds-and-margin").get("data") or {}
    def norm(x):
        x = x or {}
        return dict(
            available_margin=float(x.get("available_margin") or 0.0),
            used_margin=float(x.get("used_margin") or 0.0),
            payin_amount=float(x.get("payin_amount") or 0.0),
            span_margin=float(x.get("span_margin") or 0.0),
            exposure_margin=float(x.get("exposure_margin") or 0.0),
            adhoc_margin=float(x.get("adhoc_margin") or 0.0),
            notional_cash=float(x.get("notional_cash") or 0.0),
        )
    return dict(commodity=norm(d.get("commodity")), equity=norm(d.get("equity")))


def orders():
    """Today's Upstox order book (read-only)."""
    rows = _get("/v2/order/retrieve-all").get("data") or []
    sym_map = _symbol_lookup()
    out = []
    for r in rows:
        ikey = r.get("instrument_token") or ""
        meta = sym_map.get(ikey) or {}
        ls = int(float(meta.get("lot_size") or 1) or 1)
        qty = int(r.get("quantity") or 0)
        filled = int(r.get("filled_quantity") or 0)
        out.append(dict(
            order_id=r.get("order_id"),
            exchange=r.get("exchange"),
            trading_symbol=r.get("trading_symbol") or r.get("tradingsymbol"),
            instrument_token=ikey,
            underlying=meta.get("underlying_symbol") or "",
            transaction_type=r.get("transaction_type"),
            order_type=r.get("order_type"),
            product=r.get("product"),
            quantity=qty,
            lots=(qty / ls) if ls else qty,
            filled_quantity=filled,
            filled_lots=(filled / ls) if ls else filled,
            pending_quantity=int(r.get("pending_quantity") or 0),
            price=float(r.get("price") or 0.0),
            trigger_price=float(r.get("trigger_price") or 0.0),
            average_price=float(r.get("average_price") or 0.0),
            status=r.get("status"),
            status_message=r.get("status_message") or r.get("status_message_raw") or "",
            order_timestamp=r.get("order_timestamp"),
            exchange_timestamp=r.get("exchange_timestamp"),
            tag=r.get("tag"),
        ))
    return out


def order_history(order_id):
    """Status history / fill trail for one Upstox order_id."""
    return _get("/v2/order/history", {"order_id": order_id}).get("data") or []


def trades():
    """Today's executed trades from Upstox (includes exact execution average_price)."""
    rows = _get("/v2/order/trades/get-trades-for-day").get("data") or []
    sym_map = _symbol_lookup()
    out = []
    for r in rows:
        ikey = r.get("instrument_token") or ""
        meta = sym_map.get(ikey) or {}
        ls = int(float(meta.get("lot_size") or 1) or 1)
        qty = int(r.get("quantity") or 0)
        out.append(dict(
            trade_id=r.get("trade_id"),
            order_id=r.get("order_id"),
            exchange=r.get("exchange"),
            trading_symbol=r.get("trading_symbol") or r.get("tradingsymbol"),
            instrument_token=ikey,
            underlying=meta.get("underlying_symbol") or "",
            transaction_type=r.get("transaction_type"),
            order_type=r.get("order_type"),
            product=r.get("product"),
            quantity=qty,
            lots=(qty / ls) if ls else qty,
            average_price=float(r.get("average_price") or 0.0),
            order_timestamp=r.get("order_timestamp"),
            exchange_timestamp=r.get("exchange_timestamp"),
        ))
    return out


def positions():
    """Open and day positions from Upstox portfolio."""
    rows = _get("/v2/portfolio/short-term-positions").get("data") or []
    sym_map = _symbol_lookup()
    out = []
    for r in rows:
        ikey = r.get("instrument_token") or ""
        meta = sym_map.get(ikey) or {}
        ls = int(float(meta.get("lot_size") or 1) or 1)
        qty = int(r.get("quantity") or 0)
        out.append(dict(
            exchange=r.get("exchange"),
            trading_symbol=r.get("trading_symbol") or r.get("tradingsymbol"),
            instrument_token=ikey,
            underlying=meta.get("underlying_symbol") or "",
            product=r.get("product"),
            quantity=qty,
            lots=(qty / ls) if ls else qty,
            multiplier=float(r.get("multiplier") or meta.get("qty_multiplier") or 1.0),
            average_price=float(r.get("average_price") or 0.0),
            last_price=float(r.get("last_price") or 0.0),
            buy_price=float(r.get("buy_price") or 0.0),
            sell_price=float(r.get("sell_price") or 0.0),
            unrealised=float(r.get("unrealised") or 0.0),
            realised=float(r.get("realised") or 0.0),
            pnl=float(r.get("pnl") or 0.0),
            value=float(r.get("value") or 0.0),
        ))
    return out


# ---------------------------------------------------------------- live stream: Upstox Market Data Feed V3 (websocket, push)
WS_URL = "wss://api.upstox.com/v3/feed/market-data-feed"
BAR_SECONDS = 900


class _Feed:
    """The ONE websocket to Upstox for the whole app. Upstox allows only a small number of market-data connections per
    account (a second connection is refused with HTTP 403), so every contract is subscribed on this single connection
    and each message is handed to that contract's UpstoxStream. Reconnects by itself and re-checks the front-month
    contract every hour (switching the subscription at a roll)."""

    def __init__(self):
        self.streams = {}  # underlying -> UpstoxStream
        self.connected, self.reconnects, self.error, self.market_status = False, 0, "", ""
        self.last_msg = self.exch_ts = self.recv_ts = 0.0
        self.n_msgs = 0
        self._ws, self._pb = None, None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True, name="upstox-feed")
        self._thread.start()
        threading.Thread(target=self._roll_watch, daemon=True, name="upstox-feed-roll").start()

    # ---------- subscriptions ----------
    def _send(self, method, keys):
        ws = self._ws
        if ws is not None and self.connected and keys:
            data = {"instrumentKeys": list(keys)}
            if method == "sub":
                data["mode"] = "full"
            ws.send(json.dumps({"guid": str(uuid.uuid4()), "method": method, "data": data}).encode(),
                    opcode=websocket.ABNF.OPCODE_BINARY)

    def add(self, stream):
        with self._lock:
            self.streams[stream.underlying] = stream
        stream.resolve()
        try:
            self._send("sub", [stream.key])
        except Exception as e:
            self.error = f"subscribe: {e}"[:200]

    def remove(self, stream):
        with self._lock:
            if self.streams.get(stream.underlying) is stream:
                del self.streams[stream.underlying]
        try:
            self._send("unsub", [stream.key])
        except Exception:
            pass

    def _roll_watch(self):
        while True:
            time.sleep(3600)
            for s in list(self.streams.values()):
                old = s.key
                if s.resolve() and old != s.key:
                    try:
                        self._send("unsub", [old])
                        self._send("sub", [s.key])
                    except Exception as e:
                        self.error = f"roll: {e}"[:200]

    # ---------- connection ----------
    def _run(self):
        try:
            from upstox_client.feeder.proto import MarketDataFeedV3_pb2 as pb
            self._pb = pb
        except Exception as e:
            self.error = f"The Upstox feed decoder is missing (pip install upstox-python-sdk): {e}"
            return
        while True:
            try:
                if not token():
                    raise RuntimeError("No Upstox token in .env")
                for s in list(self.streams.values()):
                    s.resolve()
                self._ws = websocket.WebSocketApp(WS_URL, header={"Authorization": f"Bearer {token()}"},
                                                  on_open=self._on_open, on_message=self._on_message,
                                                  on_error=self._on_error, on_close=self._on_close)
                self._ws.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"[:200]
            self.connected = False
            self.reconnects += 1
            _event("feed disconnected", "warning", error=self.error, reconnects=self.reconnects)
            refused = "403" in self.error
            if refused:
                self.error = ("Upstox refused the connection (403). Another program is already using this account's "
                              "market-data websocket (a second copy of this app, a notebook, another Upstox tool). Close it; "
                              "this app retries every 30 seconds.")
            time.sleep(30 if refused else min(30, 1 + self.reconnects))

    def _on_open(self, ws):
        self.connected, self.error = True, ""
        _event("feed connected", reconnects=self.reconnects)
        self._send("sub", [s.key for s in list(self.streams.values()) if s.key])

    def _on_close(self, ws, *a):
        self.connected = False

    def _on_error(self, ws, err):
        self.error = str(err)[:300]

    def _on_message(self, ws, raw):
        now = time.time()
        try:
            r = self._pb.FeedResponse.FromString(raw)
        except Exception as e:
            self.error = f"decode: {e}"[:200]
            return
        self.last_msg, self.recv_ts, self.n_msgs = now, now, self.n_msgs + 1
        if r.currentTs:
            self.exch_ts = r.currentTs / 1000
        if r.HasField("marketInfo"):
            st_ = dict(r.marketInfo.segmentStatus).get("MCX_FO")
            if st_ is not None:
                self.market_status = self._pb.MarketStatus.Name(st_)
        by_key = {s.key: s for s in list(self.streams.values())}
        for key, f in r.feeds.items():
            s = by_key.get(key)
            if s is not None:
                s._apply(f, now)


_FEED = {}
_FEED_LOCK = threading.Lock()


def feed_connection():
    with _FEED_LOCK:
        if "f" not in _FEED or not _FEED["f"]._thread.is_alive():
            _FEED["f"] = _Feed()
        from . import kotak  # backup price feed for the times Upstox is not delivering
        kotak.start(_FEED["f"])
        return _FEED["f"]


class UpstoxStream:
    """One MCX gold contract on the shared Upstox websocket (Market Data Feed V3). Upstox pushes a message the moment the
    last trade, the best bid / ask or the day's OHLC changes; nothing is polled. Messages are protobuf (decoded with the
    schema shipped in the official upstox-python-sdk). Same read interface as ticks.TickStream, plus:
      day        the exchange's own open / high / low / close / volume for today (from the '1d' bar in the feed)
      ltt        exchange time of the last trade (seconds), so trade_age() is how old the last trade is
      latency()  seconds between Upstox stamping a message and it arriving here
      add_listener(fn)  fn(stream) is called on every message for this contract (the Gold MCX trader acts on these)
    Follows the front-month contract (same roll rule as the history). Read only."""

    def __init__(self, symbol):
        self.symbol, self.underlying = symbol, name_of(symbol)
        self.trades = deque(maxlen=5000)   # (exchange time, price, lots, "buy"/"sell"/"" by where it printed vs the quote)
        self.quotes = deque(maxlen=40000)  # (arrival time, bid, ask) when the quote changed
        self.ltps = deque(maxlen=40000)    # (arrival time, last traded price) on every message
        self.bid = self.ask = self.last = self.last_qty = float("nan")
        self.depth_buy, self.depth_sell = [], []  # [(price, lots), ...] up to 5 levels from Upstox Market Level
        self.last_side, self.last_msg, self.ltt = "", 0.0, 0.0
        self.day, self.contract, self.key, self.lot_size, self.qty_multiplier = None, "", None, 1.0, 1.0
        self.n_msgs = self.n_trades = self.n_quotes = 0
        self.started, self.own_error, self.record = time.time(), "", False
        self.listeners = []
        self._bar = None
        self._lock = threading.Lock()
        self.expiry, self.upx_msg, self.backup, self.backup_error = "", 0.0, False, ""  # Kotak backup feed
        self.feed = feed_connection()
        self._thread = self.feed._thread  # ticks.get_stream checks this is alive
        self.feed.add(self)

    def resolve(self):
        """Look up the front-month contract (cached instrument list). Returns True when it worked."""
        try:
            sp = contract_specs(self.underlying)
            self.key, self.contract, self.expiry = sp["instrument_key"], sp["trading_symbol"], sp["expiry"]
            self.lot_size = float(sp["lot_size"] or 1) or 1.0  # the feed's trade quantity is in these units
            self.qty_multiplier = float(sp["qty_multiplier"] or 1) or 1.0
            return True
        except Exception as e:
            self.own_error = f"contract lookup: {e}"[:200]
            return False

    # connection state lives on the shared feed
    connected = property(lambda self: self.feed.connected)
    reconnects = property(lambda self: self.feed.reconnects)
    market_status = property(lambda self: self.feed.market_status)
    exch_ts = property(lambda self: self.feed.exch_ts)
    recv_ts = property(lambda self: self.feed.recv_ts)
    error = property(lambda self: self.feed.error or self.own_error)

    def stop(self):
        self.feed.remove(self)

    def add_listener(self, fn):
        if fn not in self.listeners:
            self.listeners.append(fn)

    def remove_listener(self, fn):
        if fn in self.listeners:
            self.listeners.remove(fn)

    # ---------- messages (called by the shared feed) ----------
    def _apply(self, f, now):
        try:
            self.last_msg, self.n_msgs = now, self.n_msgs + 1
            self.upx_msg, self.backup = now, False  # Upstox is delivering: it takes over from the backup
            ff = f.fullFeed.marketFF
            lt = ff.ltpc if f.HasField("fullFeed") else f.ltpc
            qs = ff.marketLevel.bidAskQuote
            buy_lv, sell_lv = [], []
            for q_lvl in qs:
                bp, bq = float(getattr(q_lvl, "bidP", 0) or 0), float(getattr(q_lvl, "bidQ", 0) or 0)
                ap, aq = float(getattr(q_lvl, "askP", 0) or 0), float(getattr(q_lvl, "askQ", 0) or 0)
                if bp > 0 and bq > 0:
                    buy_lv.append((bp, bq / self.lot_size if (self.lot_size > 1 and bq >= self.lot_size) else bq))
                if ap > 0 and aq > 0:
                    sell_lv.append((ap, aq / self.lot_size if (self.lot_size > 1 and aq >= self.lot_size) else aq))
            if buy_lv:
                self.depth_buy = buy_lv
            if sell_lv:
                self.depth_sell = sell_lv
            bid = qs[0].bidP if len(qs) and qs[0].bidP else float("nan")
            ask = qs[0].askP if len(qs) and qs[0].askP else float("nan")
            if (bid, ask) != (self.bid, self.ask) and bid == bid:
                self.bid, self.ask = bid, ask
                self.quotes.append((now, bid, ask))
                self.n_quotes += 1
            if lt.ltp and (lt.ltt / 1000 != self.ltt or lt.ltp != self.last):
                new_trade = lt.ltt / 1000 != self.ltt
                self.last, self.last_qty, self.ltt = float(lt.ltp), float(lt.ltq) / self.lot_size, lt.ltt / 1000
                if new_trade:
                    self.last_side = "buy" if lt.ltp >= self.ask else "sell" if lt.ltp <= self.bid else ""
                    self.trades.append((self.ltt, self.last, self.last_qty, self.last_side))
                    self.n_trades += 1
            if self.last == self.last:
                self.ltps.append((now, self.last))
            for o in ff.marketOHLC.ohlc:
                if o.interval == "1d":
                    self.day = dict(open=o.open, high=o.high, low=o.low, close=o.close, volume=float(o.vol), ts=o.ts / 1000)
            px = self.mid if self.mid == self.mid else self.last
            if px == px:
                self._on_price(now, px)
        except Exception as e:
            self.own_error = f"{type(e).__name__}: {e}"[:200]
            return
        self.raw = f  # the message itself, for the tick recorder
        self._notify()

    def _notify(self):
        for fn in list(self.listeners):
            try:
                fn(self)
            except Exception as e:
                self.own_error = f"listener: {type(e).__name__}: {e}"[:200]

    def apply_backup(self, q, now):
        """One Kotak quote (kotak.parse) while Upstox is not delivering. Order book depth is dropped (fills then use the
        best bid / ask plus slippage) and day volume is 0, because Kotak's volume units are not verified against Upstox's."""
        self.last_msg, self.n_msgs, self.backup, self.backup_error = now, self.n_msgs + 1, True, ""
        self.depth_buy, self.depth_sell, self.raw = [], [], None
        if (q["bid"], q["ask"]) != (self.bid, self.ask):
            self.bid, self.ask = q["bid"], q["ask"]
            if self.bid == self.bid:
                self.quotes.append((now, self.bid, self.ask))
                self.n_quotes += 1
        stamp = q["time"] if q["time"] == q["time"] and abs(now - q["time"]) < 86400 else 0.0
        if q["last"] != self.last or (stamp and stamp > self.ltt):
            self.last, self.ltt = q["last"], stamp or now
            self.last_qty = q["qty"]
            self.last_side = "buy" if self.last >= self.ask else "sell" if self.last <= self.bid else ""
            self.trades.append((self.ltt, self.last, self.last_qty, self.last_side))
            self.n_trades += 1
        self.ltps.append((now, self.last))
        if q["open"] == q["open"]:
            self.day = dict(open=q["open"], high=q["high"], low=q["low"], close=self.last, volume=0.0, ts=now)
        px = self.mid if self.mid == self.mid else self.last
        self._on_price(now, px)
        self._notify()

    def _on_price(self, t, price):
        start = int(t // BAR_SECONDS * BAR_SECONDS)
        with self._lock:
            b = self._bar
            if b is None or b["start"] != start:
                b = dict(start=start, open=price, high=price, low=price, close=price, volume=0.0)
                threading.Thread(target=self._seed, args=(start, self.key), daemon=True).start()
            b["high"], b["low"], b["close"] = max(b["high"], price), min(b["low"], price), price
            self._bar = b

    def _seed(self, start, key):
        """The true open / high / low of a 15m bar the feed joined mid-way (REST, off the websocket thread)."""
        try:
            bars = intraday(key)
            ts = pd.Timestamp(start, unit="s")
            if ts in bars.index:
                r = bars.loc[ts]
                with self._lock:
                    if self._bar and self._bar["start"] == start:
                        self._bar.update(open=float(r["Open"]), high=max(float(r["High"]), self._bar["high"]),
                                         low=min(float(r["Low"]), self._bar["low"]), volume=float(r["Volume"]))
        except Exception:
            pass

    def forming(self):
        with self._lock:
            b = dict(self._bar) if self._bar else None
        if b is None or b["start"] != int(time.time() // BAR_SECONDS * BAR_SECONDS):
            return None
        b["start"] = pd.Timestamp(b["start"], unit="s")
        return b

    # ---------- read side ----------
    @property
    def mid(self):
        return (self.bid + self.ask) / 2 if self.bid == self.bid and self.ask == self.ask else float("nan")

    def age(self):
        """Seconds since the last websocket message."""
        return time.time() - self.last_msg if self.last_msg else float("inf")

    def trade_age(self):
        """Seconds since the last trade on the exchange."""
        return time.time() - self.ltt if self.ltt else float("inf")

    def latency(self):
        """Upstox's message stamp to arrival here, in seconds (includes any clock difference)."""
        return self.recv_ts - self.exch_ts if self.exch_ts and self.recv_ts else float("nan")

    def fresh(self, within=300):
        if self.backup:  # polled every second: 15 s without an answer means the price is stale
            return self.age() < 15 and self.mid == self.mid
        # Upstox only sends when something changes, so a quiet market is not a stale one while the socket is up
        return self.connected and self.age() < within and self.mid == self.mid

    def rate(self, seconds=10):
        cut = time.time() - seconds
        return sum(1 for t, _ in list(self.ltps) if t >= cut) / seconds

    def recent_mid(self, seconds=300, max_points=600):
        cut = time.time() - seconds
        rows = [(t, (b + a) / 2) for t, b, a in list(self.quotes) if t >= cut]
        if len(rows) > max_points:
            rows = rows[::len(rows) // max_points + 1]
        return pd.DataFrame(rows, columns=["time", "mid"]).assign(time=lambda d: pd.to_datetime(d["time"], unit="s"))

    def recent_ltp(self, seconds=300, max_points=600):
        cut = time.time() - seconds
        rows = [(t, p) for t, p in list(self.ltps) if t >= cut]
        if len(rows) > max_points:
            rows = rows[::len(rows) // max_points + 1]
        return pd.DataFrame(rows, columns=["time", "ltp"]).assign(time=lambda d: pd.to_datetime(d["time"], unit="s"))

    def estimate_fill(self, side, lots=1.0):
        """Expected VWAP fill and slippage from live multi-level Upstox depth."""
        px = self.mid if self.mid == self.mid else self.last
        return estimate_depth_fill(self.depth_buy, self.depth_sell, side, lots, px)

    def tape(self, n=10):
        rows = list(self.trades)[-n:][::-1]
        return pd.DataFrame([(pd.Timestamp(t, unit="s") + IST, p, q, s) for t, p, q, s in rows],
                            columns=["Time (IST)", "Price", "Lots", "Aggressor"])

    def status(self):
        on_backup = self.backup and self.fresh()
        return dict(connected=self.connected or on_backup, age=self.age(), trade_age=self.trade_age(),
                    latency=float("nan") if self.backup else self.latency(),
                    reconnects=self.reconnects, quotes=self.n_quotes, trades=self.n_trades, messages=self.n_msgs,
                    feed_messages=self.feed.n_msgs, contracts_on_feed=len(self.feed.streams),
                    rate=self.rate(), error=self.backup_error or ("" if on_backup else self.error), uptime=time.time() - self.started, contract=self.contract,
                    market=self.market_status, source="kotak backup" if on_backup else "websocket")

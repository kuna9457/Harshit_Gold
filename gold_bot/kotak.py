"""Kotak Neo as the BACKUP live price feed for MCX gold. Read only: nothing is ever ordered.

Upstox stays the main feed. While the market is open and Upstox is not delivering (no token, expired token, socket down or
silent), this polls Kotak's quote API once a second and hands the price to the same stream the trader already reads.
The moment Upstox sends again, it takes over. Kotak's quote and contract-list APIs need only the API token from the Neo
app (More > Trade API), so there is no daily TOTP login. Put it in .env as KOTAK_CONSUMER_KEY and restart.

Check it by hand:  python -m gold_bot.kotak
"""
import io
import os
import threading
import time
from datetime import date

import pandas as pd
import requests

from . import upstox

BASE = "https://mis.kotaksecurities.com/script-details/1.0"
POLL_SECONDS = 1.0
DOWN_AFTER = 10  # seconds without an Upstox message while its socket is down
SILENT_AFTER = 60  # seconds without a message while the socket says it is up
MAX_JUMP = 0.15  # a price this far from the last known one is refused (wrong contract or wrong units)

_LOCK = threading.Lock()
_STATE = dict(thread=None, scrips=None, scrips_day=None)


def key():
    return os.environ.get("KOTAK_CONSUMER_KEY", "").strip()


def configured():
    return bool(key())


def _get(url):
    r = requests.get(url, headers={"Authorization": key(), "Content-Type": "application/x-www-form-urlencoded"}, timeout=10)
    if r.status_code != 200:
        raise RuntimeError(f"Kotak error {r.status_code}: {r.text[:150]}")
    return r.json()


def scrips():
    """Kotak's MCX contract list, downloaded once a day."""
    if _STATE["scrips"] is None or _STATE["scrips_day"] != date.today():
        files = _get(f"{BASE}/masterscrip/file-paths")["data"]["filesPaths"]
        url = next(f for f in files if "mcx_fo" in f.lower())
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content), low_memory=False)
        df.columns = [c.strip().strip(";") for c in df.columns]
        _STATE.update(scrips=df, scrips_day=date.today())
    return _STATE["scrips"]


def token_for(underlying, expiry):
    """Kotak's instrument token for the SAME future Upstox follows (matched on the expiry date)."""
    df = scrips()
    fut = df[(df["pSymbolName"].astype(str).str.strip().str.upper() == underlying)
             & (df["pOptionType"].astype(str).str.strip().str.upper() == "XX")]
    when = pd.to_datetime(pd.to_numeric(fut["pExpiryDate"], errors="coerce"), unit="s")
    hit = fut[(when.dt.normalize() - pd.Timestamp(expiry)).abs() <= pd.Timedelta(days=1)]
    if hit.empty:
        raise RuntimeError(f"Kotak has no {underlying} future expiring {expiry}")
    return str(int(hit.iloc[0]["pSymbol"]))


def quotes(tokens):
    """{token: quote} for MCX instrument tokens, in one request."""
    names = ",".join(f"mcx_fo|{t}" for t in tokens)
    d = _get(f"{BASE}/quotes/neosymbol/{names}/all")
    if not isinstance(d, list):
        raise RuntimeError(f"Kotak quote refused: {str(d)[:150]}")
    return {str(q.get("exchange_token")): q for q in d}


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v if v > 0 else float("nan")


def parse(q):
    """The fields the bot uses from one Kotak quote."""
    depth, ohlc = q.get("depth") or {}, q.get("ohlc") or {}
    best = lambda side: _num((depth.get(side) or [{}])[0].get("price"))
    return dict(last=_num(q.get("ltp")), qty=_num(q.get("last_traded_quantity")), bid=best("buy"), ask=best("sell"),
                time=_num(q.get("lstup_time")), open=_num(ohlc.get("open")), high=_num(ohlc.get("high")),
                low=_num(ohlc.get("low")))


def upstox_down(stream, now):
    since = stream.upx_msg or stream.started
    return now - since > (SILENT_AFTER if stream.connected else DOWN_AFTER)


def _market_open():
    t = pd.Timestamp.now(tz="UTC").tz_localize(None) + upstox.IST
    return t.dayofweek < 5 and 9 * 60 <= t.hour * 60 + t.minute < 23 * 60 + 30


def step(streams, tokens):
    """One poll for every stream Upstox is not serving. `tokens` caches {(underlying, expiry): token}."""
    now = time.time()
    need = [s for s in streams if upstox_down(s, now)]
    if not need:
        return
    ids = {}
    for s in need:
        try:
            k = (s.underlying, s.expiry)
            if k not in tokens:
                tokens[k] = token_for(*k)
            ids[tokens[k]] = s
        except Exception as e:
            s.backup_error = f"Kotak: {e}"[:200]
    if not ids:
        return
    try:
        got = quotes(list(ids))
    except Exception as e:
        for s in ids.values():
            s.backup_error = f"Kotak: {type(e).__name__}: {e}"[:200]
        return
    for tok, s in ids.items():
        q = parse(got.get(tok, {}))
        if q["last"] != q["last"]:
            s.backup_error = "Kotak sent no price"
        elif s.last == s.last and abs(q["last"] / s.last - 1) > MAX_JUMP:
            s.backup_error = f"Kotak price {q['last']:,.0f} is too far from the last price {s.last:,.0f}: refused"
        else:
            s.apply_backup(q, time.time())


def _run(feed):
    tokens = {}
    while True:
        time.sleep(POLL_SECONDS)
        try:
            if _market_open():
                step(list(feed.streams.values()), tokens)
        except Exception as e:  # the backup must never take the app down
            feed.error = f"Kotak backup: {type(e).__name__}: {e}"[:200]


def start(feed):
    """Watch the shared Upstox feed. Does nothing without a Kotak token."""
    with _LOCK:
        if configured() and (_STATE["thread"] is None or not _STATE["thread"].is_alive()):
            _STATE["thread"] = threading.Thread(target=_run, args=(feed,), daemon=True, name="kotak-backup")
            _STATE["thread"].start()


if __name__ == "__main__":
    if not configured():
        raise SystemExit("Add KOTAK_CONSUMER_KEY=... to the .env file first.")
    for u in ("GOLD", "GOLDM"):
        sp = upstox.contract_specs(u)
        tok = token_for(u, sp["expiry"])
        q = quotes([tok])[tok]
        print(u, "expiry", sp["expiry"], "token", tok, parse(q), "day volume:", q.get("last_volume"))
        if upstox.configured():
            try:
                print("   Upstox:", upstox.quote_now(sp["instrument_key"]))
            except Exception as e:
                print("   Upstox quote failed:", type(e).__name__)

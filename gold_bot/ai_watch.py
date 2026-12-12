"""AI Trader supervisor: watches the live bot, reviews trades, researches improvements off-hours. Advice only.

It never places orders and never changes a setting. A proposal becomes a new saved setting only when the owner accepts it.

Market open (Mon-Fri 09:00-23:30 IST), every AI_LIVE_MINUTES:
    compact snapshot of the running session -> cheap model -> notes in ai_observations; each new closed trade -> ai_trade_reviews.
Market closed (once per closed window):
    research worker (separate process) tests the running setting against one-change-at-a-time variations with the
    real backtest engine on 4 fixed folds, then a second round from the best. A variation is proposed only when it beats the
    current setting on the worst fold AND overall. Otherwise the current setting is kept. The stronger model writes the report.

Config (server .env): OPENROUTER_API_KEY, AI_MODEL_FAST, AI_MODEL_DEEP, AI_DAILY_BUDGET_USD, AI_LIVE_MINUTES, AI_WATCH=0 to switch off.
"""
import copy
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

from . import journal, store, upstox

URL = "https://openrouter.ai/api/v1/chat/completions"
FOLDS = [("2010-01-01", "2013-12-31"), ("2014-01-01", "2017-12-31"), ("2018-01-01", "2021-12-31"), ("2022-01-01", None)]
PROMPT_VERSION = "ai-watch-1"
STATE = dict(running=False, last_live=0.0, last_research_window=None, research_pid=None, error="", last_call=None)
_LOCK = threading.Lock()

ROLE = """You are a senior gold futures trader supervising a rule-based MCX GOLD/GOLDM paper-trading bot.
The bot scores gold from weighted factor signals (-1..+1): score = sum(w*signal)/sum(w). Long when score >= entry_threshold,
short (if allowed) when score <= -entry_threshold. Gates: regime filter, tech veto, volume filters, risk brakes.
Stop = sl_atr_mult x ATR, target = tp_rr x stop, exit when score crosses exit_threshold. Live: tech factor is recomputed every
tick, macro factors stay at the last finished day. Known gap: the live engine does not apply the tech veto or HMM gate.
You only advise. Never invent numbers: use only what is in the data given. Judge decisions by process, not only P&L.
Reply with JSON only."""


# ---------------------------------------------------------------- config / budget
def cfg():
    e = os.environ.get
    local = (e("AI_PROVIDER") or "openrouter").lower() == "ollama"
    return dict(local=local, base=(e("AI_BASE_URL") or "http://127.0.0.1:11434").rstrip("/"),
                key=(e("OPENROUTER_API_KEY") or "").strip(), fast=e("AI_MODEL_FAST") or "anthropic/claude-haiku-5.5",
                deep=e("AI_MODEL_DEEP") or "deepseek/deepseek-v3.2", budget=float(e("AI_DAILY_BUDGET_USD") or 1.0),
                live_minutes=float(e("AI_LIVE_MINUTES") or 30), on=(e("AI_WATCH") or "1") != "0")


def _db():
    return getattr(store.store, "db", None)


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _save(coll, doc):
    doc = {"_id": doc.get("_id") or uuid.uuid4().hex, "time": _now(), "prompt_version": PROMPT_VERSION, **doc}
    db = _db()
    if db is not None:
        db[coll].replace_one({"_id": doc["_id"]}, journal.clean(doc), upsert=True)
    else:
        f = store.DATA / "live" / "ai" / f"{coll}.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(journal.clean(doc), default=str) + "\n")
    return doc


def read(coll, limit=50, q=None):
    db = _db()
    if db is not None:
        return list(db[coll].find(q or {}).sort("time", -1).limit(int(limit)))
    f = store.DATA / "live" / "ai" / f"{coll}.jsonl"
    if not f.exists():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if all(r.get(k) == v for k, v in (q or {}).items())]
    return rows[::-1][:int(limit)]


def spent_today():
    day = _now().replace(hour=0, minute=0, second=0, microsecond=0)
    return float(sum(r.get("cost") or 0 for r in read("ai_usage", 5000) if pd.Timestamp(r["time"]) >= day))


# ---------------------------------------------------------------- model call
def ask(task, data, deep=False, max_tokens=1500):
    """One OpenRouter call that must return a JSON object. Returns (dict, error)."""
    c = cfg()
    if c["local"]:
        return _ask_local(c, task, data, deep, max_tokens)
    if not c["key"]:
        return None, "OPENROUTER_API_KEY is not set"
    if spent_today() >= c["budget"]:
        return None, f"daily AI budget of ${c['budget']:.2f} reached"
    model = c["deep"] if deep else c["fast"]
    # Hidden "thinking" counts against max_tokens and can leave no room for the answer: off for quick checks,
    # limited (with extra room) for the deep report.
    reasoning = {"effort": "low"} if deep else {"enabled": False}
    body = dict(model=model, max_tokens=max_tokens * (3 if deep else 1), temperature=0.2, response_format={"type": "json_object"},
                usage={"include": True}, reasoning=reasoning,
                messages=[{"role": "system", "content": ROLE},
                          {"role": "user", "content": task + "\n\nDATA:\n" + json.dumps(data, default=str)[:60000]}])
    err = ""
    for attempt in range(3):
        t0 = time.time()
        try:
            r = requests.post(URL, json=body, timeout=120,
                              headers={"Authorization": f"Bearer {c['key']}", "X-Title": "gold-bot-ai-watch"})
            if r.status_code == 429 or r.status_code >= 500:
                err = f"HTTP {r.status_code}"
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            u = j.get("usage") or {}
            _save("ai_usage", dict(model=j.get("model", model), task=task[:80], tokens_in=u.get("prompt_tokens"),
                                   tokens_out=u.get("completion_tokens"), cost=u.get("cost"), seconds=round(time.time() - t0, 1)))
            ch = (j.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            text = (msg.get("content") or msg.get("reasoning") or "").strip()
            if not text or "{" not in text:  # empty reply (often cut off at max_tokens): retry with more room
                err = f"empty reply from {j.get('model', model)} (finish: {ch.get('finish_reason')}, {j.get('error') or ''})"
                body["max_tokens"] = int(body["max_tokens"] * 1.5)
                continue
            if text.startswith("```"):
                text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
            out = json.loads(text[text.find("{"):text.rfind("}") + 1])
            STATE["last_call"] = _now()
            return dict(out, _model=j.get("model", model)), ""
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            err = f"bad reply: {e}"
        except requests.RequestException as e:
            err = journal.mask(f"{type(e).__name__}: {e}")[:200]
    return None, err


def _parse(text):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


def _ask_local(c, task, data, deep, max_tokens):
    """Same contract as ask(), on a local Ollama model (free, runs on this PC's GPU)."""
    model = c["deep"] if deep else c["fast"]
    body = dict(model=model, stream=False, format="json", think=False, keep_alive=os.environ.get("AI_KEEP_ALIVE") or "1m",
                options=dict(temperature=0.2, num_ctx=int(os.environ.get("AI_NUM_CTX") or 16384),
                             num_predict=max_tokens * (2 if deep else 1)),
                messages=[{"role": "system", "content": ROLE},
                          {"role": "user", "content": task + "\n\nDATA:\n" + json.dumps(data, default=str)[:40000]}])
    err = ""
    for attempt in range(2):
        t0 = time.time()
        try:
            r = requests.post(c["base"] + "/api/chat", json=body, timeout=600)
            r.raise_for_status()
            j = r.json()
            _save("ai_usage", dict(model=f"local:{model}", task=task[:80], tokens_in=j.get("prompt_eval_count"),
                                   tokens_out=j.get("eval_count"), cost=0.0, seconds=round(time.time() - t0, 1)))
            out = _parse((j.get("message") or {}).get("content"))
            STATE["last_call"] = _now()
            return dict(out, _model=f"local:{model}"), ""
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
            err = f"bad reply from local {model}: {e}"
        except requests.RequestException as e:
            err = f"local model not reachable at {c['base']} (is Ollama running?): {type(e).__name__}"
    return None, err


# ---------------------------------------------------------------- live monitoring
def _session():
    from . import mcx_live
    return mcx_live.get()


def snapshot(sess):
    """Compact view of what the bot is doing right now (no secrets, a few thousand tokens)."""
    st = sess.get("live") or {}
    p = sess.get("params") or {}
    keep = {k: v for k, v in p.items() if not k.startswith(("w_tf", "inc_tf", "mtf_"))}

    def recent(kind, n, cols):
        df = journal.read(kind, n, session=sess.get("started"))
        return [] if df.empty else df[[c for c in cols if c in df]].astype(str).to_dict("records")

    return dict(
        now_ist=str(pd.Timestamp.now(tz="UTC").tz_localize(None) + upstox.IST), setting=sess.get("strategy") or sess.get("label"),
        underlying=sess.get("underlying"), capital=sess.get("capital"), rules=sess.get("rules"), params=keep,
        position=st.get("position"), entries=st.get("entries"), cooldown_until=st.get("cooldown_until"),
        closed_trades=st.get("trades", [])[-10:],
        checks=recent("checks", 4, ["time_ist", "reason", "price", "verdict", "factors", "gates"]),
        signals=recent("signals", 5, ["time_ist", "score", "factors"]),
        activity=recent("activity", 15, ["time_ist", "event", "level", "error", "reason"]))


def live_check(sess):
    snap = snapshot(sess)
    out, err = ask(
        "Review the live bot state. Check: is the score consistent with the factor signals and weights; is any input stale or "
        "stuck; were any qualifying signals blocked and was that right; is position size / stop / target consistent with the "
        "rules; any feed or data errors; anything unusual. Return {\"status\": \"ok|warn|alert\", \"summary\": str, "
        "\"notes\": [{\"severity\": \"info|warn|alert\", \"area\": \"score|data|risk|execution|feed|settings\", \"text\": str}]}",
        snap)
    if out is None:
        STATE["error"] = err
        return None
    return _save("ai_observations", dict(kind="live", session=sess.get("started"), setting=snap["setting"], model=out.pop("_model"),
                                         **out))


def review_new_trades(sess):
    done = {r.get("trade_key") for r in read("ai_trade_reviews", 500, {"session": sess.get("started")})}
    for t in (sess.get("live") or {}).get("trades", []):
        key = f"{t.get('entry_date')}|{t.get('exit_date')}"
        if key in done:
            continue
        out, err = ask(
            "Review this closed paper trade like a senior trader. Answer: why it was taken, what argued against it, was it a "
            "valid decision with the information then, was execution realistic, were stop and target sensible for the ATR, "
            "lesson. Return {\"verdict\": \"good decision|acceptable|poor decision\", \"why_taken\": str, \"against\": str, "
            "\"execution\": str, \"stop_target\": str, \"lesson_tags\": [\"factor|threshold|risk|regime|data|none\"], "
            "\"lesson\": str}", dict(trade=t, params=sess.get("params"), rules=sess.get("rules")))
        if out is None:
            STATE["error"] = err
            return
        _save("ai_trade_reviews", dict(session=sess.get("started"), trade_key=key, trade=t, model=out.pop("_model"), **out))


# ---------------------------------------------------------------- research (off-hours, separate process)
def _fold_stats(eq, trades, start, end):
    e = eq.loc[start:end] if end else eq.loc[start:]
    if len(e) < 50:
        return None
    yrs = max((e.index[-1] - e.index[0]).days / 365.25, 0.5)
    net = float(e.iloc[-1] - e.iloc[0])
    dd = float((e - e.cummax()).min())
    tr = trades[(trades["entry_date"] >= start) & ((trades["entry_date"] <= end) if end else True)] if len(trades) else trades
    return dict(net_yr=net / yrs, max_dd=dd, ratio=(net / yrs) / max(abs(dd), 1.0), trades_yr=len(tr) / yrs)


def evaluate(gold, raw, params, costs, capital):
    from . import engine
    res = engine.run_backtest(gold, raw, {**params, "use_hmm_gate": False}, costs, capital, with_gross=False)
    eq = res["curves"]["Strategy (net of charges)"]
    tr = res["trades"]
    folds = [_fold_stats(eq, tr, s, e) for s, e in FOLDS]
    folds = [f for f in folds if f]
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.5)
    return dict(worst_ratio=min(f["ratio"] for f in folds) if folds else -9, folds=folds,
                net_total=float(eq.iloc[-1] - eq.iloc[0]), max_dd=float((eq - eq.cummax()).min()),
                trades_yr=len(tr) / yrs, worst_trade=float(tr["net_pnl"].min()) if len(tr) else 0.0)


def variations(p):
    """One change at a time around the current setting."""
    from .config import FACTORS
    out = []
    add = lambda label, **ch: out.append((label, ch))
    for k, step, lo, hi in (("entry_threshold", 0.1, -0.5, 0.9), ("exit_threshold", 0.1, -0.9, 0.9),
                            ("sl_atr_mult", 0.5, 0.5, 6), ("tp_rr", 1.0, 0.5, 10), ("cooldown_bars", 2, 0, 20),
                            ("win_tech", 20, 10, 504), ("z_clip", 0.5, 0.5, 4)):
        for s in (-step, step):
            v = round(float(p[k]) + s, 4)
            if lo <= v <= hi:
                add(f"{k} {p[k]} -> {v}", **{k: int(v) if isinstance(p[k], int) else v})
    for k in FACTORS:
        add(f"{'untick' if p.get(f'inc_{k}') else 'tick'} {k}", **{f"inc_{k}": not p.get(f"inc_{k}")})
        if p.get(f"inc_{k}"):
            add(f"flip direction {k}", **{f"dir_{k}": -int(p[f"dir_{k}"])})
            for s in (-3, 3):
                w = int(p[f"w_{k}"]) + s
                if 1 <= w <= 10:
                    add(f"weight {k} {p[f'w_{k}']} -> {w}", **{f"w_{k}": w})
    for k in ("use_regime", "rg_tech_veto", "use_streak_brake", "use_event_rule", "allow_short"):
        add(f"{k} -> {not p.get(k)}", **{k: not p.get(k)})
    add("signal_mode -> " + ("continuous" if p.get("signal_mode") == "binary" else "binary"),
        signal_mode="continuous" if p.get("signal_mode") == "binary" else "binary")
    return out


def better(new, base):
    return (new["worst_ratio"] > base["worst_ratio"] * 1.1 + 0.02 and new["net_total"] >= base["net_total"] * 0.9
            and new["trades_yr"] >= 3)


def research(budget_runs=120):
    """Runs in its own process. Writes ai_experiments, an ai_proposals entry if something wins, and the nightly report."""
    from . import mcx, mcx_live
    from .config import DEFAULT_PARAMS
    sess = _session()
    if sess is None:
        named = cfg_champion()
        if not named:
            return
        doc = store.store.load_named(named)
        base_p, costs, capital, setting = doc["params"], doc["costs"], doc["capital"], named
    else:
        base_p, costs, capital, setting = sess["params"], sess["costs"], sess["capital"], sess.get("strategy") or sess.get("label")
    base_p = {**DEFAULT_PARAMS, **base_p}
    g, raw, _ = mcx_live.macro()
    gold = mcx.daily(g, raw["usdinr"])[["Open", "High", "Low", "Close", "Volume"]]
    run_id = f"R{_now():%Y%m%d%H%M}"
    base = evaluate(gold, raw, base_p, costs, capital)
    rows, best_p, best, n = [], base_p, base, 0
    for rnd in (1, 2):
        cands = []
        for label, ch in variations(best_p):
            if n >= budget_runs:
                break
            n += 1
            try:
                r = evaluate(gold, raw, {**best_p, **ch}, costs, capital)
            except Exception as e:
                r = dict(error=str(e)[:200], worst_ratio=-9, net_total=0, trades_yr=0)
            row = dict(run=run_id, round=rnd, setting=setting, change=label, overrides=ch, **r, beats_current=better(r, best)
                       if "error" not in r else False)
            rows.append(row)
            _save("ai_experiments", row)
            if row["beats_current"]:
                cands.append((r["worst_ratio"], ch, label, r))
        if not cands:
            break
        cands.sort(key=lambda x: -x[0])
        _, ch, label, r = cands[0]
        best_p, best = {**best_p, **ch}, r

    changes = {k: v for k, v in best_p.items() if base_p.get(k) != v}
    proposal = None
    if changes:
        proposal = _save("ai_proposals", dict(run=run_id, setting=setting, status="proposed", changes=changes,
                                              current=base, proposed=best, costs=costs, capital=capital, params=best_p))
    top = sorted([r for r in rows if "error" not in r], key=lambda r: -r["worst_ratio"])[:10]
    data = dict(setting=setting, current=base, tested=len(rows), top_variations=[
        {k: r[k] for k in ("change", "worst_ratio", "net_total", "max_dd", "trades_yr", "beats_current")} for r in top],
        proposal=dict(changes=changes, result=best) if proposal else None,
        live=snapshot(sess) if sess else None, recent_reviews=[{k: r.get(k) for k in ("verdict", "lesson", "lesson_tags")}
                                                                for r in read("ai_trade_reviews", 20)],
        recent_notes=[{k: r.get(k) for k in ("status", "summary")} for r in read("ai_observations", 20)])
    out, err = ask(
        "Write the off-hours report for the owner in plain simple English. Cover: what the bot did today (live data), problems "
        "found, what was backtested and the result, and the recommendation. If proposal is null say the current setting stays. "
        "If there is a proposal, explain each change, the before/after numbers (worst fold ratio = profit per year / max drawdown "
        "on the weakest of 4 periods), and risks such as overfitting. Return {\"headline\": str, \"today\": str, \"problems\": [str], "
        "\"research\": str, \"recommendation\": \"keep current|test proposal in paper\", \"proposal_explained\": str, "
        "\"next_research\": [str]}", data, deep=True, max_tokens=2500)
    _save("ai_reports", dict(kind="offhours", run=run_id, setting=setting, proposal_id=proposal and proposal["_id"],
                             numbers=data, report=out, error=err, model=out and out.pop("_model")))


def cfg_champion():
    return os.environ.get("AI_CHAMPION") or ""


def _window_key(now_ist):
    """Identifies one closed-market window (the night after a session, or a weekend day)."""
    d = now_ist - pd.Timedelta(hours=9)
    return f"{d:%Y-%m-%d}"


def _start_research():
    p = subprocess.Popen([sys.executable, "-m", "gold_bot.ai_watch", "research"], cwd=str(store.DATA.parent),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    STATE["research_pid"] = p.pid
    STATE["research_proc"] = p


def research_running():
    p = STATE.get("research_proc")
    return p is not None and p.poll() is None


def run_now(what):
    """Manual trigger from the dashboard."""
    sess = _session()
    if what == "research":
        if research_running():
            return "research already running"
        _start_research()
        return "research started"
    if sess is None:
        return "no running session to check"
    live_check(sess)
    review_new_trades(sess)
    return STATE["error"] or "done"


# ---------------------------------------------------------------- scheduler thread
def _loop():
    from .mcx_tick import market_open
    while True:
        try:
            c = cfg()
            if c["on"] and (c["key"] or c["local"]):
                now = pd.Timestamp.now(tz="UTC").tz_localize(None)
                sess = _session()
                if market_open(now):
                    if sess and time.time() - STATE["last_live"] >= c["live_minutes"] * 60:
                        STATE["last_live"] = time.time()
                        live_check(sess)
                        review_new_trades(sess)
                else:
                    if sess:
                        review_new_trades(sess)
                    key = _window_key(now + upstox.IST)
                    if (os.environ.get("AI_NIGHT_RESEARCH") or "1") != "0" and STATE["last_research_window"] != key \
                            and not research_running():
                        STATE["last_research_window"] = key
                        _start_research()
        except Exception as e:
            STATE["error"] = journal.mask(f"{type(e).__name__}: {e}")[:250]
        time.sleep(60)


def ensure():
    with _LOCK:
        if not STATE["running"]:
            STATE["running"] = True
            threading.Thread(target=_loop, name="ai-watch", daemon=True).start()


def status():
    c = cfg()
    return dict(on=c["on"], configured=bool(c["key"]) or c["local"], provider="ollama (local)" if c["local"] else "openrouter", model_fast=c["fast"], model_deep=c["deep"], budget_usd=c["budget"],
                spent_today_usd=round(spent_today(), 4), live_minutes=c["live_minutes"], last_call=STATE["last_call"],
                research_running=research_running(), error=STATE["error"])


def accept(pid):
    """Owner accepted a proposal: save it as a NEW named setting. The running session is not touched."""
    rows = read("ai_proposals", 1, {"_id": pid})
    if not rows:
        raise KeyError(pid)
    pr = rows[0]
    name = f"AI {pr['setting'] or 'setting'} {pr['run']}"[:60]
    store.store.save_named(name, dict(params=pr["params"], costs=pr["costs"], capital=pr["capital"], rf_pct=4.0,
                                      bt_market="MCX", cost_preset="MCX gold, Upstox data (INR per 10 g)"))
    _save("ai_proposals", dict(pr, status="accepted", saved_as=name))
    return name


def reject(pid):
    rows = read("ai_proposals", 1, {"_id": pid})
    if rows:
        _save("ai_proposals", dict(rows[0], status="rejected"))


if __name__ == "__main__" and sys.argv[1:] == ["loop"]:
    # Stand-alone watcher (e.g. on a PC with a local model). It only reads the bot's data and writes ai_* records;
    # it never starts or touches the trader.
    print("AI watcher running:", {k: v for k, v in status().items() if k != "error"}, flush=True)
    _loop()

if __name__ == "__main__" and sys.argv[1:] == ["research"]:
    try:
        os.nice(10)
    except (AttributeError, OSError):
        pass
    research()

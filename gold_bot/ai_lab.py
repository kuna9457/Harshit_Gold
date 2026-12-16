"""Self-learning research lab: runs without stopping, searches for better GOLDM settings, remembers everything.

    python -m gold_bot.ai_lab            (run until stopped; Ctrl+C or kill the process)

How it works
  * Start points: every saved setting, each evaluated first.
  * Every test: 1 GOLDM lot (10 units, 1 point = Rs 10), Upstox charges with the real GOLDM spread (~22 points),
    4 search folds 2010-13 / 2014-17 / 2018-21 / 2022-24. 2025-today is a HOLDOUT the search never scores on.
  * Score = worst fold ratio (profit per year / max drawdown), needs >= 3 trades a year and trades in every fold.
  * Search: mostly mutations (1-3 random changes) of the current best settings, some fresh random restarts,
    and ideas from the AI model (local Ollama or OpenRouter, via ai_watch.ask) every few minutes in a side thread.
  * Memory: every test is stored (MongoDB ai_lab, plus data/research/ai_lab/runs.csv); a setting is never tested twice.
  * A new leader is checked on the holdout and 2x costs. Only if it also holds up there it becomes a proposal
    (ai_proposals) for the owner. Nothing live is ever changed.
"""
import hashlib
import json
import os
import random
import threading
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import ai_watch as aw
from . import store
from .config import COST_PRESETS, DEFAULT_PARAMS, FACTORS, PARAMS

OUT = store.DATA / "research" / "ai_lab"
SEARCH_FOLDS = [("2010-01-01", "2013-12-31"), ("2014-01-01", "2017-12-31"), ("2018-01-01", "2021-12-31"),
                ("2022-01-01", "2024-12-31")]
HOLDOUT = ("2025-01-01", None)
LOT = 10.0
COSTS = {**COST_PRESETS["MCX gold, Upstox data (INR per 10 g)"], "lot_size": LOT, "spread": 22.0}
CAPITAL = 2_000_000.0
FIXED = dict(lot_units=LOT, fixed_lots=1, use_hmm_gate=False, sizing_mode="risk", deployed_capital=0.0)
SKIP = {"lot_units", "fixed_lots", "deployed_capital", "use_hmm_gate", "vol_source", "fed_series", "cpi_lag_days"}
SKIP |= {k for k in PARAMS if k.startswith(("w_tf_", "inc_tf_", "mtf_", "hmm_", "s15_"))} | {"strategy_mode", "instrument"}
MUTABLE = [k for k, v in PARAMS.items() if k not in SKIP]

STATE = dict(started=None, tests=0, best=None, leaders=[], ideas=0, last_idea="", errors=0)
_seen, _lock = set(), threading.Lock()


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def key(p):
    q = {k: p[k] for k in MUTABLE if k in p}
    return hashlib.md5(json.dumps(q, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- evaluation
def load_data():
    from . import mcx, mcx_live
    g, raw, _ = mcx_live.macro()
    return mcx.daily(g, raw["usdinr"])[["Open", "High", "Low", "Close", "Volume"]], raw


def _stats(eq, tr, s, e):
    x = eq.loc[s:e] if e else eq.loc[s:]
    if len(x) < 60:
        return None
    yrs = max((x.index[-1] - x.index[0]).days / 365.25, 0.25)
    net, dd = float(x.iloc[-1] - x.iloc[0]), float((x - x.cummax()).min())
    t = tr[(tr["entry_date"] >= s) & ((tr["entry_date"] <= e) if e else True)] if len(tr) else tr
    wins = t[t["net_pnl"] > 0]["net_pnl"].sum() if len(t) else 0.0
    loss = -t[t["net_pnl"] < 0]["net_pnl"].sum() if len(t) else 0.0
    return dict(net_yr=net / yrs, dd=dd, ratio=(net / yrs) / max(abs(dd), 10_000.0), trades=len(t),
                pf=wins / loss if loss > 0 else (9.0 if wins > 0 else 0.0))


def evaluate(gold, raw, p, costs=COSTS):
    from . import engine
    res = engine.run_backtest(gold, raw, {**p, **FIXED}, costs, CAPITAL, start="2010-01-01", with_gross=False)
    eq, tr = res["curves"]["Strategy (net of charges)"], res["trades"]
    folds = [_stats(eq, tr, s, e) for s, e in SEARCH_FOLDS]
    hold = _stats(eq, tr, *HOLDOUT)
    ok = [f for f in folds if f]
    yrs = sum((pd.Timestamp(e or eq.index[-1]) - pd.Timestamp(s)).days for s, e in SEARCH_FOLDS) / 365.25
    n_search = sum(f["trades"] for f in ok)
    worst = min(f["ratio"] for f in ok) if len(ok) == len(SEARCH_FOLDS) else -9.0
    valid = len(ok) == len(SEARCH_FOLDS) and all(f["trades"] > 0 for f in ok) and n_search / yrs >= 3
    s_end = eq.loc[:"2024-12-31"]
    return dict(score=worst if valid else -9.0, worst_ratio=worst, valid=valid, trades_yr=n_search / yrs,
                search_net=float(s_end.iloc[-1] - s_end.iloc[0]), search_dd=float((s_end - s_end.cummax()).min()),
                folds=[round(f["ratio"], 3) for f in ok], fold_net=[round(f["net_yr"]) for f in ok],
                hold_net_yr=hold and hold["net_yr"], hold_dd=hold and hold["dd"], hold_ratio=hold and hold["ratio"],
                hold_trades=hold and hold["trades"], worst_trade=float(tr["net_pnl"].min()) if len(tr) else 0.0,
                pf=float(np.mean([f["pf"] for f in ok])) if ok else 0.0)


# ---------------------------------------------------------------- search moves
def _rand_value(k, cur):
    d = PARAMS[k]
    if d["kind"] == "bool":
        return not bool(cur)
    if d["kind"] == "choice":
        opts = [c for c in d["choices"] if c != cur]
        return random.choice(opts) if opts else cur
    lo, hi, step = d["lo"], d["hi"], d["step"] or 1
    if k in ("max_sl_points", "max_tp_points"):
        return random.choice([0.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0, 4000.0, 5000.0, 6000.0])
    if k == "deployed_capital":
        return cur
    if random.random() < 0.7 and cur is not None:  # local step
        v = float(cur) + random.choice([-1, 1]) * step * random.choice([1, 1, 2, 3])
    else:
        v = random.uniform(lo, hi)
    v = min(max(v, lo), hi)
    v = round(round((v - lo) / step) * step + lo, 4)
    return int(v) if d["kind"] == "int" else v


def mutate(p, n=None):
    q = dict(p)
    n = n or random.choice([1, 1, 1, 2, 2, 3])
    factor_keys = [k for k in MUTABLE if any(k == f"{pre}{f}" for pre in ("inc_", "w_", "dir_", "win_") for f in FACTORS)]
    for _ in range(n):
        k = random.choice(factor_keys if random.random() < 0.45 else MUTABLE)
        q[k] = _rand_value(k, q.get(k))
    if not any(q.get(f"inc_{f}") and q.get(f"w_{f}", 0) > 0 for f in FACTORS):
        f = random.choice(list(FACTORS))
        q[f"inc_{f}"], q[f"w_{f}"] = True, max(int(q.get(f"w_{f}", 5)), 3)
    return q


def random_setting():
    q = dict(DEFAULT_PARAMS)
    for f in FACTORS:
        q[f"inc_{f}"] = random.random() < 0.35
        q[f"w_{f}"] = random.randint(2, 10)
        q[f"dir_{f}"] = random.choice([1, -1]) if random.random() < 0.3 else FACTORS[f]["direction"]
    for k in random.sample(MUTABLE, 8):
        q[k] = _rand_value(k, q.get(k))
    return mutate(q, 1)


def crossover(a, b):
    return {k: (a if random.random() < 0.5 else b).get(k, DEFAULT_PARAMS.get(k)) for k in set(a) | set(b)}


# ---------------------------------------------------------------- memory
def _db():
    return getattr(store.store, "db", None)


_buf = []


def remember(row):
    _buf.append(row)
    if len(_buf) >= 50:
        flush()


def flush():
    global _buf
    rows, _buf = _buf, []
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    flat = pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                         for r in rows])
    f = OUT / "runs.csv"
    flat.to_csv(f, mode="a", header=not f.exists(), index=False)
    db = _db()
    if db is not None:
        try:
            from pymongo import InsertOne
            db.ai_lab.bulk_write([InsertOne({"_id": r["key"] + "-" + r["run"], **r}) for r in rows], ordered=False)
        except Exception:
            pass


def load_memory():
    f = OUT / "runs.csv"
    if not f.exists():
        return []
    df = pd.read_csv(f)
    _seen.update(df["key"].astype(str))
    top = df[df["valid"] == True].sort_values("score", ascending=False).head(30)  # noqa: E712
    return [(r["score"], json.loads(r["params"]), r["origin"]) for _, r in top.iterrows()]


# ---------------------------------------------------------------- AI ideas (side thread, never blocks the search)
IDEAS = []


def idea_thread():
    while True:
        try:
            with _lock:
                leaders = [dict(score=round(s, 3), origin=o, params={k: p[k] for k in MUTABLE if p.get(k) != DEFAULT_PARAMS.get(k)})
                           for s, p, o in STATE["leaders"][:5]]
            if leaders:
                spec = {k: dict(kind=v["kind"], lo=v["lo"], hi=v["hi"], choices=v["choices"]) for k, v in PARAMS.items()
                        if k in MUTABLE}
                out, err = aw.ask(
                    "You are researching a daily MCX GOLDM strategy. Below are the current best settings (only the values that "
                    "differ from default) with their score (worst-period ratio of profit per year to max drawdown; higher is "
                    "better). Propose 4 NEW, different experiments a skilled trader would try next to beat them: e.g. other "
                    "factor mixes, opposite factor directions, exit/stop logic, regime use, volume filters, cooldowns. Use only "
                    "parameter keys from 'allowed' and values inside their ranges. Return {\"ideas\": [{\"why\": str, "
                    "\"base\": 0, \"changes\": {key: value}}]} where base is the index of the leader to start from.",
                    dict(leaders=leaders, allowed=spec), deep=False, max_tokens=1200)
                if out:
                    for it in out.get("ideas", [])[:6]:
                        ch = {k: v for k, v in (it.get("changes") or {}).items() if k in MUTABLE}
                        if ch:
                            IDEAS.append((int(it.get("base") or 0), ch, str(it.get("why", ""))[:200]))
                elif err:
                    STATE["last_idea"] = "AI: " + err
        except Exception as e:
            STATE["last_idea"] = f"idea error {type(e).__name__}: {e}"[:200]
        time.sleep(int(os.environ.get("AI_LAB_IDEA_SECONDS") or 600))


def _clean(ch):
    out = {}
    for k, v in ch.items():
        d = PARAMS[k]
        try:
            if d["kind"] == "bool":
                v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "yes", "on")
            elif d["kind"] == "choice":
                v = type(d["choices"][0])(v)
                if v not in d["choices"]:
                    continue
            else:
                v = min(max(float(v), d["lo"]), d["hi"])
                v = int(round(v)) if d["kind"] == "int" else v
        except (TypeError, ValueError):
            continue
        out[k] = v
    return out


# ---------------------------------------------------------------- main loop
def run():
    random.seed()
    OUT.mkdir(parents=True, exist_ok=True)
    gold, raw = load_data()
    STATE["started"] = _now()
    run_id = f"L{_now():%Y%m%d%H%M}"
    leaders = load_memory()
    log = open(OUT / "lab.log", "a", encoding="utf-8")

    def say(*a):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} " + " ".join(str(x) for x in a)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    def test(p, origin, why=""):
        k = key(p)
        if k in _seen:
            return None
        _seen.add(k)
        try:
            r = evaluate(gold, raw, p)
        except Exception as e:
            STATE["errors"] += 1
            r = dict(score=-9.0, valid=False, error=f"{type(e).__name__}: {e}"[:150])
        STATE["tests"] += 1
        if r.get("valid") and (not leaders or r["score"] >= leaders[min(len(leaders), 40) - 1][0]):
            RESULTS[k] = r
            if len(RESULTS) > 400:  # keep memory flat: only results of current leaders
                keep = {key(p) for _, p, _ in leaders}
                for x in [x for x in RESULTS if x not in keep]:
                    RESULTS.pop(x, None)
        row = dict(run=run_id, time=_now(), key=k, origin=origin, why=why, params=p, **r)
        remember(row)
        if r.get("valid"):
            leaders.append((r["score"], p, origin))
            leaders.sort(key=lambda x: -x[0])
            del leaders[40:]
        return r

    # 1. baselines: every saved setting
    base = {}
    for name in store.store.list_named():
        try:
            p = {**DEFAULT_PARAMS, **store.store.load_named(name)["params"]}
        except Exception:
            continue
        r = test(p, f"saved:{name}") or evaluate(gold, raw, p)  # already in memory: still needed as the bar
        base[name] = r
        say(f"baseline {name:32s} score {r.get('score', 'seen'):>8} hold/yr {r.get('hold_net_yr')}")
    flush()
    best_saved = max([r["score"] for r in base.values() if r.get("valid")] or [0.0])
    say(f"best saved setting score {best_saved:.3f}; searching. Holdout {HOLDOUT[0]}+ is never used to choose.")
    threading.Thread(target=idea_thread, daemon=True).start()

    last_report, announced = time.time(), set()
    bar, last_prop = best_saved * 1.15 + 0.03, 0.0  # a proposal must beat the last proposal by 10% and wait an hour
    while True:
        try:
            with _lock:
                STATE["leaders"] = list(leaders)
            u = random.random()
            if IDEAS:
                bi, ch, why = IDEAS.pop(0)
                parent = leaders[min(bi, len(leaders) - 1)][1] if leaders else DEFAULT_PARAMS
                r = test({**parent, **_clean(ch)}, "ai-idea", why)
                STATE["ideas"] += 1
                STATE["last_idea"] = why
            elif u < 0.08 or not leaders:
                test(random_setting(), "random")
            elif u < 0.16 and len(leaders) > 1:
                a, b = random.sample(leaders[:10], 2)
                test(mutate(crossover(a[1], b[1]), 1), "crossover")
            else:
                i = min(int(random.expovariate(0.4)), len(leaders) - 1)  # favour the top, keep exploring
                test(mutate(leaders[i][1]), f"mutate#{i}")

            # a new leader that beats every saved setting: check holdout + 2x costs, then propose
            if leaders and leaders[0][0] > bar and time.time() - last_prop > 3600:
                s, p, origin = leaders[0]
                k = key(p)
                if k not in announced:
                    announced.add(k)
                    stress = evaluate(gold, raw, p, {**COSTS, "spread": 44.0, "slippage_bps": 2.0})
                    r = evaluate(gold, raw, p)
                    ok = (r["hold_ratio"] or 0) >= 0.5 and stress["score"] > 0 and (r["hold_trades"] or 0) >= 4
                    say(f"NEW LEADER score {s:.3f} (saved best {best_saved:.3f}) origin {origin} holdout/yr "
                        f"{r['hold_net_yr']} holdout trades {r['hold_trades']} 2x-cost score {stress['score']:.3f} -> "
                        f"{'PROPOSE' if ok else 'not robust, keep searching'}")
                    if ok:
                        bar, last_prop = s * 1.10, time.time()
                        changes = {k2: v for k2, v in p.items() if k2 in MUTABLE and p.get(k2) != DEFAULT_PARAMS.get(k2)}
                        aw._save("ai_proposals", dict(run=run_id, setting="AI lab", status="proposed", changes=changes,
                                                      current=dict(worst_ratio=best_saved, net_total=None, max_dd=None),
                                                      proposed=dict(worst_ratio=s, net_total=r["search_net"], max_dd=r["search_dd"],
                                                                    holdout_net_yr=r["hold_net_yr"], cost_stress=stress["score"]),
                                                      costs=COSTS, capital=CAPITAL, params={**p, **FIXED}))
            if time.time() - last_report > 1800:
                last_report = time.time()
                flush()
                top = leaders[:3]
                say(f"[{STATE['tests']} tests, {STATE['ideas']} AI ideas, {STATE['errors']} errors] top: " +
                    " | ".join(f"{s:.3f} {o}" for s, _, o in top) + f" | last idea: {STATE['last_idea'][:100]}")
                write_summary(leaders, base)
        except KeyboardInterrupt:
            break
        except Exception:
            STATE["errors"] += 1
            say("loop error", traceback.format_exc()[-300:])
    flush()
    write_summary(leaders, base)


def write_summary(leaders, base):
    rows = []
    for s, p, o in leaders[:25]:
        r = evaluate_cached(p)
        rows.append(dict(score=s, origin=o, **{k: r.get(k) for k in ("worst_ratio", "trades_yr", "search_net", "search_dd",
                                                                        "hold_net_yr", "hold_dd", "hold_trades", "worst_trade",
                                                                        "pf")},
                         changes=json.dumps({k: p[k] for k in MUTABLE if p.get(k) != DEFAULT_PARAMS.get(k)}, default=str)))
    pd.DataFrame(rows).to_csv(OUT / "leaders.csv", index=False)
    pd.DataFrame([dict(setting=n, **{k: v for k, v in r.items() if not isinstance(v, list)}) for n, r in base.items()]) \
        .to_csv(OUT / "baselines.csv", index=False)


RESULTS = {}


def evaluate_cached(p):
    return RESULTS.get(key(p), {})


if __name__ == "__main__":
    run()

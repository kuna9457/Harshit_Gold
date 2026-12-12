"""AI Lab control panel (local PC).   Run:  streamlit run lab_ui.py --server.port 8502

Start / stop Ollama, the AI research lab and the live AI watcher, and see what they are doing.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "data" / "research" / "ai_lab"
LIVE_LOG = ROOT / "data" / "live"
OLLAMA_DIR = Path(os.environ.get("OLLAMA_DIR", r"D:\Ollama"))
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = os.environ.get("AI_LOCAL_MODEL", "qwen3:8b")
C_SCORE = 0.301  # GOLDM C search best, the bar to beat
DETACH = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000) if os.name == "nt" else 0

AI_ENV = dict(AI_PROVIDER="ollama", AI_BASE_URL=OLLAMA_URL, AI_MODEL_FAST=MODEL, AI_MODEL_DEEP=MODEL, AI_LIVE_MINUTES="15",
              AI_CHAMPION="GOLDM C search best", PYTHONUNBUFFERED="1", OLLAMA_MODELS=str(OLLAMA_DIR / "models"))

PARTS = {
    "Ollama (local AI model)": dict(match=lambda c: "ollama" in c and "serve" in c,
                                    cmd=[str(OLLAMA_DIR / "ollama.exe"), "serve"], log=OLLAMA_DIR / "serve.log"),
    "AI research lab": dict(match=lambda c: "gold_bot.ai_lab" in c, cmd=[sys.executable, "-m", "gold_bot.ai_lab"],
                            log=LAB / "stdout.log"),
    "Live AI watcher": dict(match=lambda c: "gold_bot.ai_watch" in c and "loop" in c,
                            cmd=[sys.executable, "-m", "gold_bot.ai_watch", "loop"], log=LIVE_LOG / "ai_local.log"),
}


def procs(match):
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "create_time"]):
        try:
            c = " ".join(p.info["cmdline"] or []).lower()
        except (psutil.Error, TypeError):
            continue
        if c and match(c):
            out.append(p)
    return out


def ollama_ok():
    try:
        r = requests.get(OLLAMA_URL + "/api/tags", timeout=2).json()
        return True, [m["name"] for m in r.get("models", [])]
    except Exception:
        return False, []


def start(name):
    part = PARTS[name]
    if procs(part["match"]):
        return f"{name} is already running"
    if name != "Ollama (local AI model)" and not ollama_ok()[0]:
        start("Ollama (local AI model)")
        for _ in range(20):
            if ollama_ok()[0]:
                break
            time.sleep(1)
    part["log"].parent.mkdir(parents=True, exist_ok=True)
    log = open(part["log"], "a", encoding="utf-8")
    subprocess.Popen(part["cmd"], cwd=str(ROOT), env={**os.environ, **AI_ENV}, stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, creationflags=DETACH, close_fds=True)
    return f"{name} started"


def stop(name):
    ps = procs(PARTS[name]["match"])
    for p in ps:
        for c in p.children(recursive=True):
            c.terminate()
        p.terminate()
    psutil.wait_procs(ps, timeout=10)
    return f"{name} stopped" if ps else f"{name} was not running"


@st.cache_data(ttl=25)
def runs():
    f = LAB / "runs.csv"
    if not f.exists():
        return pd.DataFrame()
    cols = ["time", "origin", "why", "params", "score", "valid", "worst_ratio", "trades_yr", "search_net", "search_dd",
            "hold_net_yr", "hold_dd", "hold_ratio", "hold_trades", "worst_trade", "pf", "folds", "error"]
    d = pd.read_csv(f, usecols=lambda c: c in cols, low_memory=False)
    d["time"] = pd.to_datetime(d["time"], errors="coerce") + pd.Timedelta(hours=5, minutes=30)  # UTC -> IST
    d["valid"] = d["valid"].astype(str) == "True"
    return d


def changes(p):
    from gold_bot.config import DEFAULT_PARAMS
    try:
        p = json.loads(p)
    except Exception:
        return ""
    skip = ("lot_units", "fixed_lots", "use_hmm_gate", "w_tf_", "inc_tf_", "mtf_")
    return ", ".join(f"{k}={v}" for k, v in p.items() if not k.startswith(skip) and DEFAULT_PARAMS.get(k) != v)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="AI Lab", layout="wide")
st.title("AI Lab: control and progress")
msg = st.empty()

st.subheader("Controls")
cols = st.columns(3)
for col, name in zip(cols, PARTS):
    with col:
        ps = procs(PARTS[name]["match"])
        if name.startswith("Ollama"):
            ok, models = ollama_ok()
            state = "🟢 running" if ok else ("🟡 starting" if ps else "🔴 stopped")
            extra = f"models: {', '.join(models) or 'none'}"
        else:
            state = "🟢 running" if ps else "🔴 stopped"
            extra = f"since {pd.Timestamp(ps[0].create_time(), unit='s') + pd.Timedelta(hours=5, minutes=30):%d %b %H:%M} IST" if ps else ""
        st.markdown(f"**{name}**  \n{state}  \n<small>{extra}</small>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("Start", key="s" + name, disabled=bool(ps), width="stretch"):
            msg.info(start(name)); time.sleep(2); st.rerun()
        if b2.button("Stop", key="t" + name, disabled=not ps, width="stretch"):
            msg.info(stop(name)); time.sleep(1); st.rerun()
st.caption("The live watcher only does work while the market is open and a trading session is running. "
           "The lab runs all the time. Both start Ollama by themselves if it is off.")


@st.fragment(run_every=30)
def progress():
    d = runs()
    if d.empty:
        st.info("No lab results yet.")
        return
    v = d[d["valid"]]
    now = pd.Timestamp.now()
    last_hr = d[d["time"] >= now - pd.Timedelta(hours=1)]
    robust = v[(v["hold_ratio"].fillna(0) >= 0.5) & (v["hold_trades"].fillna(0) >= 4)]
    st.subheader("Progress")
    m = st.columns(6)
    m[0].metric("Tests done", f"{len(d):,}")
    m[1].metric("Tests last hour", f"{len(last_hr):,}")
    m[2].metric("AI ideas tested", int((d["origin"] == "ai-idea").sum()))
    m[3].metric("Best score (search years)", f"{v['score'].max():.3f}" if len(v) else "—", f"C = {C_SCORE}")
    m[4].metric("Best that also passes 2025-26", f"{robust['score'].max():.3f}" if len(robust) else "none yet")
    m[5].metric("Last test", f"{d['time'].iloc[-1]:%H:%M:%S}" if pd.notna(d['time'].iloc[-1]) else "—")

    v2 = d.copy()
    v2["best so far"] = v2["score"].where(v2["valid"]).cummax()
    v2["best robust so far"] = v2["score"].where(v2["valid"] & (v2["hold_ratio"].fillna(0) >= 0.5)
                                                 & (v2["hold_trades"].fillna(0) >= 4)).cummax()
    st.line_chart(v2.reset_index()[["index", "best so far", "best robust so far"]].set_index("index").iloc[::max(len(v2) // 500, 1)],
                  height=220)
    st.caption("Score = worst of 4 periods (2010-13, 14-17, 18-21, 22-24) of profit per year / max drawdown, 1 GOLDM lot. "
               "'Robust' = also profitable in the hidden 2025-26 data (ratio >= 0.5, >= 4 trades).")

    t1, t2, t3, t4 = st.tabs(["Best robust settings", "Decisions log", "AI ideas", "Proposals & live notes"])
    with t1:
        top = robust.sort_values("score", ascending=False).head(15).copy()
        if top.empty:
            st.write("No setting has passed the 2025-26 check yet.")
        else:
            top["changes vs default"] = top["params"].map(changes)
            st.dataframe(top[["score", "trades_yr", "search_net", "search_dd", "hold_net_yr", "hold_dd", "hold_trades", "worst_trade",
                              "pf", "origin", "changes vs default"]].round(3), width="stretch", hide_index=True)
    with t2:
        f = LAB / "lab.log"
        lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:][::-1] if f.exists() else []
        keep = [x for x in lines if any(w in x for w in ("LEADER", "tests,", "best saved", "error"))][:60]
        st.code("\n".join(keep) or "nothing yet", language=None)
    with t3:
        ai = d[d["origin"] == "ai-idea"].tail(40).iloc[::-1]
        st.dataframe(ai[["time", "why", "score", "valid", "hold_net_yr", "hold_trades"]].round(3), width="stretch",
                     hide_index=True)
    with t4:
        try:
            from gold_bot import ai_watch as aw
            pr = aw.read("ai_proposals", 10)
            st.write("**Proposals**")
            st.dataframe(pd.DataFrame([dict(time=x.get("time"), setting=x.get("setting"), status=x.get("status"),
                                            changes=json.dumps(x.get("changes"), default=str)[:300]) for x in pr]),
                         width="stretch", hide_index=True)
            obs = aw.read("ai_observations", 10)
            st.write("**Live watcher notes**")
            for o in obs:
                st.markdown(f"`{o.get('time')}` **{o.get('status')}** {o.get('summary')}")
        except Exception as e:
            st.write(f"MongoDB not reachable: {e}")


progress()

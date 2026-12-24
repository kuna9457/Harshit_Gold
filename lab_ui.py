"""AI Lab control panel (local PC).   Run:  streamlit run lab_ui.py --server.port 8502

Start / stop Ollama, the AI research lab, the live AI watcher and the practice trader, and see what they are doing.
"""
import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from gold_bot import practice_learn, practice_live  # noqa: E402
from gold_bot.ai_control import LAB, OLLAMA, PARTS, ollama_ok, procs, start, stop  # noqa: E402

C_SCORE = 0.301  # GOLDM C search best, the bar to beat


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
cols = st.columns(len(PARTS))
for col, name in zip(cols, PARTS):
    with col:
        ps = procs(PARTS[name]["match"])
        if name == OLLAMA:
            ok, models = ollama_ok()
            state = "🟢 running" if ok else ("🟡 starting" if ps else "🔴 stopped")
            extra = f"models: {', '.join(models) or 'none'}"
        else:
            state = "🟢 running" if ps else "🔴 stopped"
            extra = f"since {pd.Timestamp(ps[0].create_time(), unit='s') + pd.Timedelta(hours=5, minutes=30):%d %b %H:%M} IST" if ps else ""
        st.markdown(f"**{name}**  \n{state}  \n<small>{extra}</small>", unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("Start", key="s" + name, disabled=bool(ps), width="stretch"):
            msg.info(start(name, by_owner=True)); time.sleep(2); st.rerun()
        if b2.button("Stop", key="t" + name, disabled=not ps, width="stretch"):
            msg.info(stop(name, by_owner=True)); time.sleep(1); st.rerun()
st.caption("A watchdog checks every 5 minutes: it restarts anything you switched ON that has stopped, and frees memory when RAM runs low. Stop here = it stays stopped. The live watcher only does work while the market is open and a trading session is running. "
           "The lab runs all the time. Both start Ollama by themselves if it is off.")


@st.fragment(run_every=30)
def practice():
    st.subheader("Practice trading (paper, 15 minute, 1 GOLDM lot)")
    stat = practice_live.status()
    if stat:
        st.caption(f"Last update {stat['at'][:19]} IST · market {'open' if stat['market_open'] else 'closed'}"
                   + (f" · price {stat['price']:,.0f}" if stat.get("price") else "")
                   + (f" · ⚠️ {stat['error']}" if stat.get("error") else ""))
    state = practice_live._read_json(practice_live.DIR / "state.json", {})
    trades = practice_live.read_diary("trade")
    today = str(practice_live.now_ist().date())
    rows = []
    for name in practice_live.variants():
        mine = [t for t in trades if t["variant"] == name]
        pos = (state.get(name) or {}).get("position")
        rows.append({"Version": name, "Open now": f"{'long' if pos['side'] > 0 else 'short'} from {pos['entry']:,.0f}" if pos else "none",
                     "Trades today": sum(t["time"][:10] == today for t in mine),
                     "Net today": round(sum(t["net"] for t in mine if t["time"][:10] == today)),
                     "All trades": len(mine), "Net all": round(sum(t["net"] for t in mine))})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    a, b, c = st.tabs(["Trades", "Suggestions", "Daily note"])
    with a:
        if trades:
            d = pd.DataFrame(trades[-50:][::-1])
            st.dataframe(d[["variant", "time", "exit_time", "direction", "reason", "net", "session", "volatility", "trend"]],
                         width="stretch", hide_index=True)
        else:
            st.write("No practice trades yet.")
    with b:
        if st.button("Look for lessons now"):
            practice_learn.learn()
        found = practice_learn.suggestions()
        if not found:
            st.write("Nothing that helps in both the older and the newer data.")
        for i, s in enumerate(found):
            st.markdown(f"**{s['variant']}: skip {s['rule']}** · older data Rs {s['gain_old']:+,}, newer Rs {s['gain_new']:+,}, "
                        f"{s['per_day']} trades a day · live: {s['live_losses']} of {s['live_trades']} such trades lost")
            if st.button("Accept: run it beside the original", key=f"acc{i}"):
                practice_learn.accept(s)
                st.rerun()
    with c:
        if st.button("Write today's note now"):
            practice_learn.daily_note()
        notes = sorted((practice_live.DIR / "notes").glob("*.md"), reverse=True)
        st.markdown(notes[0].read_text(encoding="utf-8") if notes else "No note yet. One is written at 23:30 on trading days.")


practice()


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

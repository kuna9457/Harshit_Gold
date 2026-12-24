"""Start / stop / find the local AI processes (Ollama, research lab, live watcher). Used by lab_ui.py and ai_guard.py.

A flag file per part (data/research/ai_lab/flags) records that the owner switched it ON; the watchdog only restarts
parts whose flag is set, so a Stop is always respected.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "research" / "ai_lab"
FLAGS = LAB / "flags"
OLLAMA_DIR = Path(os.environ.get("OLLAMA_DIR", r"D:\Ollama"))
OLLAMA_URL = "http://127.0.0.1:11434"
MODEL = os.environ.get("AI_LOCAL_MODEL", "qwen3:8b")
DETACH = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000) if os.name == "nt" else 0

AI_ENV = dict(AI_PROVIDER="ollama", AI_BASE_URL=OLLAMA_URL, AI_MODEL_FAST=MODEL, AI_MODEL_DEEP=MODEL, AI_LIVE_MINUTES="15",
              AI_CHAMPION="GOLDM C search best", AI_NIGHT_RESEARCH="0", AI_KEEP_ALIVE="1m", AI_LAB_IDEA_SECONDS="600",
              PYTHONUNBUFFERED="1", OLLAMA_MODELS=str(OLLAMA_DIR / "models"), OLLAMA_KEEP_ALIVE="1m")

OLLAMA = "Ollama (local AI model)"
PRACTICE = "Practice trader"  # paper only, needs no AI model
PARTS = {
    OLLAMA: dict(match=lambda c: "ollama" in c and c.rstrip().endswith("serve"),
                 cmd=[str(OLLAMA_DIR / "ollama.exe"), "serve"], log=OLLAMA_DIR / "serve.log"),
    "AI research lab": dict(match=lambda c: "gold_bot.ai_lab" in c, cmd=[sys.executable, "-m", "gold_bot.ai_lab"],
                            log=LAB / "stdout.log"),
    "Live AI watcher": dict(match=lambda c: "gold_bot.ai_watch" in c and c.rstrip().endswith("loop"),
                            cmd=[sys.executable, "-m", "gold_bot.ai_watch", "loop"], log=ROOT / "data" / "live" / "ai_local.log"),
    PRACTICE: dict(match=lambda c: "gold_bot.practice_live" in c, cmd=[sys.executable, "-m", "gold_bot.practice_live"],
                   log=ROOT / "data" / "research" / "practice" / "stdout.log"),
}


TASK = "GoldBot AI Guard"


def watchdog(on):
    """The 5-minute memory / restart check (Windows Task Scheduler) only runs while something is switched ON."""
    if os.name != "nt":
        return True
    if on:
        pyw = Path(sys.executable).with_name("pythonw.exe")  # pythonw: no console window flashing every 5 minutes
        args = ["/Create", "/F", "/SC", "MINUTE", "/MO", "5", "/TN", TASK, "/TR", f'"{pyw}" "{ROOT / "ai_guard_run.pyw"}"']
    else:
        args = ["/Change", "/TN", TASK, "/DISABLE"]
    return subprocess.run(["schtasks", *args], capture_output=True, creationflags=0x08000000).returncode == 0


def any_on():
    return any(flag(n).exists() for n in PARTS)


def flag(name):
    return FLAGS / (name.split(" (")[0].replace(" ", "_").lower() + ".on")


def procs(match):
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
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


def start(name, by_owner=False):
    part = PARTS[name]
    if by_owner:
        FLAGS.mkdir(parents=True, exist_ok=True)
        flag(name).touch()
        watchdog(True)
    if procs(part["match"]):
        return f"{name} is already running"
    if name not in (OLLAMA, PRACTICE) and not ollama_ok()[0]:
        if not procs(PARTS[OLLAMA]["match"]):
            start(OLLAMA)
        for _ in range(20):
            if ollama_ok()[0]:
                break
            time.sleep(1)
    part["log"].parent.mkdir(parents=True, exist_ok=True)
    log = open(part["log"], "a", encoding="utf-8")
    subprocess.Popen(part["cmd"], cwd=str(ROOT), env={**os.environ, **AI_ENV}, stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, creationflags=DETACH, close_fds=True)
    return f"{name} started"


def stop(name, by_owner=False):
    if by_owner:
        flag(name).unlink(missing_ok=True)
        if not any_on():
            watchdog(False)
    ps = procs(PARTS[name]["match"])
    for p in ps:
        try:
            for c in p.children(recursive=True):
                c.terminate()
            p.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(ps, timeout=10)
    return f"{name} stopped" if ps else f"{name} was not running"

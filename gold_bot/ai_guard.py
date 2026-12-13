"""Watchdog for the local AI lab. Windows Task Scheduler runs it every 5 minutes:  python -m gold_bot.ai_guard

  * Keeps the parts you switched ON running (flag files in data/research/ai_lab/flags, set by Start / cleared by Stop
    in lab_ui.py). A part you stopped is never restarted.
  * Low memory: first unloads the AI model from RAM (it reloads by itself when needed); if memory is still short,
    restarts the lab (it resumes from its memory file, nothing is lost). Kills duplicate copies.
  * Writes what it did to data/research/ai_lab/guard.log.
"""
import os
import time
from datetime import datetime

import psutil
import requests

from . import ai_control as ui

LOG = ui.LAB / "guard.log"
LOW_GB = float(os.environ.get("AI_GUARD_LOW_GB") or 1.0)
LAB_MAX_GB = float(os.environ.get("AI_GUARD_LAB_MAX_GB") or 3.0)


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def free_gb():
    return psutil.virtual_memory().available / 1e9


def unload_model():
    try:
        requests.post(ui.OLLAMA_URL + "/api/generate", json=dict(model=ui.MODEL, keep_alive=0), timeout=20)
        return True
    except requests.RequestException:
        return False


def main():
    if not ui.any_on():  # nothing is switched on: do nothing and switch this check off
        ui.watchdog(False)
        return
    for name, part in ui.PARTS.items():
        ps = ui.procs(part["match"])
        if len(ps) > 1 and name != ui.OLLAMA:  # duplicates: keep the oldest
            for p in sorted(ps, key=lambda p: p.create_time())[1:]:
                p.terminate()
            log(f"{name}: killed {len(ps) - 1} duplicate(s)")

    if free_gb() < LOW_GB:
        if unload_model():
            time.sleep(5)
            log(f"low memory: unloaded the AI model, free now {free_gb():.1f} GB")
        lab = ui.procs(ui.PARTS["AI research lab"]["match"])
        if free_gb() < LOW_GB and lab and lab[0].memory_info().rss / 1e9 > 0.5:
            ui.stop("AI research lab")
            log(f"low memory ({free_gb():.1f} GB free): restarted the lab")
    for p in ui.procs(ui.PARTS["AI research lab"]["match"]):
        if p.memory_info().rss / 1e9 > LAB_MAX_GB:
            ui.stop("AI research lab")
            log(f"lab used {p.memory_info().rss / 1e9:.1f} GB: restarted it")

    for name in ui.PARTS:
        if ui.flag(name).exists() and not ui.procs(ui.PARTS[name]["match"]):
            if free_gb() < LOW_GB * 0.5 and name != ui.OLLAMA:
                log(f"{name}: should run but only {free_gb():.1f} GB free, waiting")
                continue
            log(f"{name}: was not running, {ui.start(name)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"guard error {type(e).__name__}: {e}")

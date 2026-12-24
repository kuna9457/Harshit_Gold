"""Learning from the practice diary, and the daily note.

    python -m gold_bot.practice_learn          # look for lessons and write today's note

A lesson is "skip signals when <condition>". It is suggested only if it helps on the older 65% of the bars AND on the
newer 35% it was not chosen from. Nothing is applied by itself: accepting one adds a NEW version that runs beside the
original on paper, so the two can be compared live.
"""
from collections import defaultdict

import pandas as pd

from . import practice as pr, practice_live as live

CONDITIONS = dict(session=("morning", "afternoon", "evening", "night"), volatility=("quiet", "normal", "wild"),
                  trend=("with", "against"), direction=("long", "short"))
MIN_REMOVED = 20  # a rule must be based on at least this many trades


def _parts(tr, cut):
    return tr[tr["time"] < cut]["net"].sum(), tr[tr["time"] >= cut]["net"].sum()


def find_lessons(bars, p):
    """Rules that improve BOTH periods for one version, best first."""
    f = pr.features(bars)
    cut = bars.index[int(len(bars) * 0.65)]
    base = pr.backtest(bars, p, f)
    if base.empty:
        return []
    b_old, b_new = _parts(base, cut)
    out = []
    for key, values in CONDITIONS.items():
        for v in values:
            rule = f"{key}={v}"
            if rule in (p.get("skip") or []):
                continue
            removed = base[base[key] == v]
            if len(removed) < MIN_REMOVED:
                continue
            tr = pr.backtest(bars, {**p, "skip": [*(p.get("skip") or []), rule]}, f)
            old, new = _parts(tr, cut)
            if old > b_old and new > b_new:
                days = bars.index.normalize().nunique()
                out.append(dict(rule=rule, gain_old=round(old - b_old), gain_new=round(new - b_new),
                                trades_before=len(base), trades_after=len(tr), per_day=round(len(tr) / days, 2),
                                net_before=round(b_old + b_new), net_after=round(old + new)))
    return sorted(out, key=lambda x: min(x["gain_old"], x["gain_new"]), reverse=True)


def live_losses(name):
    """{condition: (losing trades, all trades)} from the live diary."""
    n = defaultdict(lambda: [0, 0])
    for t in live.read_diary("trade"):
        if t["variant"] != name:
            continue
        for key in CONDITIONS:
            c = n[f"{key}={t.get(key)}"]
            c[0] += t["net"] < 0
            c[1] += 1
    return {k: tuple(v) for k, v in n.items()}


def learn():
    """Suggestions for every version; saved for the control panel."""
    bars = live.all_bars()
    out = []
    for name, p in live.variants().items():
        losses = live_losses(name)
        for x in find_lessons(bars, p)[:2]:
            lost, total = losses.get(x["rule"], (0, 0))
            out.append(dict(variant=name, **x, live_losses=lost, live_trades=total,
                            new_name=f"{name} + skip {x['rule']}"))
    live._write_json(live.DIR / "suggestions.json", out)
    return out


def suggestions():
    have = set(live.variants())
    return [s for s in live._read_json(live.DIR / "suggestions.json", []) if s["new_name"] not in have]


def accept(s):
    base = live.variants()[s["variant"]]
    keep = {k: v for k, v in base.items() if pr.BASE.get(k) != v}
    keep["skip"] = [*(base.get("skip") or []), s["rule"]]
    live.add_variant(s["new_name"], keep)
    live.diary(kind="accepted", time=str(live.now_ist()), variant=s["new_name"], rule=s["rule"])


def blocked_outcomes(day, bars):
    """What the signals that were NOT taken on `day` would have made."""
    f = pr.features(bars)
    pos = {t: i for i, t in enumerate(f.index)}
    rows = defaultdict(lambda: [0, 0.0])
    settings = live.variants()
    for s in live.read_diary("signal"):
        t = pd.Timestamp(s["time"])
        if s["taken"] or str(t.date()) != day or t not in pos or s["variant"] not in settings:
            continue
        out = pr.walk(f, pos[t], s["side"], settings[s["variant"]])
        if out:
            r = rows[(s["variant"], s["blocked"])]
            r[0] += 1
            r[1] += pr.net_pnl(s["side"], out[1], out[2])
    return rows


def _main_session():
    """Lines about the main (daily) strategy's session, read only."""
    try:
        from . import mcx_live
        sess = mcx_live.get()
        if not sess:
            return ["No session is running."]
        st = sess.get("live") or {}
        pos = st.get("position")
        lines = [f"Setting: {sess.get('strategy')} ({sess.get('underlying')}). Open position: "
                 + (f"{pos['side']} from {pos['entry_price']:,.0f}" if pos else "none")]
        lines.append(f"Closed trades: {len(st.get('trades', []))}, net Rs "
                     f"{sum(t['net_pnl'] for t in st.get('trades', [])):,.0f}")
        return lines
    except Exception as e:
        return [f"Could not be read: {type(e).__name__}"]


def daily_note(day=None):
    day = day or str(live.now_ist().date())
    bars = live.all_bars()
    trades = live.read_diary("trade")
    L = [f"# Gold bot daily note, {day}", "", "## Practice versions (paper, 1 GOLDM lot, after charges and spread)",
         "", "| Version | Trades today | Net today | All live trades | Net all | Win % |", "|---|---|---|---|---|---|"]
    for name in live.variants():
        mine = [t for t in trades if t["variant"] == name]
        today = [t for t in mine if t["time"][:10] == day]
        win = 100 * sum(t["net"] > 0 for t in mine) / len(mine) if mine else 0
        L.append(f"| {name} | {len(today)} | {sum(t['net'] for t in today):,.0f} | {len(mine)} | "
                 f"{sum(t['net'] for t in mine):,.0f} | {win:.0f} |")
    L += ["", "## Trades today"]
    todays = [t for t in trades if t["time"][:10] == day]
    L += [f"- {t['variant']}: {t['direction']} {t['time'][11:16]} to {t['exit_time'][11:16]}, {t['reason']}, "
          f"Rs {t['net']:,.0f} ({t['session']}, {t['volatility']} volatility, {t['trend']} the trend)" for t in todays] or ["- none"]
    L += ["", "## Signals not taken, and what they would have made"]
    b = blocked_outcomes(day, bars)
    L += [f"- {v}: {n} blocked ({why}), would have made Rs {net:,.0f}" for (v, why), (n, net) in sorted(b.items())] or ["- none"]
    L += ["", "## Suggestions (accept or ignore in the control panel)"]
    L += [f"- **{s['variant']}: skip {s['rule']}.** On past data: Rs {s['gain_old']:+,} on the older part, Rs {s['gain_new']:+,} "
          f"on the newer part; {s['per_day']} trades a day. Live so far: {s['live_losses']} of {s['live_trades']} such trades lost."
          for s in suggestions()] or ["- nothing that helps in both periods"]
    L += ["", "## Main strategy (your daily setting)"] + [f"- {x}" for x in _main_session()]
    L += ["", "A few trades, or a few weeks, prove very little. Treat suggestions as ideas to watch."]
    f = live.DIR / "notes" / f"{day}.md"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(L) + "\n", encoding="utf-8")
    return f


if __name__ == "__main__":
    for s in learn():
        print(s)
    print(daily_note())

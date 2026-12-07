"""Macro view for the web app: inputs and factors by category, Pearson correlation with gold, and an
information-only macro pressure panel (rolling r, z-score, beta, joint regression, R2, divergence).

Nothing here feeds the trading engine: entries and exits still use the fixed factor weights.
"""
import numpy as np
import pandas as pd

from . import data, features
from .config import CATEGORY_ORDER, DATA_INPUTS, FACTORS

WINDOW = 60  # trading days behind every rolling r, z-score and beta in the pressure panel
# factor: (label, base weight % for MCX gold, for XAUUSD, how its daily move is measured)
PRESSURE = {
    "real_yield": ("US 10Y real yield", 35, 40, "bp"),
    "dxy": ("US Dollar Index (DXY)", 30, 35, "%"),
    "silver": ("Silver (SI=F)", 15, 15, "%"),
    "sp500": ("S&P 500", 10, 10, "%"),
    "usdinr": ("USD/INR", 10, 0, "%"),
}
EXTRA = {"silver": "SI=F", "sp500": "^GSPC"}  # used by the pressure panel only, not strategy factors


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def _series(raw, key, p):
    """One input as a plottable series, with its unit."""
    s = raw[key]
    if key == "gold":
        return s["Close"], "gold close"
    if isinstance(s, pd.DataFrame):
        return features._flow(s, key, int(p["flow_window"])), f"net money flow over {p['flow_window']} days (-1 to +1)"
    unit = ("index level" if key in ("dxy", "cpi") else "INR per USD" if key == "usdinr"
            else "shares traded" if key == "gld_volume" else "percent")
    return s, unit


def inputs_table(raw, status):
    out = []
    for key, d in DATA_INPUTS.items():
        s = raw.get(key)
        has = s is not None and len(s) > 0
        out.append(dict(key=key, category=d["category"], label=d["label"], source=d["source"], changes=d["native"],
                        delay="CPI lag setting" if d["lag_days"] is None else f"{d['lag_days']} day",
                        first=s.index[0] if has else None, latest=s.index[-1] if has else None,
                        value=_num(s.iloc[-1]) if has and not isinstance(s, pd.DataFrame) else None,
                        proxy=d["proxy"], status=status.get(key, "not loaded"), note=d["note"]))
    return out


def factor_table(gold, raw, p):
    """Every strategy factor with its weight in these settings and its reading on the last day."""
    f = features.build_features(gold, raw, p)
    total = sum(features.weight(p, k) for k in FACTORS) or 1
    last = f.iloc[-1]
    rows = []
    for key, spec in FACTORS.items():
        sig = f[f"sig_{key}"]
        share = features.weight(p, key) / total
        rows.append(dict(key=key, category=spec["category"], label=spec["label"], included=bool(p[f"inc_{key}"]),
                         weight=p[f"w_{key}"], share=share * 100, direction=p[f"dir_{key}"], lookback=p[f"win_{key}"],
                         logic=spec["logic"], usable_from=sig.first_valid_index(), raw=_num(last[f"raw_{key}"]),
                         z=_num(last[f"z_{key}"]), signal=_num(last[f"sig_{key}"])))
    return rows, f.index[-1], _num(last["score"])


def _changes(x, key, horizon):
    x = x.diff(horizon) if key in features.RATE_LIKE else x.pct_change(horizon, fill_method=None)
    return x.replace([np.inf, -np.inf], np.nan)


def correlation(gold, raw, p, start, end, basis, horizon, window):
    """Pearson r of every factor with gold over the period, and the same r rolling through time."""
    table = features.correlation_table(gold, raw, p, start, end, basis, horizon)
    rows = []
    for r in table.to_dict("records"):
        k, v = r["key"], _num(r["r"])
        sug = None if v is None else (1 if v >= 0 else -1)
        rows.append(dict(key=k, label=FACTORS[k]["label"], category=FACTORS[k]["category"], r=v, n=r["n"],
                         strength=features.strength(r["r"]), suggested=sug, current=p[f"dir_{k}"],
                         included=bool(p[f"inc_{k}"])))
    inp = features.factor_inputs(raw, gold.index, p)
    close = gold["Close"]
    g = close if basis == "level" else close.pct_change(horizon)
    roll = {}
    for row in rows:
        k = row["key"]
        x = inp[k] if basis == "level" else _changes(inp[k], k, horizon)
        roll[k] = g.rolling(window).corr(x).replace([np.inf, -np.inf], np.nan).clip(-1, 1)
    roll = pd.DataFrame(roll)
    if len(roll):
        roll = roll.loc[str(start):str(end)].resample("W").last().dropna(how="all")
    return rows, [dict(t=t, **{k: _num(v) for k, v in r.items()}) for t, r in roll.iterrows()]


def extra_series(refresh=False):
    out, errors = {}, {}
    for key, symbol in EXTRA.items():
        try:
            out[key] = data.yahoo(symbol, refresh)["Close"]
        except Exception as e:
            errors[key] = f"{type(e).__name__}: {e}"[:150]
    return out, errors


def _band(score):
    return ("Strong tailwind" if score >= 40 else "Mild tailwind" if score > 20 else "Mixed / noise" if score >= -20
            else "Mild headwind" if score > -40 else "Strong headwind")


def pressure(gold, raw, p, extra, market, window=WINDOW, history=250):
    """Macro score = sum(weight x rolling r x z of the day's move) x 50, on -100..+100, plus single and joint betas.
    Measured on gold's last finished day. Every input is read as the latest value published by then (a slow input such as
    the real yield, the Fed rate or a weekly / monthly release is carried forward until its next release), so one late
    input never holds the whole panel back. A carried input has a move of 0 for the days it did not update."""
    idx = gold.index
    inp = features.factor_inputs(raw, idx, p)
    src = {"real_yield": raw.get("real_yield"), "dxy": raw.get("dxy"), "usdinr": raw.get("usdinr"), **extra}
    moves, ends = {}, {}
    for k, (_, w_mcx, w_usd, unit) in PRESSURE.items():
        if (w_mcx if market == "MCX" else w_usd) == 0 or src.get(k) is None or not len(src[k]):
            continue
        x = inp[k] if k in inp else features.align(src[k], idx)
        moves[k] = x.diff() * 100 if unit == "bp" else x.pct_change(fill_method=None) * 100
        ends[k] = src[k].index[-1]
    if not moves:
        return None
    as_of = idx[-1]
    d = pd.DataFrame({"gold": gold["Close"].pct_change() * 100, **moves}).replace([np.inf, -np.inf], np.nan)
    d = d.loc[:as_of].dropna()
    if len(d) < window * 2:
        return None
    keys = list(moves)
    weights = pd.Series({k: PRESSURE[k][1 if market == "MCX" else 2] for k in keys}, dtype=float)
    weights /= weights.sum()
    roll = d.rolling(window)
    r = pd.DataFrame({k: d["gold"].rolling(window).corr(d[k]) for k in keys}).clip(-1, 1)
    z = ((d[keys] - roll.mean()[keys]) / roll.std()[keys].replace(0, np.nan)).clip(-2, 2)
    parts = r * z * weights * 50
    score = parts.sum(axis=1, min_count=1).dropna()
    last, W = d.iloc[-1], d.tail(window)

    def fit(block):
        a = np.column_stack([np.ones(len(block)), block[keys].values])
        return np.linalg.lstsq(a, block["gold"].values, rcond=None)[0]

    b = fit(W)
    resid = W["gold"].values - np.column_stack([np.ones(len(W)), W[keys].values]) @ b
    tss = float(((W["gold"] - W["gold"].mean()) ** 2).sum())
    r2 = 1 - float((resid ** 2).sum()) / tss if tss > 0 else np.nan
    # today's expected move uses a fit that ends yesterday, so gold's own move today cannot shape its forecast
    prior = fit(d.iloc[-window - 1:-1])
    expected = float(prior[0] + prior[1:] @ last[keys].values)
    # Past days, same method: each day's expected move comes from a fit that ends the day before.
    cmp_rows, X, Y = [], d[keys].to_numpy(float), d["gold"].to_numpy(float)
    for i in range(max(window, len(d) - history), len(d)):
        a = np.column_stack([np.ones(window), X[i - window:i]])
        coef = np.linalg.lstsq(a, Y[i - window:i], rcond=None)[0]
        cmp_rows.append((d.index[i], float(coef[0] + coef[1:] @ X[i]), float(Y[i])))
    cmp = pd.DataFrame(cmp_rows, columns=["t", "expected", "actual"])
    big = cmp[cmp["expected"].abs() >= 0.2]  # days where macro had a view
    cmp_stats = dict(
        corr=_num(cmp["expected"].corr(cmp["actual"])) if len(cmp) > 3 else None,
        hit=_num((np.sign(big["expected"]) == np.sign(big["actual"])).mean() * 100) if len(big) else None,
        days=int(len(cmp)), view_days=int(len(big)))
    rows = []
    for i, k in enumerate(keys):
        beta = r[k].iloc[-1] * W["gold"].std() / W[k].std() if W[k].std() > 0 else np.nan
        carried = max((as_of - ends[k]).days, 0)  # days since this input last published a value
        rows.append(dict(key=k, label=PRESSURE[k][0], unit=PRESSURE[k][3], weight=weights[k] * 100,
                         data_date=min(ends[k], as_of), carried_days=carried,
                         r=_num(r[k].iloc[-1]), move=_num(last[k]), z=_num(z[k].iloc[-1]), part=_num(parts[k].iloc[-1]),
                         beta=_num(beta), expected=_num(beta * last[k]), joint=_num(b[i + 1])))
    actual = float(last["gold"])
    note = None
    if abs(expected) >= 0.5 and actual * np.sign(expected) <= 0.1:
        note = ("Gold held up although macro pointed down: read the PDF way, hidden buying." if expected < 0 else
                "Gold failed to rise although macro pointed up: read the PDF way, tired buying.")
    total = _num(score.iloc[-1]) if len(score) else None
    return dict(as_of=d.index[-1], window=window, score=total, band=None if total is None else _band(total), rows=rows,
                r2=_num(r2), expected=_num(expected), actual=_num(actual), divergence=note,
                latest={k: v for k, v in ends.items()},
                compare=[dict(t=t, expected=_num(e), actual=_num(a)) for t, e, a in cmp_rows], compare_stats=cmp_stats,
                history=[dict(t=t, v=_num(v)) for t, v in score.tail(history).items()])


def input_history(gold, raw, p, key, start):
    if key == "gold":
        s, unit = gold["Close"], "gold close"
    else:
        s, unit = _series(raw, key, p)
    s = s.dropna().loc[str(start):]
    if len(s) > 800:
        s = s.resample("W").last().dropna()
    return dict(key=key, unit=unit, points=[dict(t=t, v=_num(v)) for t, v in s.items()])

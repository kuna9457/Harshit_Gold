"""Macro view for the web app: inputs and factors by category, Pearson correlation with gold, and an
information-only macro pressure panel (rolling r, z-score, beta, joint regression, R2, divergence).

Nothing here feeds the trading engine: entries and exits still use the fixed factor weights.
"""
import numpy as np
import pandas as pd

from . import data, features
from .config import CATEGORY_ORDER, DATA_INPUTS, FACTORS

WINDOW = 60  # trading days behind every rolling r, z-score and beta in the pressure panel
# factor: (label, how its daily move is measured). Every strategy factor, then two market inputs outside the strategy.
PRESSURE = {
    "tech": ("Technical (ATR + volume + z-score)", "pts"),
    "real_yield": ("US 10Y real yield", "bp"),
    "fed": ("Fed / repo rate", "bp"),
    "dxy": ("US Dollar Index (DXY)", "%"),
    "usdinr": ("USD/INR", "%"),
    "cpi": ("US CPI inflation", "bp"),
    "bond_flow": ("US bond flow", "pts"),
    "gold_etf": ("Gold ETF flow (GLD)", "pts"),
    "momentum": ("Price trend (1/3/12 month)", "pts"),
    "cftc": ("CFTC hedge fund positioning", "pts"),
    "gvz": ("Gold volatility index (GVZ)", "%"),
    "silver": ("Silver (SI=F)", "%"),
    "sp500": ("S&P 500", "%"),
}
EXTRA = {"silver": "SI=F", "sp500": "^GSPC"}  # used by the pressure panel only, not strategy factors
EXTRA_WEIGHT = 5  # score weight (0-10) of an input that has no strategy weight
OWN_PRICE = ("tech", "gold_etf", "momentum")  # built from gold's own price: read one day late, or gold would be explaining itself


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


def _walk(d, keys, window, history):
    """Expected gold move on each recent day from a regression fitted on the `window` days before it."""
    X, Y = d[keys].to_numpy(float), d["gold"].to_numpy(float)
    out = []
    for i in range(max(window, len(d) - history), len(d)):
        a = np.column_stack([np.ones(window), X[i - window:i]])
        coef = np.linalg.lstsq(a, Y[i - window:i], rcond=None)[0]
        out.append((d.index[i], float(coef[0] + coef[1:] @ X[i]), float(Y[i])))
    return pd.DataFrame(out, columns=["t", "expected", "actual"])


def _stats(cmp):
    big = cmp[cmp["expected"].abs() >= 0.2]  # days where macro had a view
    return dict(corr=_num(cmp["expected"].corr(cmp["actual"])) if len(cmp) > 3 else None,
                hit=_num((np.sign(big["expected"]) == np.sign(big["actual"])).mean() * 100) if len(big) else None,
                days=int(len(cmp)), view_days=int(len(big)))


def _inputs_for_pressure(gold, raw, p, extra, market):
    """Daily move of every available factor on the gold calendar, and the last date each one published."""
    idx = gold.index
    inp = features.factor_inputs(raw, idx, p)
    fed = p["fed_series"] if p["fed_series"] in raw else "effr"
    moves, ends = {}, {}
    feat = None
    for k, (_, unit) in PRESSURE.items():
        if k == "usdinr" and market != "MCX":
            continue
        if k in ("tech", "momentum"):
            feat = features.build_features(gold, raw, p) if feat is None else feat
            x, end = feat[f"sig_{k}"], idx[-1]
        elif k in EXTRA:
            if extra.get(k) is None or not len(extra[k]):
                continue
            x, end = features.align(extra[k], idx), extra[k].index[-1]
        else:
            src = raw.get(fed if k == "fed" else k)
            if k not in inp or src is None or not len(src):
                continue
            x, end = inp[k], src.index[-1]
            if k == "cpi":  # dated by month: show the day it became usable
                end = end + pd.Timedelta(days=int(p["cpi_lag_days"]))
        if unit == "bp":
            m = x.diff() * 100
        elif unit == "%":
            m = x.pct_change(fill_method=None) * 100
        else:  # signals and flows run -1..+1: the technical factor is read as a level, flows as their change
            m = (x if k in ("tech", "momentum") else x.diff()) * 100
        if k in OWN_PRICE:
            m = m.shift(1)
            end = min(end, idx[-2])
        moves[k], ends[k] = m, end
    return moves, ends


def pressure(gold, raw, p, extra, market, off=(), window=WINDOW, history=250):
    """Macro score = sum(weight x rolling r x z of the day's move) x 50, on -100..+100, plus single and joint betas.
    Weights are the strategy's own factor weights. `off` lists the unticked factors.
    Measured on gold's last finished day. Every input is read as the latest value published by then (a slow input such as
    the real yield, the Fed rate or a weekly / monthly release is carried forward until its next release), so one late
    input never holds the whole panel back. A carried input has a move of 0 for the days it did not update."""
    idx = gold.index
    moves, ends = _inputs_for_pressure(gold, raw, p, extra, market)
    keys = [k for k in moves if k not in off] or list(moves)
    if not keys:
        return None
    as_of = idx[-1]
    d = pd.DataFrame({"gold": gold["Close"].pct_change() * 100, **{k: moves[k] for k in keys}})
    d = d.replace([np.inf, -np.inf], np.nan).loc[:as_of].dropna()
    if len(d) < window * 2:
        return None
    weights = pd.Series({k: EXTRA_WEIGHT if k in EXTRA else float(p[f"w_{k}"]) for k in keys}, dtype=float)
    weights = weights / weights.sum() if weights.sum() > 0 else weights * 0 + 1 / len(keys)
    roll = d.rolling(window)
    std = roll.std()[keys]
    std = std.where(std > 1e-9)  # an input that did not move in the window has no correlation
    r = pd.DataFrame({k: d["gold"].rolling(window).corr(d[k]) for k in keys}).where(std.notna()).clip(-1, 1)
    z = ((d[keys] - roll.mean()[keys]) / std).clip(-2, 2)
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
    cmp = _walk(d, keys, window, history)
    cmp_stats = _stats(cmp)
    # How much each ticked factor matters: the same test with that factor alone, and with it left out.
    impact = {}
    for k in keys:
        solo = _stats(_walk(d, [k], window, history))
        rest = [x for x in keys if x != k]
        without = _stats(_walk(d, rest, window, history)) if rest else dict(corr=None, hit=None)
        diff = lambda a, b: None if a is None or b is None else a - b
        impact[k] = dict(solo_corr=solo["corr"], corr_added=diff(cmp_stats["corr"], without["corr"]),
                         hit_added=diff(cmp_stats["hit"], without["hit"]))
    rows = []
    for i, k in enumerate(keys):
        beta = r[k].iloc[-1] * W["gold"].std() / W[k].std() if W[k].std() > 0 else np.nan
        carried = max((as_of - ends[k]).days, 0)  # days since this input last published a value
        if k in OWN_PRICE:
            carried = max((idx[-2] - ends[k]).days, 0)
        rows.append(dict(key=k, label=PRESSURE[k][0], unit=PRESSURE[k][1], weight=weights[k] * 100,
                         data_date=min(ends[k], as_of), carried_days=carried, lagged=k in OWN_PRICE, **impact[k],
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
                factors=[dict(key=k, label=PRESSURE[k][0], on=k in keys, strategy=k not in EXTRA) for k in moves],
                compare=[dict(t=t, expected=_num(e), actual=_num(a)) for t, e, a in cmp.itertuples(index=False)],
                compare_stats=cmp_stats,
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

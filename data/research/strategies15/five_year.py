"""5-year test of S2 / S5 / S6, each as its own strategy, with and without take profit.
Data: Binance PAXG (tokenised gold, 24/7) cut to MCX hours and converted to INR per 10 g, level-matched to MCX GOLDM.
It is a proxy: real MCX 15m history only starts 8 Jun 2026."""
import sys, warnings; sys.path.insert(0, ".")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import binance, strategies15 as S, mcx_session as MS

TPS = [0, 1, 1.5, 2, 3, 4]
CAPS = (300000, 500000)
UNITS = 10.0  # GOLDM: 100 g lot = 10 x price per 10 g


def proxy():
    b = binance.klines("PAXGUSDT", update=False)[["Open", "High", "Low", "Close", "Volume"]].copy()
    fx = pd.read_csv("data/cache/yf_USDINR_X.csv", index_col=0, parse_dates=True)["Close"]
    fx.index = fx.index.tz_localize(None) if fx.index.tz is not None else fx.index
    rate = fx.reindex(b.index.normalize(), method="ffill").to_numpy()
    k = rate / 31.1035 * 10
    for c in ("Open", "High", "Low", "Close"):
        b[c] = b[c] * k
    ist = b.index + MS.IST
    mins = ist.hour * 60 + ist.minute
    keep = (ist.dayofweek < 5) & (mins >= 9 * 60) & (mins < 23 * 60 + 30)
    b = b[keep]
    m = S.load_mcx("GOLDM")
    j = b.index.intersection(m.index)
    j = j[j >= j[-1] - pd.Timedelta(days=60)]
    ratio = float((m["Close"].loc[j] / b["Close"].loc[j]).median())
    for c in ("Open", "High", "Low", "Close"):
        b[c] = b[c] * ratio
    return b, ratio, len(j)


def streak(x):
    best = cur = 0; loss = worst = 0.0
    for v in x:
        if v <= 0:
            cur += 1; loss += v
            if cur > best: best = cur
            worst = min(worst, loss)
        else:
            cur = 0; loss = 0.0
    return best, worst


def row(tr, cap_list=CAPS):
    if not len(tr):
        return {}
    tr = tr.sort_values("exit_time")
    days = pd.date_range(tr.exit_time.min().floor("D"), tr.exit_time.max().floor("D"))
    pnl = tr.groupby(tr.exit_time.dt.floor("D")).net_pnl.sum().reindex(days, fill_value=0.0).cumsum()
    dd = float((pnl - pnl.cummax().clip(lower=0)).min())
    out = dict(trades=len(tr), net_profit=tr.net_pnl.sum(), gross_profit=tr.gross_pnl.sum(), charges_and_spread=tr.charges.sum() + tr.spread_slip.sum(),
               win_pct=(tr.net_pnl > 0).mean() * 100, profit_factor=S.pf(tr.net_pnl), max_dd_rs=dd)
    for c in cap_list:
        eq = c + pnl
        out[f"max_dd_pct_on_{c//100000}L"] = float((eq / eq.cummax() - 1).min() * 100)
    ls, lloss = streak(tr.net_pnl.to_numpy())
    notional = tr.entry * tr.units
    out.update(max_losing_streak=ls, loss_in_worst_streak=lloss, avg_trade_value=notional.mean(), max_trade_value=notional.max(),
               total_turnover=(notional + tr.exit * tr.units).sum(), avg_risk_per_trade=(tr.stop_dist * tr.units).mean(),
               avg_hold_hours=((tr.exit_time - tr.entry_time).dt.total_seconds() / 3600).mean())
    return out


def run_all(b, start, end, label, mult=1.0):
    p0 = dict(S.DEFAULTS); f = S.features(b, p0, "mcx")
    c = S.mcx_costs()
    if mult != 1.0:
        c = {**c, **{k: c[k] * mult for k in ("spread", "slippage_bps", "pct_buy", "pct_sell", "fixed_per_order")}}
    rows, years = [], []
    for s in S.STRATEGIES:
        for tp in TPS:
            p = dict(p0, s15_tp_r=tp)
            tr = S.simulate(f, s, p, "mcx", units=UNITS, costs=c)
            if len(tr):
                tr = tr[(tr.signal_time >= pd.Timestamp(start)) & (tr.signal_time <= pd.Timestamp(end) + pd.Timedelta(days=1))]
            r = row(tr)
            rows.append(dict(data=label, charges=f"x{mult}", strategy=s, name=S.STRATEGIES[s], take_profit="none (trailing)" if tp == 0 else f"{tp} R", **r))
            if tp == 0 and len(tr):
                for y, g in tr.groupby(tr.exit_time.dt.year):
                    years.append(dict(data=label, strategy=s, year=y, trades=len(g), net_profit=g.net_pnl.sum(), win_pct=(g.net_pnl > 0).mean() * 100, profit_factor=S.pf(g.net_pnl)))
    return pd.DataFrame(rows), pd.DataFrame(years)


if __name__ == "__main__":
    b, ratio, n = proxy()
    print("PAXG proxy", b.index[0], "->", b.index[-1], len(b), "bars; level factor vs MCX", round(ratio, 4), "from", n, "bars")
    end = b.index[-1]; start = end - pd.DateOffset(years=5)
    a1, y1 = run_all(b, start, end, "PAXG proxy 5y", 1.0)
    a2, _ = run_all(b, start, end, "PAXG proxy 5y", 1.5)
    m = S.load_mcx("GOLDM")
    r1, _ = run_all(m, m.index[0], m.index[-1], "Real MCX GOLDM 6m", 1.0)
    allr = pd.concat([a1, a2, r1], ignore_index=True)
    with pd.ExcelWriter("data/research/strategies15/five_year_report.xlsx") as w:
        a1.to_excel(w, "5y proxy, charges x1", index=False)
        a2.to_excel(w, "5y proxy, charges x1.5", index=False)
        y1.to_excel(w, "5y by year (no TP)", index=False)
        r1.to_excel(w, "Real MCX 6m", index=False)
        pd.DataFrame({"note": ["PAXG (tokenised gold) 15m, cut to MCX hours (Mon-Fri 09:00-23:30 IST), converted to INR per 10 g with the daily USD/INR and level-matched to MCX GOLDM over the last 60 days.",
                               "It is a proxy: PAXG trades 24/7, so overnight and weekend gaps are missing, and MCX import duty, premium and real spreads differ.",
                               "1 GOLDM lot (100 g) per strategy, MCX charges preset (spread 22 points, 1 bp slippage, brokerage, exchange, stamp, CTT).",
                               "Drawdown % is measured from the highest equity so far, on a fixed capital of Rs 3 lakh or Rs 5 lakh (no compounding).",
                               "Max losing streak = most losing trades in a row (net after charges). 'Trade value' = entry price x units (notional, not margin)."]}).to_excel(w, "Notes", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cols = ["strategy", "take_profit", "trades", "net_profit", "charges_and_spread", "win_pct", "profit_factor", "max_dd_rs", "max_dd_pct_on_3L", "max_dd_pct_on_5L", "max_losing_streak", "loss_in_worst_streak", "avg_trade_value", "avg_risk_per_trade"]
    print(a1[cols].round(1).to_string(index=False))
    print(y1.round(1).to_string(index=False))

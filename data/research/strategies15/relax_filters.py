import sys, warnings; sys.path.insert(0, "."); sys.path.insert(0, "data/research/strategies15")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from gold_bot import strategies15 as S
import five_year as FY

orig = S.filters
def make(drop):
    def flt(f, p):
        q = dict(p)
        if "ext" in drop: q["s15_ext_max_atr"] = 1e9
        if "daily" in drop: q["s15_short_needs_daily"] = False
        long_ok = (f["h1_trend"] > 0) & (f["h1_ext"] < q["s15_ext_max_atr"])
        short_ok = (f["h1_trend"] < 0) & (f["h1_ext"] > -q["s15_ext_max_atr"])
        if "h4" not in drop:
            long_ok &= f["h4_long"] == 1; short_ok &= f["h4_short"] == 1
        if q["s15_short_needs_daily"]:
            short_ok &= f["d1_short"] == 1
        return long_ok.to_numpy(), short_ok.to_numpy()
    return flt

VARS = [("Current filter", ()), ("Remove daily check (shorts)", ("daily",)), ("Remove 'not stretched' check", ("ext",)),
        ("Remove 4h bias", ("h4",)), ("Remove daily + stretched", ("daily", "ext")), ("Remove 4h + daily", ("h4", "daily"))]

def test(b, start, end, label):
    p = dict(S.DEFAULTS); f = S.features(b, p, "mcx"); c = S.mcx_costs(); out = []
    for name, drop in VARS:
        S.filters = make(drop)
        tot = []; per = {}
        for s in S.STRATEGIES:
            tr = S.simulate(f, s, p, "mcx", units=10.0, costs=c)
            tr = tr[(tr.signal_time >= pd.Timestamp(start)) & (tr.signal_time <= pd.Timestamp(end))]
            tot.append(tr); r = FY.row(tr); per[s] = (r["net_profit"], r["profit_factor"], r["max_dd_rs"])
        al = pd.concat(tot); wk = (pd.Timestamp(end) - pd.Timestamp(start)).days / 7
        out.append(dict(data=label, variant=name, trades=len(al), trades_per_day=round(len(al) / (wk * 5), 2), longs=int((al.side == "Long").sum()),
                        net_all=round(al.net_pnl.sum()), net_S2=round(per["S2"][0]), net_S5=round(per["S5"][0]), net_S6=round(per["S6"][0]),
                        pf_all=round(S.pf(al.net_pnl), 2), worst_dd=round(min(v[2] for v in per.values()))))
    S.filters = orig
    return pd.DataFrame(out)

b, ratio, n = FY.proxy(); end = b.index[-1]; start = end - pd.DateOffset(years=5)
a = test(b, start, end, "5y proxy")
m = S.load_mcx("GOLDM"); r = test(m, m.index[0], m.index[-1], "Real MCX 6m")
pd.set_option("display.width", 250)
print(a.drop(columns="data").to_string(index=False)); print(); print(r.drop(columns="data").to_string(index=False))
pd.concat([a, r]).to_excel("data/research/strategies15/relax_filters.xlsx", index=False)

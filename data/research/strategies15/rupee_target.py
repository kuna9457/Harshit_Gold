import sys, warnings; sys.path.insert(0, "."); sys.path.insert(0, "data/research/strategies15")
warnings.filterwarnings("ignore")
import pandas as pd
from gold_bot import strategies15 as S
import five_year as FY
CASES = [("Trailing only (current)", 0, 0), ("Target Rs 5,000", 5000, 0), ("Target Rs 7,500", 7500, 0), ("Target Rs 10,000", 10000, 0),
         ("Target 5,000 + stop risk <= 7,500", 5000, 7500), ("Target 7,500 + stop risk <= 7,500", 7500, 7500), ("Target 10,000 + stop risk <= 10,000", 10000, 10000),
         ("Target 5,000 + stop risk <= 5,000", 5000, 5000)]
def test(b, start, end, label):
    p0 = dict(S.DEFAULTS); f = S.features(b, p0, "mcx"); c = S.mcx_costs(); out = []
    for name, tp, cap in CASES:
        p = dict(p0, s15_tp_rs=tp, s15_max_risk_rs=cap); parts = []; per = {}
        for s in S.STRATEGIES:
            tr = S.simulate(f, s, p, "mcx", units=10.0, costs=c)
            tr = tr[(tr.signal_time >= pd.Timestamp(start)) & (tr.signal_time <= pd.Timestamp(end))]
            parts.append(tr); r = FY.row(tr); per[s] = r
        al = pd.concat(parts); days = (pd.Timestamp(end) - pd.Timestamp(start)).days * 5 / 7
        out.append(dict(data=label, case=name, trades=len(al), per_day=round(len(al) / days, 2), win_pct=round((al.net_pnl > 0).mean() * 100),
                        avg_win=round(al.net_pnl[al.net_pnl > 0].mean()), avg_loss=round(al.net_pnl[al.net_pnl <= 0].mean()), net_all=round(al.net_pnl.sum()),
                        S2=round(per["S2"]["net_profit"]), S5=round(per["S5"]["net_profit"]), S6=round(per["S6"]["net_profit"]),
                        pf=round(S.pf(al.net_pnl), 2), worst_dd=round(min(v["max_dd_rs"] for v in per.values())),
                        tp_hits=int((al.exit_reason == "Take profit").sum())))
    return pd.DataFrame(out)
b, _, _ = FY.proxy(); end = b.index[-1]; a = test(b, end - pd.DateOffset(years=5), end, "5y proxy")
m = S.load_mcx("GOLDM"); r = test(m, m.index[0], m.index[-1], "Real MCX 6m")
pd.set_option("display.width", 250)
print(a.drop(columns="data").to_string(index=False)); print(); print(r.drop(columns="data").to_string(index=False))
pd.concat([a, r]).to_excel("data/research/strategies15/rupee_target.xlsx", index=False)
# how far do trades run before exit? (real MCX, trailing-only)
p = dict(S.DEFAULTS); f = S.features(m, p, "mcx"); tr = pd.concat([S.simulate(f, s, p, "mcx", units=10.0, costs=S.mcx_costs()) for s in S.STRATEGIES])
hi, lo, op = m["High"], m["Low"], m["Open"]; mfe = []
for _, t in tr.iterrows():
    seg = m.loc[t.entry_time:t.exit_time - pd.Timedelta(minutes=15)]
    mfe.append(((seg.High.max() - t.entry) if t.side == "Long" else (t.entry - seg.Low.min())) * 10 if len(seg) else 0)
tr["mfe"] = mfe
print("\nReal MCX trades:", len(tr), " | share that ever showed profit of at least Rs 5k / 7.5k / 10k:", [round((tr.mfe >= v).mean() * 100) for v in (5000, 7500, 10000)])
print("of the trades that ended as a loss, share that had shown Rs 5k / 7.5k / 10k first:", [round(((tr.mfe >= v) & (tr.net_pnl <= 0)).sum() / max((tr.net_pnl <= 0).sum(), 1) * 100) for v in (5000, 7500, 10000)])

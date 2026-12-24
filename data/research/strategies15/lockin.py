import sys, warnings; sys.path.insert(0, "."); sys.path.insert(0, "data/research/strategies15")
warnings.filterwarnings("ignore")
import pandas as pd
from gold_bot import strategies15 as S
import five_year as FY
def test(b, start, end, label):
    p0 = dict(S.DEFAULTS); f = S.features(b, p0, "mcx"); c = S.mcx_costs(); out = []
    for be, trail in [(1.0, 2.5), (0.75, 2.5), (0.5, 2.5), (0.5, 1.5), (0.75, 1.5), (0.5, 1.0), (1.0, 1.5)]:
        p = dict(p0, s15_be_at_r=be, s15_trail_atr=trail); parts = []; dd = []
        for s in S.STRATEGIES:
            tr = S.simulate(f, s, p, "mcx", units=10.0, costs=c)
            tr = tr[(tr.signal_time >= pd.Timestamp(start)) & (tr.signal_time <= pd.Timestamp(end))]
            parts.append(tr); dd.append(FY.row(tr)["max_dd_rs"])
        al = pd.concat(parts)
        out.append(dict(data=label, lock_in_at_R=be, trail_ATR=trail, trades=len(al), win_pct=round((al.net_pnl > 0).mean() * 100),
                        avg_win=round(al.net_pnl[al.net_pnl > 0].mean()), avg_loss=round(al.net_pnl[al.net_pnl <= 0].mean()),
                        net_all=round(al.net_pnl.sum()), pf=round(S.pf(al.net_pnl), 2), worst_dd=round(min(dd))))
    return pd.DataFrame(out)
b, _, _ = FY.proxy(); end = b.index[-1]; a = test(b, end - pd.DateOffset(years=5), end, "5y proxy")
m = S.load_mcx("GOLDM"); r = test(m, m.index[0], m.index[-1], "Real MCX 6m")
pd.set_option("display.width", 250); print(a.drop(columns="data").to_string(index=False)); print(); print(r.drop(columns="data").to_string(index=False))

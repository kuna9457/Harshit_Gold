"""S2/S5/S6 on the continuous Upstox GOLDM and GOLD 15m series (MCX session aligned, MCX charges, 1 lot).
Run: python data/research/strategies15/mcx_report.py  -> mcx_report.xlsx next to this file."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gold_bot import strategies15 as S  # noqa: E402

OUT = Path(__file__).resolve().parent / "mcx_report.xlsx"
sheets, rows = {}, []
for inst in ("GOLDM", "GOLD"):
    for mult in (1.0, 1.5, 2.0):
        for strat in ("S2", "S5", "S6", "ALL"):
            p = {f"s15_use_{s.lower()}": (strat in (s, "ALL")) for s in S.STRATEGIES}
            r = S.run(inst, params=p, cost_mult=mult)
            st = r["stats"]
            rows.append(dict(instrument=inst, costs=f"x{mult}", strategy=strat, first=r["first"], last=r["last"], **st))
            if mult == 1.0:
                sheets[f"{inst} {strat} trades"] = r["trades"]
                if strat == "ALL":
                    for k in ("by_strategy", "by_side", "by_month"):
                        sheets[f"{inst} {k}"] = r[k]
summary = pd.DataFrame(rows)
with pd.ExcelWriter(OUT) as w:
    summary.round(2).to_excel(w, sheet_name="Summary", index=False)
    for k, v in sheets.items():
        v = v.copy()
        for c in v.columns:
            if str(v[c].dtype).startswith("datetime"):
                v[c] = v[c].astype(str)
        v.round(2).to_excel(w, sheet_name=k[:31], index=False)
pd.set_option("display.width", 250)
print(summary[["instrument", "costs", "strategy", "trades", "trades_per_week", "net_pnl", "gross_pnl", "charges", "win_rate",
               "profit_factor", "max_drawdown", "avg_hold_hours", "avg_R"]].round(2).to_string(index=False))
print(summary[["first", "last"]].iloc[0].to_dict())
for k in ("GOLDM by_side", "GOLDM by_month", "GOLD by_side"):
    print(k); print(sheets[k].round(1).to_string(index=False))

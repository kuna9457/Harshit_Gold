"""US event days that move gold: Fed decisions (FOMC), CPI release and the jobs report (NFP).

FOMC dates are listed by hand (2020 onward). NFP = first Friday of the month. CPI = the weekday nearest the 12th
(the real date moves between about the 10th and 15th, so this is an approximation).
Add or correct dates in data/events.csv (columns date,event); that file is read on top of these rules.
"""
from pathlib import Path

import pandas as pd

FOMC = """2020-01-29 2020-03-03 2020-03-15 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()
FILE = Path(__file__).resolve().parent.parent / "data" / "events.csv"
_CACHE = {}


def calendar(start="2000-01-01", end=None):
    """{day: [event names]} for every event day between start and end."""
    end = pd.Timestamp(end or pd.Timestamp.today() + pd.Timedelta(days=400)).normalize()
    key = (str(start), str(end), FILE.stat().st_mtime if FILE.exists() else 0)
    if key in _CACHE:
        return _CACHE[key]
    out = {}
    add = lambda d, n: out.setdefault(pd.Timestamp(d).normalize(), []).append(n)
    for d in FOMC:
        add(d, "FOMC")
    for m in pd.date_range(start, end, freq="MS"):
        add(m + pd.offsets.Week(weekday=4) if m.weekday() != 4 else m, "NFP")  # first Friday
        c = m + pd.Timedelta(days=11)
        add(c - pd.Timedelta(days=1) if c.weekday() == 5 else c + pd.Timedelta(days=1) if c.weekday() == 6 else c, "CPI")
    if FILE.exists():
        f = pd.read_csv(FILE)
        for d, n in zip(pd.to_datetime(f.iloc[:, 0]), f.iloc[:, 1].astype(str)):
            if n not in out.get(d.normalize(), []):
                add(d, n)
    _CACHE.clear()
    _CACHE[key] = out
    return out


def on(day):
    return calendar().get(pd.Timestamp(day).normalize(), [])

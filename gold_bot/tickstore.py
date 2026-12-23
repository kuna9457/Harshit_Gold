"""Tick archive on this PC: one Parquet file per contract and day, copied from the recorder (MongoDB).

Research reads these files: a day loads in milliseconds, against seconds from the database. The server never needs this
module (it has no Parquet library and little memory); it only records.

    python -m gold_bot.tickstore        copies every new or grown day
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import recorder, store

DIR = store.DATA / "ticks_parquet"


def path(day, contract):
    return DIR / contract.replace(" ", "-") / f"{day}.parquet"


def _rows(f):
    import pyarrow.parquet as pq
    return pq.ParquetFile(f).metadata.num_rows


def sync(workers=4):
    """Copies days that are missing here or have grown since. Returns [(day, contract, rows)] written."""
    def one(d):
        f = path(d["day"], d["contract"])
        if f.exists() and _rows(f) >= d["rows"]:
            return None
        t = recorder.load(d["day"], d["contract"])
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        t.to_parquet(tmp, compression="zstd", index=False)
        tmp.replace(f)  # a half-written file never takes the real name
        return d["day"], d["contract"], len(t)
    with ThreadPoolExecutor(workers) as ex:
        return [x for x in ex.map(one, recorder.days()) if x]


def days(contract=None):
    """[(day, contract name in the file system)] in this archive, oldest first."""
    return sorted((f.stem, f.parent.name) for f in DIR.glob("*/*.parquet")
                  if not contract or f.parent.name == contract.replace(" ", "-"))


def load(day, contract):
    return pd.read_parquet(path(day, contract))


if __name__ == "__main__":
    t0 = time.time()
    for x in sync():
        print(*x)
    n = days()
    print(f"{len(n)} days in {DIR} ({sum(path(*x).stat().st_size for x in n) / 1e6:.1f} MB), {time.time() - t0:.0f}s")
    sys.exit(0)

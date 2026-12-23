import math
import types

import numpy as np
import pandas as pd
import pytest

from gold_bot import depth, recorder


def rows(n=3000, seed=1, levels=5):
    r = np.random.default_rng(seed)
    mid = 123000 + np.cumsum(r.integers(-3, 4, n))
    d = pd.DataFrame(dict(recv_ms=1797910200000.0 + np.arange(n) * 1000, ltp=mid + r.integers(-8, 9, n),
                          volume_day=np.cumsum(r.integers(0, 4, n)), total_buy_qty=1000, total_sell_qty=1000, oi=1))
    for k in range(1, levels + 1):
        b, bq, a, aq = depth._names(k)
        d[b], d[bq], d[a], d[aq] = mid - 8 * k, r.integers(1, 9, n), mid + 8 * k, r.integers(1, 9, n)
    return d


def test_sweep_matches_the_documents_two_books():
    deep = [(76501, 25), (76502, 8), (76503, 10), (76504, 12), (76505, 15)]
    thin = [(76505, 2), (76515, 3), (76525, 5), (76540, 10)]
    assert depth.sweep(deep, 20)["last"] == 76501
    s = depth.sweep(thin, 20)
    assert s["last"] == 76540 and s["filled"] == 20  # 76,540 - 76,500 = 40 points on 20 lots = lambda 2
    assert (s["last"] - 76500) / 20 == 2
    assert depth.sweep(thin, 50)["filled"] == 20  # the visible book ends


def test_ofi_by_hand():
    # bid size 5 -> 8 (+3); then bid price up, new size 4 (+4); then ask price down, new size 6 (-6)
    bp, bq = np.array([100., 100, 101, 101]), np.array([5., 8, 4, 4])
    ap, aq = np.array([110., 110, 110, 109]), np.array([7., 7, 7, 6])
    assert depth._ofi(bp, bq, ap, aq).tolist() == [0, 3, 4, -6]


def test_trade_side_and_volume():
    d = rows(4)
    d["bid"], d["ask"], d["ltp"], d["volume_day"] = 100., 110., [105., 110, 100, 100], [10, 13, 15, 15]
    u = depth.updates(d)
    assert u.volume.tolist() == [0, 3, 2, 0] and u.delta.tolist() == [0, 3, -2, 0]


def test_lambda_recovers_a_known_slope():
    r = np.random.default_rng(0)
    delta = r.integers(-20, 21, 200).astype(float)
    mid = 1000 + np.cumsum(0.5 * delta)
    u = pd.DataFrame(dict(recv_ms=np.arange(200) * 60000.0, mid=mid, ltp=mid, spread=1., imb=0., imb5=0., bid_depth=1., ask_depth=1.,
                          volume=np.abs(delta), delta=delta, ofi=delta, ofi5=delta, total_buy_qty=1., total_sell_qty=1., oi=1.))
    assert depth.windows(u, 60).lam.iloc[-1] == pytest.approx(0.5)


def test_no_look_ahead():
    d = rows()
    full = depth.windows(depth.updates(d), 10)
    cut = depth.windows(depth.updates(d.iloc[:2000]), 10)
    pd.testing.assert_frame_equal(full.iloc[:200], cut.iloc[:200])


def test_level_one_only_rows_still_work():
    o = depth.windows(depth.updates(rows(levels=1)), 60)
    assert o.bid_depth.isna().all() and o.ofi5.isna().all() and o.ofi.notna().all()


def feed(levels):
    q = [types.SimpleNamespace(bidP=100. - k, bidQ=k + 1, askP=101. + k, askQ=k + 2) for k in range(levels)]
    ff = types.SimpleNamespace(ltpc=types.SimpleNamespace(ltp=100.5, ltt=1, ltq=100), marketLevel=types.SimpleNamespace(bidAskQuote=q),
                               vtt=9, tbq=5, tsq=6, oi=7, atp=100.)
    return types.SimpleNamespace(HasField=lambda k: True, fullFeed=types.SimpleNamespace(marketFF=ff))


def test_recorder_keeps_five_levels_and_reads_old_rows(monkeypatch):
    r = dict(zip(recorder.FIELDS, recorder.row_from(feed(5), 1797910200.0)))
    assert len(recorder.FIELDS) == 29 and (r["bid5"], r["bid5_qty"], r["ask5"], r["ask5_qty"]) == (96., 5, 105., 6)
    assert len(recorder.row_from(feed(3), 1.0)) == 29
    import zlib
    old = "1797910200000,1,100.5,100,9,100,1,101,2,5,6,7,100"
    new = ",".join(map(str, recorder.row_from(feed(5), 1797910201.0)))
    monkeypatch.setattr(recorder, "_chunks", lambda *a, **k: [dict(data=zlib.compress(f"{old}\n{new}".encode()))])
    t = recorder.load("2026-12-22", "X")
    assert len(t) == 2 and math.isnan(t.bid5[0]) and t.bid5[1] == 96 and t.atp[0] == 100


def test_day_in_pieces_equals_the_whole_day():
    d = rows()
    whole = depth.windows(depth.updates(d), 60)
    parts = depth.windows(depth.day_updates([d.iloc[:700], d.iloc[700:1900], d.iloc[1900:]]), 60)
    pd.testing.assert_frame_equal(whole, parts)

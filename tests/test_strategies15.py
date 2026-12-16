"""Tests for gold_bot.strategies15. Run: python -m pytest tests/test_strategies15.py -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gold_bot import mcx_session as ms  # noqa: E402
from gold_bot import strategies15 as S  # noqa: E402

MT5 = ROOT / "data" / "mt5" / "XAUUSD_15m.csv"
COLS = ["h4_long", "h4_short", "h1_trend", "h1_ext", "h1_atr", "h1_low_n", "h1_high_n", "d1_short", "sig_S2", "sig_S5", "sig_S6"]


def bars(n=6000, seed=1, start="2025-01-06 03:30"):
    """Random-walk 15m bars inside MCX hours (09:00-23:30 IST = 03:30-18:00 UTC), weekdays."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n * 3, freq="15min")
    ist = idx + ms.IST
    keep = (ist.dayofweek < 5) & ((ist - ist.normalize()) >= pd.Timedelta(hours=9)) & ((ist - ist.normalize()) < pd.Timedelta(hours=23, minutes=30))
    idx = idx[keep][:n]
    c = 100_000 + np.cumsum(rng.normal(0, 60, len(idx)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.uniform(0, 40, len(idx))
    l_ = np.minimum(o, c) - rng.uniform(0, 40, len(idx))
    return pd.DataFrame({"Open": o, "High": h, "Low": l_, "Close": c, "Volume": rng.integers(1, 500, len(idx)).astype(float)}, index=idx)


@pytest.mark.parametrize("align", ["mcx", "utc"])
def test_no_lookahead(align):
    """Changing every bar after time t must not change any signal, filter value or trade decided before t."""
    b = bars()
    cut = b.index[len(b) * 2 // 3]
    f1 = S.features(b, None, align)
    b2 = b.copy()
    after = b2.index > cut
    b2.loc[after, ["Open", "High", "Low", "Close"]] *= 1.07  # a big jump in the future
    b2.loc[after, "Volume"] *= 3
    f2 = S.features(b2, None, align)
    before = f1.index <= cut
    pd.testing.assert_frame_equal(f1.loc[before, COLS], f2.loc[before, COLS])
    for s in S.STRATEGIES:
        t1, t2 = S.simulate(f1, s, None, align), S.simulate(f2, s, None, align)
        d1 = t1[t1.exit_time <= cut].reset_index(drop=True) if len(t1) else t1
        d2 = t2[t2.exit_time <= cut].reset_index(drop=True) if len(t2) else t2
        pd.testing.assert_frame_equal(d1, d2)


@pytest.mark.skipif(not MT5.exists(), reason="MT5 data not cached")
def test_no_lookahead_real_data():
    b = pd.read_csv(MT5, index_col=0, parse_dates=True).iloc[-20000:]
    cut = b.index[15000]
    f1 = S.features(b, None, "utc")
    f2 = S.features(b.loc[:cut], None, "utc")  # the future does not exist at all
    pd.testing.assert_frame_equal(f1.loc[:cut, COLS].iloc[:-1], f2[COLS].iloc[:-1], check_dtype=False)


def test_session_bars_never_cross_a_session():
    b = bars(3000)
    for rule in ("1h", "4h", "1d"):
        out, known = ms.session_bars(b, rule)
        start_day = ms.session_day(out.index)
        end_day = ms.session_day(known - pd.Timedelta(minutes=1))
        assert (start_day == end_day).all(), rule
        first = (out.index + ms.IST) - (out.index + ms.IST).normalize()
        if rule != "1d":
            assert ((first - ms.OPEN) % pd.Timedelta(rule) == pd.Timedelta(0)).all()
    out4, _ = ms.session_bars(b, "4h")
    hours = sorted(set(((out4.index + ms.IST).hour)))
    assert hours == [9, 13, 17, 21]


def test_session_close_winter_summer():
    assert ms.close_ist("2026-12-15") == pd.Timedelta(hours=23, minutes=55)
    assert ms.close_ist("2026-06-15") == pd.Timedelta(hours=23, minutes=30)
    assert ms.is_open(pd.Timestamp("2026-12-15 18:10"))  # 23:40 IST in winter
    assert not ms.is_open(pd.Timestamp("2026-06-15 18:10"))  # 23:40 IST in summer


def test_entry_next_open_and_stop_rules():
    b = bars(5000, seed=3)
    f = S.features(b, None, "mcx")
    for s in S.STRATEGIES:
        t = S.simulate(f, s, None, "mcx")
        if not len(t):
            continue
        pos = f.index.get_indexer(t.entry_time)
        assert (pos == f.index.get_indexer(t.signal_time) + 1).all()  # filled on the bar after the signal
        assert np.allclose(t.entry, f["Open"].to_numpy()[pos])
        assert (t.stop_dist >= 1.5 * t.atr_1h - 1e-9).all() and (t.stop_dist <= 4 * t.atr_1h + 1e-9).all()
        # trades do not overlap within one strategy
        assert (t.entry_time.iloc[1:].to_numpy() > t.exit_time.iloc[:-1].to_numpy() - pd.Timedelta(minutes=15)).all()


def test_roll_closes_position():
    b = bars(5000, seed=5)
    f = S.features(b, None, "mcx")
    t0 = S.simulate(f, "S6", None, "mcx")
    assert len(t0)
    long_one = t0.loc[(t0.bars > 4).idxmax()]
    roll = f.index[f.index.get_loc(long_one.entry_time) + 2]
    t = S.simulate(f, "S6", None, "mcx", roll_last=[roll])
    hit = t[(t.entry_time <= roll) & (t.exit_time > roll)]
    assert hit.empty or (hit.exit_reason == "Contract roll").all() or (hit.exit_time == roll + pd.Timedelta(minutes=15)).all()
    assert not ((t.entry_time <= roll) & (t.exit_time > roll + pd.Timedelta(minutes=15))).any()


def test_research_match():
    sys.path.insert(0, str(ROOT / "data" / "research" / "strategies15"))
    if not MT5.exists():
        pytest.skip("MT5 data not cached")
    import check
    ok, _ = check.check(verbose=False)
    assert ok

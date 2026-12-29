import numpy as np
import pandas as pd
import pytest

from gold_bot import depth, flow_check as F, recorder, s15_live as L, strategies15 as S

T1 = 1797910200000 + 3600 * 1000  # an hour after the first row


def rows(n=3600, seed=1, levels=5, push=0.0):
    r = np.random.default_rng(seed)
    mid = 123000 + np.cumsum(r.integers(-3, 4, n)).astype(float)
    d = pd.DataFrame({c: 0.0 for c in recorder.FIELDS}, index=range(n))
    d["recv_ms"] = T1 - 3600000.0 + 1000 * np.arange(1, n + 1)
    d["ltp"] = mid + np.where(r.random(n) < 0.5 + push, 8, -8)
    d["volume_day"] = np.cumsum(r.integers(0, 4, n)).astype(float)
    for k in range(1, levels + 1):
        b, bq, a, aq = depth._names(k)
        d[b], d[bq], d[a], d[aq] = mid - 8 * k, r.integers(1, 9, n), mid + 8 * k, r.integers(1, 9, n)
    return d


M = dict(delta15=50., ofi5m=20., levels=5, absorb_buy=False, absorb_sell=True, book=-0.5, gold5=-3., spread=10., spread_normal=10., wide=False)


def test_points_by_hand():
    v = F.verdict(M, 1, {})  # long: delta yes, OFI yes, no buying absorbed, book against, GOLD against
    assert v["checks"] == dict(delta=True, ofi=True, absorb=True, book=False, gold=False) and (v["points"], v["need"], v["ok"]) == (3, 3, True)
    v = F.verdict(M, -1, {})
    assert v["checks"] == dict(delta=False, ofi=False, absorb=False, book=True, gold=True) and not v["ok"]


def test_missing_checks_shrink_the_points_needed():
    v = F.verdict({**M, "book": None, "gold5": None}, 1, {})
    assert (v["of"], v["need"]) == (3, 2)
    assert F.verdict(M, 1, dict(s15_of_gold=False, s15_of_book=False, s15_of_absorb=False, s15_of_ofi=False))["need"] == 1
    v = F.verdict(None, 1, {})
    assert v["ok"] and not v["data"]  # no feed: trade as usual
    off = {f"s15_of_{k}": False for k in F.CHECKS}
    assert F.verdict(M, -1, off)["ok"]


def test_readings_use_nothing_after_t():
    d, g = rows(), rows(seed=2)
    t = T1 - 600_000
    a = F.metrics(d, g, t)
    later = d.copy(); later.loc[later.recv_ms > t, ["bid", "ask", "ltp", "volume_day"]] *= 3
    assert a == F.metrics(later, g[g.recv_ms <= t], t) and a["levels"] == 5 and a["gold5"] is not None


def test_readings_direction_and_gaps():
    assert F.metrics(rows(push=0.4), None, T1)["delta15"] > 0 > F.metrics(rows(push=-0.4), None, T1)["delta15"]
    one = F.metrics(rows(levels=1), None, T1)
    assert one["levels"] == 1 and one["book"] is None and one["gold5"] is None
    assert F.metrics(rows(), None, T1 + 120_000) is None  # the feed stopped two minutes ago
    assert F.metrics(rows().iloc[:100], None, T1) is None and F.metrics(None, None, T1) is None


def test_recorder_between_pads_and_cuts(monkeypatch, tmp_path):
    import base64, json, zlib
    monkeypatch.setattr(recorder, "_mongo", lambda: None)
    monkeypatch.setattr(recorder, "_dir", lambda: tmp_path)
    (tmp_path / "2026-12-22").mkdir()
    base = 1797910200000
    for m in range(3):
        text = "\n".join(",".join([str(base + m * 60000 + s * 1000)] + ["1"] * 13) for s in (0, 30))
        d = dict(contract="GOLDM FUT 05 JAN 27", underlying="GOLDM", day="2026-12-22", rows=2, bytes=9,
                 minute=str(pd.Timestamp(base + m * 60000, unit="ms")), data=base64.b64encode(zlib.compress(text.encode())).decode())
        (tmp_path / "2026-12-22" / f"{m}.json").write_text(json.dumps(d))
    x = recorder.between("GOLDM", base, base + 60000)
    assert x.recv_ms.tolist() == [base + 30000, base + 60000] and list(x.columns) == recorder.FIELDS
    assert recorder.between("GOLD", base, base + 60000).empty


# ---------------------------------------------------------------- live session
@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(L.journal, "activity", lambda *a, **k: None)
    monkeypatch.setattr(L.journal, "record", lambda *a, **k: None)
    monkeypatch.setattr(L, "_units", lambda st: 10.0)
    monkeypatch.setattr(S, "filters", lambda f, p: (np.array([True]), np.array([True])))
    row = dict(sig_S2=1., sig_S5=0., sig_S6=0., h4_long=1, h4_short=0, h1_trend=1., h1_ext=0., h1_atr=100., d1_short=0, Close=1000., Open=1000., High=1001.,
               Low=999., swing_low=900., swing_high=1100., h1_low_n=900., h1_high_n=1100.)
    monkeypatch.setattr(S, "features", lambda b, p, a: pd.DataFrame([row], index=[pd.Timestamp("2026-12-29 05:00")]))
    box = dict(m=dict(M))
    monkeypatch.setattr(recorder, "recent", lambda u: ("X", None))
    monkeypatch.setattr(F, "metrics", lambda a, b, t: box["m"])
    t = pd.Timestamp("2026-12-29 05:15:03")
    def go(mode, m, **p):
        box["m"] = m
        st = L.blank(params={"s15_of_mode": mode, **p})
        if mode is None:
            del st["params"]["s15_of_mode"]
        L.on_bar(st, None, 1000.0, t, "upstox", "K")
        return st
    return go, box, t


BAD = dict(M, delta15=-5., ofi5m=-5., absorb_buy=True)


def test_live_on_blocks_watch_and_old_sessions_do_not(live):
    go, _, _ = live
    st = go("on", BAD)
    assert st["positions"]["S2"] is None and st["signals"][-1]["blocked"].startswith("order flow 0/5")
    for mode in ("watch", None):
        st = go(mode, BAD)
        assert st["positions"]["S2"] and st["positions"]["S2"]["of"] == "0/5" and st["signals"][-1]["taken"]
    st = go("off", BAD)
    assert st["positions"]["S2"] and "of" not in st["positions"]["S2"]
    assert go("on", None)["positions"]["S2"]  # no order-flow data: taken as usual
    assert go("on", M)["positions"]["S2"]["dist"] == 150.0


def test_live_waits_for_the_spread(live):
    go, box, t = live
    wide = dict(M, wide=True)
    st = go("on", wide)
    assert st["positions"]["S2"] is None and "S2" in st["pending"]
    L._pending(st, 1001.0, t + pd.Timedelta(seconds=20), "upstox", "K")
    assert "S2" in st["pending"]
    box["m"] = dict(M)
    L._pending(st, 1002.0, t + pd.Timedelta(seconds=40), "upstox", "K")
    assert st["positions"]["S2"]["entry"] == 1002.0 and not st["pending"] and st["signals"][-1]["taken"]
    st = go("on", wide)
    L._pending(st, 1001.0, t + pd.Timedelta(seconds=121), "upstox", "K")
    assert st["positions"]["S2"] is None and st["signals"][-1]["blocked"] == "spread stayed wide"
    assert go("watch", wide)["positions"]["S2"]


# ---------------------------------------------------------------- backtest
def test_backtest_off_equals_before_and_gate_only_removes(monkeypatch):
    from test_strategies15 import bars
    b = bars()
    f = S.features(b, S.DEFAULTS, "mcx")
    plain = S.simulate(f, "S5", {}, "mcx", units=10.0, costs=S.mcx_costs())
    assert len(plain) > 5
    keep = lambda i, bar, side: (True, 0.0, {})
    pd.testing.assert_frame_equal(plain, S.simulate(f, "S5", {}, "mcx", units=10.0, costs=S.mcx_costs(), gate=keep))
    assert S.simulate(f, "S5", {}, "mcx", units=10.0, costs=S.mcx_costs(), gate=lambda i, bar, side: (False, 0.0, {})).empty
    i = f.index.get_loc(plain.signal_time[2])
    one = S.simulate(f, "S5", {}, "mcx", units=10.0, costs=S.mcx_costs(), only=i)
    pd.testing.assert_series_equal(one.iloc[0], plain.iloc[2], check_names=False)


def test_empty_reading_is_retried_sooner(live, monkeypatch):
    _, box, t = live
    st = L.blank(params={"s15_of_mode": "watch"})
    st["last_bar"] = "2026-12-29 05:00:00"
    monkeypatch.setattr(L, "quote", lambda i: (1000.0, 999.0, 1001.0, "upstox", {"instrument_key": "K"}))
    at = lambda s: L.step(st, L.Bar(), t + pd.Timedelta(seconds=s)) or st["flow"]["at"]
    box["m"] = None
    first = at(0)
    assert at(20) == first
    box["m"] = dict(M)
    second = at(31)
    assert second != first and st["flow"]["readings"]
    assert at(200) == second and at(332) != second

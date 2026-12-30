import numpy as np
import pandas as pd

from gold_bot import strategies15 as S
from test_strategies15 import bars

ON = dict(s15_tf_h4=True, s15_tf_h1=True, s15_tf_ext=True, s15_tf_m15=False, s15_short_needs_daily=True)


def old_filter(f, p):
    lo = (f["h4_long"] == 1) & (f["h1_trend"] > 0) & (f["h1_ext"] < p["s15_ext_max_atr"])
    so = (f["h4_short"] == 1) & (f["h1_trend"] < 0) & (f["h1_ext"] > -p["s15_ext_max_atr"]) & (f["d1_short"] == 1)
    return lo.to_numpy(), so.to_numpy()


def test_default_is_the_old_filter_and_every_switch_only_loosens():
    f = S.features(bars(), {}, "mcx")
    lo, so = S.filters(f, S.DEFAULTS)
    a, b = old_filter(f, S.DEFAULTS)
    assert (lo == a).all() and (so == b).all() and lo.any() and so.any()
    for k in ("s15_tf_h4", "s15_tf_h1", "s15_tf_ext", "s15_short_needs_daily"):
        l2, s2 = S.filters(f, {**S.DEFAULTS, k: False})
        assert (l2 >= lo).all() and (s2 >= so).all() and l2.sum() + s2.sum() > lo.sum() + so.sum()
    off = {**S.DEFAULTS, **{k: False for k in ON}}
    assert all(x.all() for x in S.filters(f, off))
    assert not S.filters(f, {**off, "s15_allow_short": False})[1].any()


def test_reasons_match_the_filter():
    f = S.features(bars(), {}, "mcx").iloc[400:]
    lo, so = S.filters(f, S.DEFAULTS)
    for i in range(1, len(f), 97):
        assert (S.why_not(f.iloc[:i], S.DEFAULTS, 1) == "") == lo[i - 1] and (S.why_not(f.iloc[:i], S.DEFAULTS, -1) == "") == so[i - 1]


def test_trade_against_the_1h_trend_is_not_closed_at_once():
    f = S.features(bars(), {}, "mcx")
    off = {k: False for k in ON}
    t = pd.concat([S.simulate(f, s, off, "mcx") for s in S.STRATEGIES])
    trend = f["h1_trend"].reindex(t.signal_time).to_numpy()
    side = np.where(t.side == "Long", 1, -1)
    against = t[trend == -side]
    assert len(against) > 5 and (against.exit_reason != "1h trend flip").all()

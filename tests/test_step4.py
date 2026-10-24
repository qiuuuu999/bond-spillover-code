"""Correctness tests for Step 4 (src/step4/). Run: pytest -q tests/

No look-ahead: every new signal, feature and weight dated t must not change when
every return earned after t and every characteristic dated after t is replaced by
noise. Plus toy timing checks (skip month, overlapping holdings, band, rolling
training window, factor weights).
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC / "step4"))
import common4 as c4  # noqa: E402
from common4 import ll  # noqa: E402
import track_a as A  # noqa: E402
import track_b as B  # noqa: E402
import track_c as C  # noqa: E402

T0 = pd.Timestamp("2009-12-31")
LAST = pd.Timestamp("2011-06-30")


@lru_cache(maxsize=1)
def panels():
    raw = pd.read_parquet(ll.PARQUET)
    raw = raw[raw["date"] <= LAST].reset_index(drop=True)
    pert = raw.copy()
    rng = np.random.default_rng(1)
    fut_ret = pert["date"] >= T0          # *_lead on row T0 is earned in T0+1: future
    for c in ["ret_exc_lead", "ret_texc_lead"]:
        pert.loc[fut_ret, c] = rng.normal(0, 0.05, fut_ret.sum())
    fut = pert["date"] > T0
    for c in ["yield", "market_value", "duration"]:
        pert.loc[fut, c] = pert.loc[fut, c].sample(frac=1, random_state=2).to_numpy()
    return ll.add_derived(raw), ll.add_derived(pert)


def same_until_t0(a: pd.DataFrame, b: pd.DataFrame, cols, keys=("date", "key")):
    keys = list(keys)
    x = a[a["date"] <= T0].set_index(keys)[cols].sort_index()
    y = b[b["date"] <= T0].set_index(keys)[cols].sort_index()
    assert len(x) > 1000 and x.index.equals(y.index)
    np.testing.assert_allclose(x.fillna(-9).to_numpy(float), y.fillna(-9).to_numpy(float), atol=1e-12)


# ---------------------------------------------------------------------------
# Track A
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def a_signals():
    o, p = panels()
    return A.base_signals(o), A.base_signals(p)


def test_a_signals_no_lookahead():
    a, b = a_signals()
    same_until_t0(a, b, ["own", "sib", "r6", "w"])
    # r_k is the future: identical only when month t+k <= T0
    for k in [1, 2, 3]:
        ok_a = a[a["date"] + pd.offsets.MonthEnd(k) <= T0]
        ok_b = b[b["date"] + pd.offsets.MonthEnd(k) <= T0]
        np.testing.assert_allclose(ok_a[f"r{k}"].fillna(-9).to_numpy(), ok_b[f"r{k}"].fillna(-9).to_numpy())
    # the perturbation has power
    m = a[a["date"] > T0].merge(b[b["date"] > T0], on=["date", "key"])
    assert not np.allclose(m["sib_x"].fillna(0), m["sib_y"].fillna(0))


@pytest.mark.parametrize("k", ["2", "3", "4", "6", "7", "8", "10"])
def test_a_positions_formed_by_t0_do_not_change(k):
    a, b = a_signals()
    conf = A.CONFIGS[k]
    sa, sb = A.deciles(a, conf["sig"]), A.deciles(b, conf["sig"])
    same_until_t0(sa, sb, ["signal", "grp"])
    if conf.get("band"):
        x, y = A.band_side(sa, *conf["band"]), A.band_side(sb, *conf["band"])
        ma, mb = sa["date"] <= T0, sb["date"] <= T0
        pa = pd.Series(x[ma].values, index=pd.MultiIndex.from_frame(sa.loc[ma, ["date", "key"]])).sort_index()
        pb = pd.Series(y[mb].values, index=pd.MultiIndex.from_frame(sb.loc[mb, ["date", "key"]])).sort_index()
        assert pa.equals(pb)


def test_a_skip_month_earns_t_plus_2():
    o, _ = panels()
    a, _ = a_signals()
    lead = o.set_index(["date", o["cusip"].astype(str)])["ret_texc_lead"]
    x = a.dropna(subset=["r2"]).sample(500, random_state=0)
    want = lead.reindex(list(zip(x["date"] + pd.offsets.MonthEnd(1), x["key"]))).to_numpy()
    np.testing.assert_allclose(x["r2"].to_numpy(), want)
    s = A.deciles(a, "gap")
    rows = A.leg_rows(s, A.decile_side(s), 2)
    assert ((rows["ret_month"] - rows["date"]).dt.days > 55).all()


def test_a_overlapping_book_is_average_of_cohorts():
    a, _ = a_signals()
    st = A.build(a, A.CONFIGS["5"])
    s = A.deciles(a, "gap")
    cohorts = [A.strat_from_rows(A.leg_rows(s, A.decile_side(s), k)).gross for k in [1, 2, 3]]
    avg = pd.concat(cohorts, axis=1).dropna().mean(axis=1)
    np.testing.assert_allclose(st.gross.reindex(avg.index).to_numpy(), avg.to_numpy(), atol=1e-12)
    # each cohort is +1 long / -1 short, so the book is dollar neutral
    np.testing.assert_allclose(st.H.loc[avg.index].sum(axis=1), 0.0, atol=1e-9)


def test_a_band_toy():
    s = pd.DataFrame({"date": pd.to_datetime(["2010-01-31"] * 3 + ["2010-02-28"] * 3 + ["2010-03-31"] * 3),
                      "key": list("abc") * 3, "grp": [10, 1, 5, 8, 3, 10, 7, 4, 10]})
    side = A.band_side(s, 8, 3)
    # Jan: a long, b short. Feb: a stays (8), b stays (3), c enters. Mar: a leaves (7), b leaves (4)
    assert side.tolist() == [1, -1, 0, 1, -1, 1, 0, 0, 1]


def test_a_combined_book_nets_positions():
    idx = pd.to_datetime(["2010-01-31"])
    s1 = c4.h.Strat(pd.Series([0.02], index=idx), pd.DataFrame({"a": [1.0], "b": [-1.0]}, index=idx),
                    pd.DataFrame({"a": [0.004], "b": [0.004]}, index=idx))
    s2 = c4.h.Strat(pd.Series([0.0], index=idx), pd.DataFrame({"a": [-1.0], "c": [1.0]}, index=idx),
                    pd.DataFrame({"a": [0.004], "c": [0.004]}, index=idx))
    m = A.combine(s1, s2)
    assert m.gross.iloc[0] == pytest.approx(0.01)
    assert m.H.loc[idx[0]].to_dict() == {"a": 0.0, "b": -0.5, "c": 0.5}


# ---------------------------------------------------------------------------
# Track B
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def b_features():
    o, p = panels()
    xa, xb = B.features(o), B.features(p)
    xa["bench"], xb["bench"] = B.daria_benchmark(o, xa), B.daria_benchmark(p, xb)
    return xa, xb


def test_b_features_no_lookahead():
    xa, xb = b_features()
    same_until_t0(xa, xb, B.ALL_F + ["bench", "raw_sib"], keys=("date", "cusip"))
    m = xa[xa["date"] > T0].merge(xb[xb["date"] > T0], on=["date", "cusip"])
    assert not np.allclose(m["sib_x"], m["sib_y"])


def test_b_target_is_next_month_return():
    o, _ = panels()
    xa, _ = b_features()
    m = xa.merge(o[["date", "cusip", "ret_texc_lead"]].assign(cusip=o["cusip"].astype(str)), on=["date", "cusip"])
    np.testing.assert_allclose(m["y"].fillna(-9), m["ret_texc_lead"].fillna(-9))


def test_b_training_window_uses_only_known_targets():
    xa, _ = b_features()
    f = pd.Timestamp("2009-08-31")
    tr = xa[B.training_rows(xa, f)]
    assert (tr["date"] + pd.offsets.MonthEnd(1)).max() == f
    assert (tr["date"] + pd.offsets.MonthEnd(1)).min() > f - pd.offsets.MonthEnd(120)


def test_b_forecasts_at_t0_do_not_change():
    xa, xb = b_features()
    last = pd.Timestamp("2009-11-30")
    pa = B.rolling_predictions(xa, "ridge", B.ALL_F, last)[0]
    pb = B.rolling_predictions(xb, "ridge", B.ALL_F, last)[0]
    ka = pd.Series(pa.values, index=pd.MultiIndex.from_frame(xa.loc[pa.index, ["date", "cusip"]])).sort_index()
    kb = pd.Series(pb.values, index=pd.MultiIndex.from_frame(xb.loc[pb.index, ["date", "cusip"]])).sort_index()
    pd.testing.assert_series_equal(ka, kb, atol=1e-12)


def test_b_rank_pm1():
    x = pd.Series([3.0, 1.0, np.nan, 2.0])
    d = pd.Series(["m"] * 4)
    assert B.rank_pm1(x, d).tolist() == [1.0, -1.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Track C
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", list(C.CONFIGS))
def test_c_weights_no_lookahead(k):
    F = C.load_factors("dev")
    F = F[F.index <= LAST]
    P = F.copy()
    rng = np.random.default_rng(3)
    fut = P.index > T0
    P.loc[fut] = rng.normal(0, 0.02, (fut.sum(), P.shape[1]))
    Wa = C.weights(F, C.CONFIGS[k], first="2009-01-31")
    Wb = C.weights(P, C.CONFIGS[k], first="2009-01-31")
    a, b = Wa[Wa.index <= T0], Wb[Wb.index <= T0]
    assert len(a) == 12
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-10)
    assert not np.allclose(Wa[Wa.index > T0].to_numpy(), Wb[Wb.index > T0].to_numpy())
    np.testing.assert_allclose(np.abs(a).sum(axis=1), 1.0, atol=1e-9)


def test_c_payoff_timing():
    idx = pd.date_range("2010-01-31", periods=3, freq="ME")
    F = pd.DataFrame({"x": [0.01, 0.02, 0.03], "y": [0.0, -0.01, 0.05]}, index=idx)
    W = pd.DataFrame({"x": [1.0, 0.5], "y": [0.0, -0.5]}, index=idx[:2])
    g, to = C.payoff(F, W)
    assert g.index.tolist() == list(idx[1:])
    assert g.tolist() == pytest.approx([0.02, 0.5 * 0.03 - 0.5 * 0.05])
    assert to.tolist() == pytest.approx([1.0, 1.0])

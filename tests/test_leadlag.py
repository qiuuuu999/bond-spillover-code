"""Correctness tests for src/leadlag.py (Phase 1). Run: pytest -q tests/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import leadlag as ll  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def toy_panel():
    """Two bonds. Bond A has a hole (no 2020-04 row); bond B is complete."""
    dates_a = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-05-31", "2020-06-30"])
    dates_b = pd.date_range("2020-01-31", "2020-06-30", freq="ME")
    rows = []
    for i, d in enumerate(dates_a):
        rows.append(dict(date=d, cusip="AAAAAA111", permno=1, market_value=1e8,
                         ret_exc_lead=0.01 * (i + 1), ret_texc_lead=0.001 * (i + 1),
                         **{"yield": 0.05}, duration=5.0, rating_group="IG+"))
    for i, d in enumerate(dates_b):
        rows.append(dict(date=d, cusip="BBBBBB222", permno=np.nan, market_value=2e8,
                         ret_exc_lead=-0.02 * (i + 1), ret_texc_lead=-0.002 * (i + 1),
                         **{"yield": 0.08}, duration=3.0, rating_group="SG"))
    df = pd.DataFrame(rows)
    df["permno"] = df["permno"].astype("Int64")
    return df


def simulate(T=1000, N=30, planted=0.2, seed=0, recv=19, send=29):
    """Portfolio returns with a common factor and one planted lead-lag link:
    r_{recv,t+1} += planted * r_{send,t}."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0.003, 0.02, T)
    e = rng.normal(0, 0.02, (T, N))
    R = 0.003 + f[:, None] * np.linspace(0.5, 1.5, N)[None, :] + e
    for t in range(T - 1):
        R[t + 1, recv] += planted * R[t, send]
    idx = pd.date_range("1950-01-31", periods=T, freq="ME")
    return pd.DataFrame(R, index=idx, columns=range(1, N + 1))


# ---------------------------------------------------------------------------
# 1. timing
# ---------------------------------------------------------------------------

def test_lag_of_lead_reconstructs_month_t_return_and_respects_gaps():
    d = ll.add_derived(toy_panel()).set_index(["cusip", "date"])
    a = d.loc["AAAAAA111"]
    # Feb row: return earned during Feb = lead stored on the Jan row
    assert a.loc["2020-02-29", "ret_exc_t_cal"] == pytest.approx(0.01)
    assert a.loc["2020-03-31", "ret_exc_t_cal"] == pytest.approx(0.02)
    # May row: April row is missing -> calendar lag must be NaN, never the March lead
    assert np.isnan(a.loc["2020-05-31", "ret_exc_t_cal"])
    # the row-shift version (Thesis ambiguity) does cross the gap: documents the difference
    assert a.loc["2020-05-31", "ret_exc_t_row"] == pytest.approx(0.03)
    assert a.loc["2020-06-30", "ret_exc_t_cal"] == pytest.approx(0.04)
    # first row has no lag
    assert np.isnan(a.loc["2020-01-31", "ret_exc_t_cal"])
    # issuer id falls back to cusip[:6] when permno missing
    assert d.loc["BBBBBB222", "issuer"].iloc[0] == "CBBBBBB"
    assert d.loc["AAAAAA111", "issuer"].iloc[0] == "P1"


def test_lag_matches_previous_lead_on_real_data_when_consecutive():
    df = ll.load_panel()
    prev_date = df.groupby("cusip")["date"].shift(1)
    consecutive = prev_date == df["date"] - pd.offsets.MonthEnd(1)
    prev_lead = df.groupby("cusip")["ret_exc_lead"].shift(1)
    a = df.loc[consecutive, "ret_exc_t_cal"]
    b = prev_lead[consecutive]
    assert ((a == b) | (a.isna() & b.isna())).all()
    # across gaps the calendar lag is always missing
    gap = prev_date.notna() & ~consecutive
    assert df.loc[gap, "ret_exc_t_cal"].isna().all()


def test_investable_timing_uses_same_row_lead_dated_next_month():
    b = ll.bond_panel(ll.Config(), ll.add_derived(toy_panel()))
    r = b[(b["key"] == "AAAAAA111") & (b["date"] == "2020-02-29")].iloc[0]
    assert r["ret"] == pytest.approx(0.02)                # lead on the Feb row
    assert r["ret_month"] == pd.Timestamp("2020-03-31")   # earned during March


def test_literal_timing_dates_return_in_sort_month():
    cfg = ll.Config(timing="literal_calendar")
    b = ll.bond_panel(cfg, ll.add_derived(toy_panel()))
    r = b[(b["key"] == "AAAAAA111") & (b["date"] == "2020-03-31")].iloc[0]
    assert r["ret"] == pytest.approx(0.02)
    assert r["ret_month"] == pd.Timestamp("2020-03-31")


def test_main_spec_keeps_extremes_and_drops_only_missing_yields():
    df = toy_panel()
    df.loc[0, "yield"] = -2.0      # bond A, Jan: broken negative yield
    df.loc[1, "yield"] = 1.5       # bond A, Feb: above 100%
    df.loc[2, "yield"] = np.nan    # bond A, Mar: missing
    df.loc[3, "ret_exc_lead"] = 2.0  # bond A, May: return above 100%
    d = ll.add_derived(df)
    b = ll.bond_panel(ll.Config(), d)
    a = b[b["key"] == "AAAAAA111"].set_index("date")
    assert pd.Timestamp("2020-03-31") not in a.index
    assert a.loc["2020-01-31", "flag_nonpos"] and a.loc["2020-02-29", "flag_gt1"]
    assert a.loc["2020-05-31", "flag_ret_gt1"] and a.loc["2020-05-31", "ret"] == 2.0  # not capped
    assert np.isnan(ll.bond_panel(ll.Config(max_ret=1.0), d).set_index(["key", "date"])
                    .loc[("AAAAAA111", pd.Timestamp("2020-05-31")), "ret"])
    old = ll.bond_panel(ll.Config(yield_filter="nonpositive"), d)
    assert len(b) - len(old) == 1                         # only the negative row differs
    assert len(ll.bond_panel(ll.Config(yield_filter="none", sort_var="duration"), d)) == len(b) + 1


# ---------------------------------------------------------------------------
# 2. portfolio formation
# ---------------------------------------------------------------------------

def test_equal_and_dense_ranking():
    rng = np.random.default_rng(1)
    vals = np.r_[np.round(rng.uniform(0.01, 0.10, 300), 4), [0.5, 1.0, 3.0]]
    b = pd.DataFrame({"date": pd.Timestamp("2020-01-31"), "sort": vals})
    eq = ll.assign_groups(b, ll.Config(n_port=10, ranking="equal"))
    assert eq.value_counts().max() - eq.value_counts().min() <= 1
    dn = ll.assign_groups(b, ll.Config(n_port=10, ranking="dense"))
    assert dn.min() == 1 and dn.max() == 10
    # groups are monotone in the value and ties share a group
    s = pd.DataFrame({"v": vals, "g": dn}).sort_values("v")
    assert s["g"].is_monotonic_increasing
    assert s.groupby("v")["g"].nunique().max() == 1
    # dense: the three outliers end up in the top group, not spread over groups
    assert (dn[-3:] == 10).all()


# ---------------------------------------------------------------------------
# 3. weights
# ---------------------------------------------------------------------------

def test_weights_sum_to_plus_one_and_minus_one():
    R = simulate(T=200)
    W = ll.strategy_weights(R, ll.Config(window=60))
    for v, w in W.items():
        pos = w.where(w > 0).sum(axis=1)
        neg = w.where(w < 0).sum(axis=1)
        assert np.allclose(pos, 1.0), v
        assert np.allclose(neg, -1.0), v
        assert np.allclose(w.sum(axis=1), 0.0), v


def test_weights_on_real_portfolios_sum_to_plus_one_minus_one():
    res = ll.run(ll.Config(window=60))
    for v, w in res.weights.items():
        assert np.allclose(w.where(w > 0).sum(axis=1), 1.0), v
        assert np.allclose(w.where(w < 0).sum(axis=1), -1.0), v


def test_normalize_keeps_signs():
    w = ll.normalize(np.array([0.3, -0.1, 0.1, -0.3, 0.0]))
    assert np.allclose(w, [0.75, -0.25, 0.25, -0.75, 0.0])


# ---------------------------------------------------------------------------
# 4. no look-ahead
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window,K", [(60, 1), (36, 3), (None, 1)])
def test_no_look_ahead(window, K):
    R = simulate(T=150)
    cfg = ll.Config(window=window, K=K)
    W0 = ll.strategy_weights(R, cfg)
    cut = R.index[100]
    R2 = R.copy()
    R2.loc[R2.index > cut] = 99.0        # destroy everything after the cut
    W1 = ll.strategy_weights(R2, cfg)
    for v in W0:
        a = W0[v].loc[W0[v].index <= cut]
        b = W1[v].loc[W1[v].index <= cut]
        pd.testing.assert_frame_equal(a, b)
    # first formation month needs `window` complete pairs: index window+K-1
    first = W0["D-Total"].index[0]
    expected = R.index[(window or cfg.min_window) + K - 1]
    assert first == expected


def test_training_window_is_strictly_before_payoff():
    """The payoff month of each position is K months after formation, and the
    estimation block for formation month t ends at t."""
    R = simulate(T=120)
    cfg = ll.Config(window=36, K=2)
    W = ll.strategy_weights(R, cfg, ["D-Total"])["D-Total"]
    p = ll.payoffs(R, W, cfg.K)
    pos = {d: i for i, d in enumerate(R.index)}
    for form, pay in zip(W.index, p.index):
        assert pos[pay] - pos[form] == 2


def test_real_oos_matches_thesis_window_for_120():
    res = ll.run(ll.Config(window=120), ["D-Total"])
    pnl = res.pnl["D-Total"]
    assert pnl.index.min() == pd.Timestamp("2012-09-30")
    assert pnl.index.max() == pd.Timestamp("2023-12-31")
    assert len(pnl) == 136


# ---------------------------------------------------------------------------
# 5. Avramov decomposition identity
# ---------------------------------------------------------------------------

def test_decomposition_adds_up():
    R = simulate(T=300, N=12, recv=5, send=11)
    d = ll.decomposition(R)
    eq11 = d["dynamic"] + d["static"] + d["alignment"]
    eq12 = d["own"] + d["spill"] + d["mixed"] + d["static"]
    assert eq11 == pytest.approx(d["total"], rel=1e-10)
    assert eq12 == pytest.approx(d["total"], rel=1e-10)


# ---------------------------------------------------------------------------
# 6. synthetic: planted lead-lag is recovered; none -> Sharpe ~ 0
# ---------------------------------------------------------------------------

def test_planted_lead_lag_is_recovered():
    R = simulate(T=1000, planted=0.2)
    est = ll.estimate(R.to_numpy(), 1)
    om = est["omega"]
    var_send = R[30].var()
    # regression-style coefficient of r_20,t+1 on r_30,t
    assert om[19, 29] / var_send == pytest.approx(0.2, abs=0.05)
    off = om - np.diag(np.diag(om))
    # the planted link is the largest off-diagonal element after removing the
    # common-factor part (centre each column, as Phi does)
    cen = off - off.mean(axis=0, keepdims=True)
    assert np.unravel_index(np.argmax(cen), cen.shape) == (19, 29)
    port = ll.Portfolios(R=R, n_bonds=None, members=None, n_filled=0, cost=None)
    # One planted link among 870 off-diagonal entries, estimated with noise and
    # spread over 30 positions: the expected Sharpe is modest but clearly > 0.
    res = ll.run(ll.Config(window=60), ["D-Cross", "Omega_offd"], port=port)
    for v in ["D-Cross", "Omega_offd"]:
        assert ll.sharpe(res.pnl[v]) > 0.2, v
        assert ll.newey_west_t(res.pnl[v].values, 6) > 2.0, v
    # receiver 20's position moves with transmitter 30's lagged return
    W = res.weights["Omega_offd"]
    assert np.corrcoef(W[20].values, R[30].reindex(W.index).values)[0, 1] > 0.5
    # with an expanding window (less estimation noise) the Sharpe rises
    res_x = ll.run(ll.Config(window=None, min_window=60), ["D-Cross"], port=port)
    assert ll.sharpe(res_x.pnl["D-Cross"]) > ll.sharpe(res.pnl["D-Cross"])


def test_no_lead_lag_gives_sharpe_near_zero():
    srs = {v: [] for v in ["D-Total", "D-Own", "D-Cross", "Omega", "Omega_offd"]}
    for seed in range(30):
        R = simulate(T=300, planted=0.0, seed=100 + seed)
        res = ll.run(ll.Config(window=60), list(srs),
                     port=ll.Portfolios(R=R, n_bonds=None, members=None, n_filled=0, cost=None))
        for v in srs:
            srs[v].append(ll.sharpe(res.pnl[v]))
    for v, s in srs.items():
        s = np.array(s)
        # mean over 30 null runs: standard error about 0.6/sqrt(30) ~ 0.11
        assert abs(s.mean()) < 0.3, (v, s.mean())


# ---------------------------------------------------------------------------
# 7. statistics helpers
# ---------------------------------------------------------------------------

def test_stats_helpers():
    x = pd.Series([0.01, -0.02, 0.03, -0.01, 0.02] * 20,
                  index=pd.date_range("2000-01-31", periods=100, freq="ME"))
    s = ll.stats(x)
    assert s["sharpe"] == pytest.approx(np.sqrt(12) * x.mean() / x.std())
    assert s["hit_rate"] == pytest.approx(0.6)
    assert s["max_dd"] <= 0
    assert s["sharpe_ci_lo"] < s["sharpe"] < s["sharpe_ci_hi"]
    # NW with zero lags equals the plain t-stat (ddof 0 version)
    t0 = ll.newey_west_t(x.values, 0)
    assert t0 == pytest.approx(x.mean() / (x.std(ddof=0) / np.sqrt(len(x))))

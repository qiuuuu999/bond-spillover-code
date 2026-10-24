"""Correctness tests for the Step 3 methods (src/step3/). Run: pytest -q tests/

No look-ahead: weights formed at the end of month t must not change when every
return earned after t and every characteristic dated after t is replaced by
noise. Plus timing checks on toy data and synthetic tests with a known answer.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "step3"))
import harness as h  # noqa: E402
import leadlag as ll  # noqa: E402

T0 = pd.Timestamp("2009-12-31")       # last formation month that must be unaffected
LAST = pd.Timestamp("2011-06-30")


@lru_cache(maxsize=1)
def raw_sg():
    df = pd.read_parquet(ll.PARQUET)
    return df[(df["date"] <= LAST)].reset_index(drop=True)


@lru_cache(maxsize=1)
def panels():
    """(original, perturbed) derived panels; perturbed = noise after T0."""
    raw = raw_sg()
    pert = raw.copy()
    rng = np.random.default_rng(1)
    fut_ret = pert["date"] >= T0          # *_lead on row t0 is earned in t0+1: future
    for c in ["ret_exc_lead", "ret_texc_lead"]:
        pert.loc[fut_ret, c] = rng.normal(0, 0.05, fut_ret.sum())
    fut = pert["date"] > T0
    for c in ["yield", "market_value", "duration"]:
        pert.loc[fut, c] = pert.loc[fut, c].sample(frac=1, random_state=2).to_numpy()
    return ll.add_derived(raw), ll.add_derived(pert)


def assert_same_until_t0(W1, W2, min_rows=6):
    a = W1[W1.index <= T0]
    b = W2[W2.index <= T0].reindex(index=a.index, columns=a.columns)
    assert len(a) >= min_rows
    np.testing.assert_allclose(a.fillna(0).to_numpy(), b.fillna(0).to_numpy(), atol=1e-12)
    # and the perturbation really changed later weights (the test has power)
    c = W1[W1.index > T0]
    d = W2[W2.index > T0].reindex(index=c.index, columns=c.columns)
    assert not np.allclose(c.fillna(0).to_numpy(), d.fillna(0).to_numpy())


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------

def test_holdout_is_locked_without_committed_winner():
    if h.winner_committed():
        pytest.skip("winner already committed")
    with pytest.raises(RuntimeError):
        h.panel("holdout")


def test_dev_panel_has_no_holdout_return():
    d = h.panel("dev")
    assert (d["date"] + pd.offsets.MonthEnd(1)).max() <= pd.Timestamp(h.DEV_END)


def test_bond_cost_charges_build_up_and_sales():
    idx = pd.to_datetime(["2010-01-31", "2010-02-28"])
    H = pd.DataFrame({"a": [0.5, 0.0], "b": [-0.5, -0.5], "c": [0.0, 0.5]}, index=idx)
    C = pd.DataFrame({"a": [0.004, np.nan], "b": [0.002, 0.002], "c": [np.nan, 0.004]}, index=idx)
    to, cost = h.bond_turnover_and_cost(h.Strat(pd.Series([0.0, 0.0], index=idx), H, C))
    assert to.tolist() == pytest.approx([1.0, 1.0])
    # month 2: sell a (last rate 40 bps) and buy c (40 bps)
    assert cost.tolist() == pytest.approx([0.5 * 0.004 + 0.5 * 0.002, 0.5 * 0.004 + 0.5 * 0.004])


# ---------------------------------------------------------------------------
# M1
# ---------------------------------------------------------------------------

def test_m1_no_look_ahead():
    import m1_liquidity as m1
    orig, pert = panels()
    for k in ["1", "5", "7"]:
        conf = m1.CONFIGS[k]
        R1, _ = m1.portfolios(orig, conf)
        R2, _ = m1.portfolios(pert, conf)
        W1, W2 = m1.weights(R1, conf, window=24), m1.weights(R2, conf, window=24)
        assert_same_until_t0(W1, W2)


def test_m1_trades_only_small_bonds_and_uses_large_signal():
    import m1_liquidity as m1
    conf = m1.CONFIGS["1"]
    rng = np.random.default_rng(0)
    T, n = 200, 10
    A = rng.normal(0, 0.02, (T, n))
    S, L = m1.legs(conf)
    for t in range(T - 1):                       # plant: small k follows large k
        A[t + 1, S] += 0.8 * A[t, L]
    R = pd.DataFrame(A, index=pd.date_range("1990-01-31", periods=T, freq="ME"), columns=range(1, n + 1))
    W = m1.weights(R, conf)
    assert np.allclose(W.iloc[:, L], 0)
    assert np.allclose(W.clip(lower=0).sum(axis=1), 1) and np.allclose(W.clip(upper=0).sum(axis=1), -1)
    assert ll.sharpe(ll.payoffs(R, W, 1)) > 1.0


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------

def toy_issuers(T=120, n_iss=60, lag_beta=0.0, seed=0):
    """Issuers with 3 SG bonds each. Bond 0 reacts to the issuer shock at once;
    bonds 1 and 2 also get lag_beta x last month's shock (a planted sibling effect)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=T, freq="ME")
    f = rng.normal(0, 0.03, (T + 1, n_iss))
    rows = []
    for g in range(n_iss):
        for j in range(3):
            for i, d in enumerate(dates):
                # *_lead on row i = return earned in month i+1
                r = (f[i + 1, g] if j == 0 else 0.3 * f[i + 1, g] + lag_beta * f[i, g]) + rng.normal(0, 0.01)
                rows.append(dict(date=d, cusip=f"{g:06d}{j}AA", permno=np.nan, market_value=(j + 1) * 1e8,
                                 ret_exc_lead=r, ret_texc_lead=r, **{"yield": 0.08 + 0.001 * g},
                                 duration=5.0, rating_group="SG"))
    df = pd.DataFrame(rows)
    df["permno"] = df["permno"].astype("Int64")
    return ll.add_derived(df)


def test_m2_signal_is_value_weighted_other_bonds_month_t():
    import m2_siblings as m2
    df = toy_issuers(T=6, n_iss=1)
    sig = m2.signals(df, m2.CONFIGS["1"]).set_index(["date", "key"])
    d = pd.Timestamp("2000-03-31")
    # returns earned in March = *_lead of the February rows
    r = df[df["date"] == pd.Timestamp("2000-02-29")].set_index("cusip")["ret_texc_lead"]
    k0, k1, k2 = "0000000AA", "0000001AA", "0000002AA"
    assert sig.loc[(d, k0), "signal"] == pytest.approx((2 * r[k1] + 3 * r[k2]) / 5)
    assert sig.loc[(d, k2), "signal"] == pytest.approx((1 * r[k0] + 2 * r[k1]) / 3)
    # payoff = return earned in April
    assert sig.loc[(d, k0), "ret"] == pytest.approx(df.set_index(["date", "cusip"]).loc[(d, k0), "ret_texc_lead"])
    lg = m2.signals(df, m2.CONFIGS["2"]).set_index(["date", "key"])
    assert lg.loc[(d, k2), "signal"] == pytest.approx(r[k1])      # largest OTHER bond
    assert lg.loc[(d, k0), "signal"] == pytest.approx(r[k2])


def test_m2_synthetic_planted_effect_found_and_null_is_flat():
    import m2_siblings as m2
    sr_planted = ll.sharpe(m2.strat(m2.signals(toy_issuers(lag_beta=0.5), m2.CONFIGS["1"]), m2.CONFIGS["1"]).gross)
    assert sr_planted > 2.0
    nulls = [ll.sharpe(m2.strat(m2.signals(toy_issuers(lag_beta=0.0, seed=s), m2.CONFIGS["1"]),
                                m2.CONFIGS["1"]).gross) for s in range(5)]
    assert abs(np.mean(nulls)) < 0.5


def test_m2_no_look_ahead():
    import m2_siblings as m2
    orig, pert = panels()
    for k in ["1", "2", "4", "5"]:
        conf = m2.CONFIGS[k]
        H = []
        for d in (orig, pert):
            s = m2.holdings(m2.signals(d, conf), conf)
            H.append(s.pivot_table(index="date", columns="key", values="h", aggfunc="sum"))
        # bonds held at t+1 depend on who has a return in t+1 (benchmark-v1 rule); compare
        # the target signal and group instead, which must be fully known at t
        S = [m2.signals(d, conf) for d in (orig, pert)]
        a = S[0][S[0]["date"] <= T0].set_index(["date", "key"])["signal"].sort_index()
        b = S[1][S[1]["date"] <= T0].set_index(["date", "key"])["signal"].sort_index()
        pd.testing.assert_series_equal(a, b)
        assert len(a) > 1000


# ---------------------------------------------------------------------------
# M3 and M5 (matrix methods on portfolio returns)
# ---------------------------------------------------------------------------

def random_RF(T=140, n=12, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-31", periods=T, freq="ME")
    F = pd.DataFrame(rng.normal(0, 0.02, (T, 5)), index=idx, columns=h.FIVE)
    R = pd.DataFrame(F.to_numpy() @ rng.normal(1, 0.3, (5, n)) + rng.normal(0, 0.02, (T, n)),
                     index=idx, columns=range(1, n + 1))
    return R, F


def perturb_after(X, t0, seed=9):
    Y = X.copy()
    m = Y.index > t0
    Y.loc[m] = np.random.default_rng(seed).normal(0, 0.05, (m.sum(), Y.shape[1]))
    return Y


def test_m3_no_look_ahead():
    import m3_residual as m3
    R, F = random_RF()
    t0 = R.index[100]
    for k, conf in m3.CONFIGS.items():
        Ff = m3.factor_frame(conf, F)
        W1 = m3.weights(R, Ff, conf)
        W2 = m3.weights(perturb_after(R, t0), None if Ff is None else perturb_after(Ff, t0), conf)
        np.testing.assert_allclose(W1[W1.index <= t0].to_numpy(), W2[W2.index <= t0].to_numpy(), atol=1e-12)
        assert not np.allclose(W1[W1.index > t0].to_numpy(), W2[W2.index > t0].to_numpy())


def test_m3_residuals_remove_factor_and_pcs():
    import m3_residual as m3
    R, F = random_RF()
    blk, Fb = R.to_numpy()[:61], F.to_numpy()[:61]
    E = m3.residualize(blk, Fb, {"remove": "5f"})
    X = np.column_stack([np.ones(61), Fb])
    # residuals (with intercept kept) are orthogonal to the demeaned factors
    assert np.allclose((Fb - Fb.mean(0)).T @ (E - E.mean(0)), 0, atol=1e-10)
    E1 = m3.residualize(blk, None, {"remove": "pc", "k": 1})
    _, _, Vt = np.linalg.svd(blk - blk.mean(0), full_matrices=False)
    assert np.allclose((E1 - E1.mean(0)) @ Vt[0], 0, atol=1e-10)
    assert np.allclose(E1.mean(0), blk.mean(0))


# ---------------------------------------------------------------------------
# M4
# ---------------------------------------------------------------------------

def planted_clusters(T=150, per=25, K=4, lead=0.0, seed=0):
    """K true clusters of issuers with their own factor; cluster 0 leads cluster 1."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.03, (T, K))
    for t in range(T - 1):
        f[t + 1, 1] += lead * f[t, 0]
    X = np.repeat(f, per, axis=1) + rng.normal(0, 0.02, (T, K * per))
    truth = np.repeat(np.arange(K), per)
    idx = pd.date_range("1990-01-31", periods=T, freq="ME")
    return pd.DataFrame(X, index=idx, columns=[f"I{j:03d}" for j in range(K * per)]), truth


def test_m4_recovers_planted_clusters_and_k():
    import m4_clusters as m4
    from sklearn.metrics import adjusted_rand_score
    IR, truth = planted_clusters()
    lab, K = m4.cluster(IR.to_numpy()[:61], m4.CONFIGS["1"])
    assert K == 4
    assert adjusted_rand_score(truth, lab) > 0.95


def test_m4_planted_cluster_lead_lag_earns_and_null_does_not():
    import m4_clusters as m4
    IR, _ = planted_clusters(T=400, lead=0.8)
    _, g = m4.strategy(IR, m4.CONFIGS["1"])
    assert ll.sharpe(g) > 1.0
    nulls = [ll.sharpe(m4.strategy(planted_clusters(T=400, lead=0.0, seed=s)[0], m4.CONFIGS["2"])[1])
             for s in range(3)]
    assert abs(np.mean(nulls)) < 0.5


def test_m4_no_look_ahead():
    import m4_clusters as m4
    orig, pert = panels()
    for k in ["1", "3", "7"]:
        conf = {**m4.CONFIGS[k], "every": 6}
        out = []
        for d in (orig, pert):
            IR, _ = m4.issuer_returns(d)
            plans, _ = m4.strategy(IR, conf, window=48)
            out.append(plans)
        early = [t for t in out[0] if t <= T0]
        assert len(early) >= 6
        for t in early:
            l1, w1, _ = out[0][t]
            l2, w2, _ = out[1][t]
            pd.testing.assert_series_equal(l1, l2)
            np.testing.assert_allclose(w1, w2, atol=1e-12)
        late = [t for t in out[0] if t > T0]
        assert any(not np.allclose(out[0][t][1], out[1][t][1]) for t in late if len(out[0][t][1]) == len(out[1][t][1]))


def test_m5_no_look_ahead():
    import m5_clean as m5
    R, _ = random_RF(n=30)
    t0 = R.index[100]
    for k, conf in m5.CONFIGS.items():
        conf = {**conf}
        W1, W2 = m5.weights(R, conf), m5.weights(perturb_after(R, t0), conf)
        np.testing.assert_allclose(W1[W1.index <= t0].to_numpy(), W2[W2.index <= t0].to_numpy(), atol=1e-12)
        assert not np.allclose(W1[W1.index > t0].to_numpy(), W2[W2.index > t0].to_numpy())


def test_m5_t_stats_match_ols_and_filter_recovers_planted_link():
    import m5_clean as m5
    import statsmodels.api as sm
    rng = np.random.default_rng(3)
    blk = rng.normal(0, 0.02, (61, 5))
    blk[1:, 2] += 0.9 * blk[:-1, 4]
    t = m5.t_stats(blk)
    fit = sm.OLS(blk[1:, 2], sm.add_constant(blk[:-1, 4])).fit()
    assert t[2, 4] == pytest.approx(fit.tvalues[1], rel=1e-8)
    assert abs(t[2, 4]) > 5


def test_m5_partial_adjustment_cuts_turnover():
    import m5_clean as m5
    R, _ = random_RF(n=30)
    to = {k: ll.portfolio_turnover(m5.weights(R, m5.CONFIGS[k])).iloc[1:].mean() for k in ["1", "2"]}
    assert to["1"] < to["2"]

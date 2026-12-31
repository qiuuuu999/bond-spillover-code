"""Benchmark comparison table: every strategy scored with the same measures, the same
test months (2012-09 .. 2023-12) and the same trading rule.

Rows
1. Zero forecast (Thesis): forecast 0 for every bond -> demeaned forecast 0 -> no position.
2. Rating moving average (Thesis Sec. 3.3, eq. 2): forecast for month t = mean of the
   equal-weighted rating-portfolio return over months t-W..t-1, W = 240 (expanding
   before 240 months exist). Traded on the 3 rating portfolios.
3. Thesis lead-lag D-Total, original (literal same-month yield sort, W = 120).
4. Thesis lead-lag D-Total, timing fixed (yield at end of t, return in t+1), else identical.
5. Avramov Pi (full strategy): dense ranking, rolling 60, investable timing.

Trading rule (all forecast rows): demean the forecasts across the N portfolios, long the
positive, short the negative, scale longs to +1 and shorts to -1 (leadlag.normalize).
Returns: ret_exc_lead (over the 1-month T-bill). All bonds, nothing filtered.

Usage: python src/benchmark_table.py   (prints the main tables)
       write_outputs(build())         (writes results/tables/benchmark_*.csv and benchmark_table.tex)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import leadlag as ll
from common import RESULTS

TEST = ("2012-09-30", "2023-12-31")
RET = "ret_exc_lead"
W_RATING = 240
NW_LAGS = 6
RATINGS = ["IG+", "IG-", "SG"]
MOS = pd.offsets.MonthEnd

ROWS = {
    "zero": "1. Zero forecast",
    "rating": "2. Rating moving average (W=240)",
    "thesis_orig": "3. Thesis lead-lag, original timing",
    "thesis_fixed": "4. Thesis lead-lag, timing fixed",
    "avramov": "5. Avramov spillover (Π)",
}

CFG_THESIS_ORIG = ll.Config(timing="literal_calendar", sort_universe="all", yield_filter="none", window=120)
CFG_THESIS_FIXED = ll.config_with(CFG_THESIS_ORIG, timing="investable")
CFG_AVRAMOV = ll.Config(ranking="dense", window=60)


def test_months() -> pd.DatetimeIndex:
    return pd.date_range(TEST[0], TEST[1], freq="ME")


# ---------------------------------------------------------------------------
# Rating moving-average benchmark
# ---------------------------------------------------------------------------

def rating_portfolios(df: pd.DataFrame | None = None):
    """Equal-weighted rating-group returns, indexed by the month the return is EARNED.

    The rating used is the one on the row dated t-1 (known before month t starts),
    and the return is that row's ret_exc_lead (earned during month t).
    Returns (R: month x rating, n: month x rating bond counts).
    """
    df = ll.load_panel() if df is None else df
    d = df[df[RET].notna()]
    key = [d["date"] + MOS(1), d["rating_group"].astype(str)]
    R = d.groupby(key)[RET].mean().unstack()[RATINGS]
    n = d.groupby(key)[RET].size().unstack()[RATINGS]
    full = pd.date_range(R.index.min(), R.index.max(), freq="ME")
    R, n = R.reindex(full), n.reindex(full)
    R.index.name = n.index.name = "ret_month"
    return R, n


def rating_forecast(R: pd.DataFrame, W: int = W_RATING):
    """Row t = (1/W) sum_{s=1..W} R_{t-s}; uses only months strictly before t.

    Before W months of history exist, the mean is over all available past months
    (expanding window). Also returns the number of past months used per row.
    """
    past = R.shift(1)                                   # row t holds R_{t-1}
    f = past.rolling(W, min_periods=1).mean()
    n_used = past.notna().rolling(W, min_periods=1).sum().min(axis=1)
    return f, n_used


def rating_strategy(R: pd.DataFrame, f: pd.DataFrame):
    """Weights at month t from forecasts f_t, payoff w_t' R_t. Index = payoff month."""
    W = pd.DataFrame([ll.normalize((row - row.mean()).to_numpy()) for _, row in f.iterrows()],
                     index=f.index, columns=f.columns)
    pnl = (W * R).sum(axis=1, min_count=1)
    return W, pnl


# ---------------------------------------------------------------------------
# Lead-lag rows (existing replication code, unchanged)
# ---------------------------------------------------------------------------

def leadlag_pnl(cfg: ll.Config, variant: str) -> pd.Series:
    return ll.run(cfg, [variant]).pnl[variant]


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def measures(r: pd.Series, sr_bench: float | None) -> dict:
    r = r.astype(float)
    T = len(r)
    m, sd = r.mean(), r.std(ddof=1)
    sr = m / sd * np.sqrt(12) if sd > 0 else 0.0        # monthly data -> sqrt(12)
    t = m / (sd / np.sqrt(T)) if sd > 0 else 0.0
    t_nw = ll.newey_west_t(r.to_numpy(), NW_LAGS) if sd > 0 else 0.0
    return {
        "Sharpe (ann.)": sr,
        "Mean monthly %": 100 * m,
        "t-stat": t,
        f"NW t-stat ({NW_LAGS} lags)": t_nw,
        "Hit rate %": 100 * (r > 0).mean(),
        "Δ Sharpe vs rating MA": sr - sr_bench if sr_bench is not None else np.nan,
        "$100 grows to": 100 * np.prod(1 + r.to_numpy()),
        "Worst month %": 100 * r.min(),
        "Months": T,
    }


# ---------------------------------------------------------------------------
# Additional definitions: NW t with S = ceil(1.3 sqrt(T)), fixed-b
# critical values, Delta-Sharpe tests, log growth, drawdown, calendar-year Sharpe
# ---------------------------------------------------------------------------

BOOT_BLOCK = 6          # circular block length in months (~T^(1/3) = 5.1, rounded up to 6)
BOOT_N = 10_000         # bootstrap resamples
BOOT_SEED = 20261105


def james_bandwidth(T: int) -> int:
    return int(np.ceil(1.3 * np.sqrt(T)))


def nw_t_james(x) -> float:
    """t-stat of the mean with Newey-West / Bartlett long-run variance.

    Bandwidth S = ceil(1.3 sqrt(T)); weights k(j/S) = 1 - j/S for j = 1..S-1
    (Kiefer-Vogelsang convention, the one their fixed-b critical values assume);
    autocovariances divided by T; no small-sample factor.
    """
    x = np.asarray(x, float)
    T = len(x)
    S = james_bandwidth(T)
    e = x - x.mean()
    lrv = e @ e / T
    for j in range(1, S):
        lrv += 2 * (1 - j / S) * (e[j:] @ e[:-j]) / T
    if lrv <= 0:
        return 0.0
    return float(x.mean() / np.sqrt(lrv / T))


def kv_fixed_b_cv(b: float) -> float:
    """Kiefer-Vogelsang (2005) fixed-b critical value, Bartlett kernel, two-sided 5%
    t-test (97.5% quantile): 1.9600 + 2.9694 b + 0.4160 b^2 - 0.5324 b^3."""
    return 1.9600 + 2.9694 * b + 0.4160 * b ** 2 - 0.5324 * b ** 3


def simulate_fixed_b_cv(T: int, b: float, reps: int = 20_000, seed: int = 0) -> float:
    """Monte Carlo check of the fixed-b critical value: 95% quantile of |t| for iid
    N(0,1) data of length T, using the same estimator with S = round(b T)."""
    rng = np.random.default_rng(seed)
    S = max(1, int(round(b * T)))
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    K = np.clip(1 - lag / S, 0, None)
    x = rng.standard_normal((reps, T))
    e = x - x.mean(axis=1, keepdims=True)
    lrv = np.einsum("ij,ij->i", e @ K, e) / T
    t = np.sqrt(T) * x.mean(axis=1) / np.sqrt(lrv)
    return float(np.quantile(np.abs(t), 0.95))


def log_growth(r) -> float:
    """Annualised log growth G = (12/T) sum log(1 + r_t)."""
    r = np.asarray(r, float)
    return float(12 / len(r) * np.log1p(r).sum())


def max_drawdown_value(r) -> float:
    """max_t (1 - V_t / max_{s<=t} V_s), V_0 = 100 included in the running max."""
    V = 100 * np.concatenate([[1.0], np.cumprod(1 + np.asarray(r, float))])
    return float(np.max(1 - V / np.maximum.accumulate(V)))


def _sr(x) -> float:
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * np.sqrt(12)) if sd > 0 else 0.0


def calendar_year_sharpe(r: pd.Series) -> tuple[float, pd.Series]:
    """Sharpe (sqrt(12)) per calendar year, and their equal-weight average.
    2012 has only 4 test months (Sep-Dec) and is included as its own year."""
    by = r.groupby(r.index.year).apply(lambda x: _sr(x.to_numpy()))
    return float(by.mean()), by


def paired_block_bootstrap(ra, rb, L: int = BOOT_BLOCK, B: int = BOOT_N, seed: int = BOOT_SEED):
    """Paired circular block bootstrap of Delta Sharpe = SR(a) - SR(b).

    The same resampled months are used for both series. Two-sided p-value for
    H0: Delta = 0 from the centred bootstrap distribution:
    p = share of |Delta* - Delta| >= |Delta|. Also a 95% percentile interval.
    """
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    T = len(ra)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(B, nb))
    idx = ((starts[:, :, None] + np.arange(L)) % T).reshape(B, -1)[:, :T]

    def sr_rows(M):
        sd = M.std(axis=1, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(sd > 0, M.mean(axis=1) / sd * np.sqrt(12), 0.0)
        return s

    d_obs = _sr(ra) - _sr(rb)
    d_star = sr_rows(ra[idx]) - sr_rows(rb[idx])
    p = float(np.mean(np.abs(d_star - d_obs) >= abs(d_obs)))
    lo, hi = np.quantile(d_star, [0.025, 0.975])
    return {"delta": d_obs, "p": p, "ci_lo": float(lo), "ci_hi": float(hi)}


def _qs(x):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = x != 0
    z = 6 * np.pi * x[nz] / 5
    out[nz] = 25 / (12 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def hac_prewhitened_qs(y: np.ndarray) -> np.ndarray:
    """Andrews-Monahan (1992) HAC: VAR(1) prewhitening, QS kernel, Andrews (1991)
    AR(1) plug-in bandwidth, recolouring. This is the HAC choice of Ledoit & Wolf (2008)."""
    y = y - y.mean(axis=0)
    Y1, Y0 = y[1:], y[:-1]
    A = np.linalg.lstsq(Y0, Y1, rcond=None)[0].T            # y_t = A y_{t-1} + u_t
    U, s, Vt = np.linalg.svd(A)
    if s.max() > 0.97:                                       # Andrews-Monahan eigenvalue cap
        A = U @ np.diag(np.minimum(s, 0.97)) @ Vt
    u = Y1 - Y0 @ A.T
    n, k = u.shape
    num = den = 0.0
    for a in range(k):
        ua = u[:, a]
        rho = (ua[1:] @ ua[:-1]) / (ua[:-1] @ ua[:-1])
        s2 = np.mean((ua[1:] - rho * ua[:-1]) ** 2)
        num += 4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8
        den += s2 ** 2 / (1 - rho) ** 4
    bw = 1.3221 * (num / den * n) ** 0.2
    psi = u.T @ u / n
    w = _qs(np.arange(1, n) / bw)
    for j in range(1, n):
        G = u[j:].T @ u[:-j] / n
        psi += w[j - 1] * (G + G.T)
    D = np.linalg.inv(np.eye(k) - A)
    return D @ psi @ D.T


def ledoit_wolf_test(ra, rb) -> dict:
    """Ledoit & Wolf (2008) HAC test of SR(a) = SR(b) (delta method on first and
    second moments). Sharpe here uses the population std (as in the paper), so the
    Delta can differ slightly from the ddof=1 Delta in the main table."""
    ra, rb = np.asarray(ra, float), np.asarray(rb, float)
    T = len(ra)
    ma, mb, ga, gb = ra.mean(), rb.mean(), (ra ** 2).mean(), (rb ** 2).mean()
    va, vb = ga - ma ** 2, gb - mb ** 2
    if va <= 0 or vb <= 0:
        return {"delta": np.nan, "se": np.nan, "p": np.nan}
    y = np.column_stack([ra - ma, rb - mb, ra ** 2 - ga, rb ** 2 - gb])
    psi = hac_prewhitened_qs(y)
    grad = np.array([ga / va ** 1.5, -gb / vb ** 1.5, -ma / (2 * va ** 1.5), mb / (2 * vb ** 1.5)])
    se = np.sqrt(grad @ psi @ grad / T)
    delta = ma / np.sqrt(va) - mb / np.sqrt(vb)
    from math import erf, sqrt
    z = abs(delta / se)
    p = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
    return {"delta": float(delta * np.sqrt(12)), "se": float(se * np.sqrt(12)), "p": float(p)}


def james_measures(r: pd.Series) -> dict:
    r = r.astype(float)
    T = len(r)
    S = james_bandwidth(T)
    cv = kv_fixed_b_cv(S / T)
    t = nw_t_james(r.to_numpy())
    avg_year, _ = calendar_year_sharpe(r)
    return {
        f"NW t (S={S})": t,
        "Passes fixed-b 5%": "yes" if abs(t) > cv else "no",
        "Log growth G % p.a.": 100 * log_growth(r),
        "Max drawdown %": 100 * max_drawdown_value(r),
        "Avg calendar-year Sharpe": avg_year,
    }


def vs_benchmark(pnl: pd.DataFrame, bench: str = "rating") -> pd.DataFrame:
    rb = pnl[bench].to_numpy()
    T = len(rb)
    S = james_bandwidth(T)
    cv = kv_fixed_b_cv(S / T)
    rows = {}
    for k in pnl.columns:
        if k == bench:
            continue
        ra = pnl[k].to_numpy()
        d = ra - rb
        t = nw_t_james(d)
        bs = paired_block_bootstrap(ra, rb)
        lw = ledoit_wolf_test(ra, rb)
        rows[ROWS[k]] = {
            "Δ Sharpe": bs["delta"],
            "Mean d %/mo": 100 * d.mean(),
            f"NW t(d) (S={S})": t,
            "Passes fixed-b 5%": "yes" if abs(t) > cv else "no",
            f"Bootstrap p (L={BOOT_BLOCK})": bs["p"],
            "Bootstrap 95% CI lo": bs["ci_lo"],
            "Bootstrap 95% CI hi": bs["ci_hi"],
            "LW Δ Sharpe": lw["delta"],
            "LW se": lw["se"],
            "LW p": lw["p"],
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# the thesis's forecast combinations (Mean-C, Median-C): numbers copied from the thesis's
# thesis, NOT reproduced. Printed page numbers; tables are images in the PDF.
# ---------------------------------------------------------------------------

THESIS_COMBOS = pd.DataFrame([
    # spec, model, split, n_obs, R2 vs rating MA %, corr, R2 vs zero (as printed), MSPE model, MSPE bench, source
    ("baseline", "MeanC", "All", 203104, -5.6263, -0.0366, -0.0681, 0.0014, 0.0013, "Fig. 1 / Table 2, p. 9-10"),
    ("baseline", "MeanC", "IG", 166269, -9.8494, -0.1180, -0.1277, 0.0008, 0.0008, "Fig. 1 / Table 2, p. 9-10"),
    ("baseline", "MeanC", "NIG", 36835, -1.8022, 0.0523, -0.0156, 0.0039, 0.0038, "Fig. 1 / Table 2, p. 9-10"),
    ("baseline", "MedianC", "All", 203104, -2.9303, 0.0013, -0.0408, 0.0014, 0.0013, "Fig. 1 / Table 2, p. 9-10"),
    ("baseline", "MedianC", "IG", 166269, -5.0270, -0.0511, -0.0782, 0.0008, 0.0008, "Fig. 1 / Table 2, p. 9-10"),
    ("baseline", "MedianC", "NIG", 36835, -1.0318, 0.0574, -0.0080, 0.0038, 0.0038, "Fig. 1 / Table 2, p. 9-10"),
    ("all factors", "MeanC", "All", 203104, -20.5258, -0.0356, -0.2187, 0.0016, 0.0013, "Fig. 3-4, p. 12-13"),
    ("all factors", "MeanC", "IG", 166269, -36.2460, -0.1007, -0.3987, 0.0010, 0.0008, "Fig. 3, 5, p. 12-13"),
    ("all factors", "MeanC", "NIG", 36835, -6.2911, 0.0562, -0.0604, 0.0040, 0.0038, "Fig. 3, 6, p. 12-14"),
    ("all factors", "MedianC", "All", 203104, -11.4872, -0.0648, -0.1273, 0.0015, 0.0013, "Fig. 3-4, p. 12-13"),
    ("all factors", "MedianC", "IG", 166269, -20.9523, -0.1374, -0.2417, 0.0009, 0.0008, "Fig. 3, 5, p. 12-13"),
    ("all factors", "MedianC", "NIG", 36835, -2.9165, 0.0354, -0.0268, 0.0039, 0.0038, "Fig. 3, 6, p. 12-14"),
], columns=["spec", "model", "split", "n_obs", "R2 vs rating MA %", "corr", "R2 vs zero (as printed)",
            "MSPE model", "MSPE bench", "source"])

THESIS_COMBOS_FMB = pd.DataFrame([
    # spec, model, months, NW lags, mean monthly R2_OOS,t, NW se, NW t, source
    ("baseline", "MedianC", 125, 4, -0.0198, 0.0196, -1.0074, "Table 3, p. 11"),
    ("baseline", "MeanC", 125, 4, -0.0356, 0.0276, -1.2933, "Table 3, p. 11"),
    ("all factors", "MedianC", 125, 4, -0.0739, 0.0322, -2.2912, "Fig. 7, p. 14"),
    ("all factors", "MeanC", 125, 4, -0.1253, 0.0497, -2.5202, "Fig. 7, p. 14"),
], columns=["spec", "model", "months", "NW lags", "mean R2_OOS,t", "NW se", "NW t", "source"])


def thesis_implied_benchmark_r2(c: pd.DataFrame = THESIS_COMBOS) -> pd.Series:
    """DERIVED by us, not printed by the thesis: the rating benchmark's R2 vs zero implied
    by the thesis's two printed R2s, assuming 'r2_vs_zero' is a fraction and 'r2_oos_pct' a
    percent: MSPE_b / MSPE_0 = (1 - R2_zero) / (1 - R2_bench) -> R2_b,zero = 1 - that."""
    return 100 * (1 - (1 - c["R2 vs zero (as printed)"]) / (1 - c["R2 vs rating MA %"] / 100))


# ---------------------------------------------------------------------------
# Avramov 2016-03 diagnostic (does not change any result)
# ---------------------------------------------------------------------------

def avramov_month_diagnostic(month: str = "2016-03-31"):
    """Weights formed at the end of the previous month, group returns and bond counts
    in `month`, plus bond-level detail for the three highest-yield groups."""
    res = ll.run(CFG_AVRAMOV, ["Pi"])
    p = pd.Timestamp(month)
    t = p - MOS(1)
    R, W = res.port.R, res.weights["Pi"]
    g = pd.DataFrame({"weight (formed end of prev. month)": W.loc[t],
                      "group return prev. month (signal)": R.loc[t],
                      "group return this month": R.loc[p],
                      "bonds this month": res.port.n_bonds.loc[p].astype(int)})
    g["contribution"] = g.iloc[:, 0] * g["group return this month"]
    df = ll.load_panel()
    row = df[df["date"] == t].set_index("cusip")
    m = res.port.members
    m = m[m["ret_month"] == p].join(row[["yield", "duration", "market_value", "issuer", "ret_exc_t_cal", RET]], on="key")
    last = df.groupby("cusip")["date"].max()
    m["last row in panel"] = m["key"].map(last)
    m["leaves panel after this month"] = m["last row in panel"] == t
    wt = W.loc[t]
    rcap = m[m[RET] <= 1].groupby("group")[RET].mean().reindex(wt.index)
    diag = {"pnl": float(res.pnl.loc[p, "Pi"]),
            "pnl if bonds with return > 100% are dropped (weights unchanged)": float((wt * rcap).sum()),
            "worst 5 months of the full Avramov OOS": res.pnl["Pi"].nsmallest(5)}
    return g, m, diag


def build():
    """All series and tables. Returns a dict."""
    months = test_months()
    out = {"months": months}

    # row 2: rating benchmark
    Rr, nr = rating_portfolios()
    f, n_used = rating_forecast(Rr)
    Wr, pnl_r = rating_strategy(Rr, f)
    out.update(Rr=Rr, n_rating=nr, f_rating=f, n_used=n_used, W_rating=Wr)

    pnl = pd.DataFrame(index=months)
    pnl["zero"] = 0.0
    pnl["rating"] = pnl_r.reindex(months)
    pnl["thesis_orig"] = leadlag_pnl(CFG_THESIS_ORIG, "D-Total").reindex(months)
    pnl["thesis_fixed"] = leadlag_pnl(CFG_THESIS_FIXED, "D-Total").reindex(months)
    pnl["avramov"] = leadlag_pnl(CFG_AVRAMOV, "Pi").reindex(months)
    assert pnl.notna().all().all(), "a strategy is missing a test month"
    assert len(pnl) == 136
    out["pnl"] = pnl

    sr_bench = measures(pnl["rating"], None)["Sharpe (ann.)"]
    tab = pd.DataFrame({ROWS[k]: measures(pnl[k], sr_bench) for k in pnl}).T
    zero = ROWS["zero"]                                 # no position -> all trading measures 0
    for c in ["Sharpe (ann.)", "Mean monthly %", "t-stat", f"NW t-stat ({NW_LAGS} lags)", "Hit rate %", "Worst month %"]:
        tab.loc[zero, c] = 0.0
    tab.loc[zero, "Δ Sharpe vs rating MA"] = -sr_bench
    tab["Months"] = tab["Months"].astype(int)
    tab["Below -100%?"] = ["yes" if (pnl[k] < -1).any() else "no" for k in pnl]
    out["table"] = tab

    # Additional definitions: new columns, existing ones unchanged
    jm = pd.DataFrame({ROWS[k]: james_measures(pnl[k]) for k in pnl}).T
    T = len(pnl)
    out["S"], out["b"] = james_bandwidth(T), james_bandwidth(T) / T
    out["cv"] = kv_fixed_b_cv(out["b"])
    out["table_james"] = jm
    out["year_sharpe"] = pd.DataFrame({k: calendar_year_sharpe(pnl[k])[1] for k in pnl})
    out["vs_rating"] = vs_benchmark(pnl)

    # forecast accuracy, pooled bond-months in the test period (Thesis eq. 3)
    df = ll.load_panel()
    b = df.loc[df[RET].notna(), ["date", "rating_group", RET]].copy()
    b["ret_month"] = b["date"] + MOS(1)
    b = b[b["ret_month"].isin(months)]
    fl = f.stack().rename("f").reset_index()
    fl.columns = ["ret_month", "rating_group", "f"]
    b["rating_group"] = b["rating_group"].astype(str)
    b = b.merge(fl, on=["ret_month", "rating_group"], how="left")
    assert b["f"].notna().all()
    y = b[RET].to_numpy()
    mspe_zero = np.mean(y ** 2)
    mspe_rating = np.mean((y - b["f"].to_numpy()) ** 2)
    acc = pd.DataFrame({
        "MSPE (x 10^4)": [1e4 * mspe_zero, 1e4 * mspe_rating],
        "R² OOS vs zero %": [np.nan, 100 * (1 - mspe_rating / mspe_zero)],
        "Bond-months": [len(y), len(y)],
    }, index=[ROWS["zero"], ROWS["rating"]])
    out["accuracy"] = acc
    out["bond_months"] = b

    # rating benchmark: how many test months use fewer than W past months
    nu = n_used.reindex(months)
    out["expanding_months"] = int((nu < W_RATING).sum())
    out["n_used_range"] = (int(nu.min()), int(nu.max()))
    out["first_full_month"] = nu[nu >= W_RATING].index.min()
    return out


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------

def to_latex(tab: pd.DataFrame, acc: pd.DataFrame) -> str:
    def esc(s):
        return (s.replace("%", r"\%").replace("$", r"\$").replace("Π", r"$\Pi$")
                 .replace("Δ", r"$\Delta$").replace("²", r"$^2$"))

    cols = ["Sharpe (ann.)", "Mean monthly %", "t-stat", f"NW t-stat ({NW_LAGS} lags)",
            "Hit rate %", "Δ Sharpe vs rating MA", "$100 grows to"]
    head = [r"Sharpe", r"Mean (\%/mo)", r"$t$", rf"NW $t$ ({NW_LAGS})", r"Hit rate (\%)",
            r"$\Delta$ Sharpe", r"\$100 $\to$"]
    fmt = ["{:.2f}", "{:.3f}", "{:.2f}", "{:.2f}", "{:.1f}", "{:+.2f}", "{:.1f}"]
    L = [r"% requires \usepackage{booktabs}",
         r"\begin{table}[htbp]\centering\small",
         r"\caption{Benchmark comparison, test period 2012-09 to 2023-12 (136 months)}",
         r"\label{tab:benchmark}",
         r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Strategy & " + " & ".join(head) + r" \\", r"\midrule"]
    for name, row in tab.iterrows():
        cells = [f.format(row[c]) for c, f in zip(cols, fmt)]
        cells = [("$" + x.replace("-", "-") + "$") if x.startswith(("-", "+")) else x for x in cells]
        L.append(esc(name) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\footnotesize Monthly excess returns over the 1-month T-bill "
          r"(\texttt{ret\_exc\_lead}). Sharpe $=$ mean/std $\times\sqrt{12}$. $t=$ mean/(std/$\sqrt{T}$); "
          rf"NW $t$ uses Newey--West with {NW_LAGS} lags. Hit rate $=$ share of months with strategy return $>0$. "
          r"$\Delta$ Sharpe is relative to the rating moving-average benchmark. \$100 $\to$ is "
          r"$100\prod_t(1+r_t)$. Every forecast is demeaned across portfolios each month; long positive, "
          r"short negative, longs scaled to $+1$ and shorts to $-1$. The zero forecast holds no position.}",
          r"\end{table}", "",
          r"\begin{table}[htbp]\centering\small",
          r"\caption{Forecast accuracy, pooled bond-months, 2012-09 to 2023-12}",
          r"\label{tab:benchmark_accuracy}",
          r"\begin{tabular}{lrrr}", r"\toprule",
          r"Forecast & MSPE ($\times 10^4$) & $R^2_{OOS}$ vs zero (\%) & Bond-months \\", r"\midrule"]
    for name, row in acc.iterrows():
        r2 = "--" if np.isnan(row.iloc[1]) else f"${row.iloc[1]:.3f}$"
        L.append(f"{esc(name)} & {row.iloc[0]:.3f} & {r2} & {int(row.iloc[2]):,} \\\\".replace(",", "{,}"))
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\footnotesize MSPE $=\frac{1}{N}\sum_{i,t}(y_{i,t}-\hat y_{i,t})^2$; "
          r"$R^2_{OOS}=1-\mathrm{MSPE}_{\mathrm{rating}}/\mathrm{MSPE}_{\mathrm{zero}}$.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def _num(x, f):
    s = f.format(x)
    return f"${s}$" if s.startswith(("-", "+")) else s


def latex_james(jm: pd.DataFrame, tab: pd.DataFrame, S: int, cv: float) -> str:
    t_col = f"NW t (S={S})"
    L = [r"\begin{table}[htbp]\centering\small",
         r"\caption{Benchmark comparison, additional measures (same 136 months)}",
         r"\label{tab:benchmark_james}",
         r"\begin{tabular}{lrrrrr}", r"\toprule",
         rf"Strategy & NW $t$ ($S={S}$) & Log growth $G$ (\% p.a.) & Max drawdown (\%) & Sharpe ($\sqrt{{12}}$) & Avg.\ calendar-year Sharpe \\",
         r"\midrule"]
    for name, row in jm.iterrows():
        star = "$^{*}$" if row["Passes fixed-b 5%"] == "yes" else ""
        L.append(f"{_esc(name)} & {_num(row[t_col], '{:.2f}')}{star} & {_num(row['Log growth G % p.a.'], '{:.2f}')} & "
                 f"{row['Max drawdown %']:.1f} & {_num(tab.loc[name, 'Sharpe (ann.)'], '{:.2f}')} & "
                 f"{_num(row['Avg calendar-year Sharpe'], '{:.2f}')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\footnotesize NW $t$: Newey--West, Bartlett kernel $k(j/S)=1-j/S$, "
          rf"$S=\lceil 1.3\sqrt{{T}}\rceil={S}$, autocovariances divided by $T$, no small-sample factor. "
          rf"$^{{*}}$: $|t|$ exceeds the Kiefer--Vogelsang fixed-$b$ two-sided 5\% critical value {cv:.3f} "
          rf"($b=S/T={S}/136$). $G=(12/T)\sum_t\log(1+r_t)$. Max drawdown $=\max_t(1-V_t/\max_{{s\le t}}V_s)$ with $V_0=100$. "
          r"100\% of capital is invested each month; no monthly return is below $-100\%$. "
          r"Avg.\ calendar-year Sharpe (robustness only): Sharpe ($\sqrt{12}$) within each calendar year, "
          r"equal-weighted over 2012--2023; 2012 has 4 months.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def latex_vs_rating(vs: pd.DataFrame, S: int, cv: float) -> str:
    t_col = f"NW t(d) (S={S})"
    p_col = f"Bootstrap p (L={BOOT_BLOCK})"
    L = [r"\begin{table}[htbp]\centering\small",
         r"\caption{Each strategy against the rating moving-average benchmark}",
         r"\label{tab:benchmark_vs_rating}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         rf"Strategy & $\Delta$ Sharpe & Mean $d_t$ (\%/mo) & NW $t(d)$ ($S={S}$) & Bootstrap $p$ & Bootstrap 95\% CI & LW (2008) $p$ \\",
         r"\midrule"]
    for name, row in vs.iterrows():
        star = "$^{*}$" if row["Passes fixed-b 5%"] == "yes" else ""
        lw = "--" if pd.isna(row["LW p"]) else f"{row['LW p']:.3f}"
        L.append(f"{_esc(name)} & {_num(row['Δ Sharpe'], '{:+.2f}')} & {_num(row['Mean d %/mo'], '{:+.3f}')} & "
                 f"{_num(row[t_col], '{:.2f}')}{star} & {row[p_col]:.3f} & "
                 f"[{_num(row['Bootstrap 95% CI lo'], '{:.2f}')}, {_num(row['Bootstrap 95% CI hi'], '{:.2f}')}] & {lw} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\footnotesize $d_t=r_{A,t}-r_{B,t}$, $B$ = rating moving average. "
          rf"NW $t(d)$ as in Table~\ref{{tab:benchmark_james}}; $^{{*}}$ would mark $|t|>{cv:.3f}$ (fixed-$b$, 5\%). "
          rf"Bootstrap: paired circular block bootstrap of $\Delta$ Sharpe, block length {BOOT_BLOCK} months, "
          rf"{BOOT_N} resamples (same months for both series); two-sided $p$ from the centred distribution. "
          r"LW: Ledoit--Wolf (2008) HAC delta-method test (prewhitened QS kernel); not defined for the zero "
          r"forecast, whose return has zero variance.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def latex_thesis_combos(c: pd.DataFrame, fmb: pd.DataFrame) -> str:
    L = [r"\begin{table}[htbp]\centering\small",
         r"\caption{the thesis's forecast combinations Mean-C and Median-C: numbers \emph{from the thesis's paper, not reproduced}}",
         r"\label{tab:thesis_combos}",
         r"\begin{tabular}{lllrrrr}", r"\toprule",
         r"Spec & Model & Split & Bond-months & $R^2_{OOS}$ vs rating MA (\%) & Corr. & $R^2$ vs zero (as printed) \\",
         r"\midrule"]
    for _, r in c.iterrows():
        L.append(f"{r['spec']} & {r['model']} & {r['split']} & {r['n_obs']:,} & ".replace(",", "{,}")
                 + f"{_num(r['R2 vs rating MA %'], '{:.2f}')} & {_num(r['corr'], '{:.4f}')} & "
                 f"{_num(r['R2 vs zero (as printed)'], '{:.4f}')} \\\\")
    L += [r"\midrule",
          r"\multicolumn{7}{l}{\emph{Monthly $R^2_{OOS,t}$ vs rating MA (Fama--MacBeth style), 125 months, NW 4 lags}} \\",
          r"Spec & Model & & Mean $R^2_{OOS,t}$ & NW se & NW $t$ & \\", r"\midrule"]
    for _, r in fmb.iterrows():
        L.append(f"{r['spec']} & {r['model']} & & {_num(r['mean R2_OOS,t'], '{:.4f}')} & {r['NW se']:.4f} & "
                 f"{_num(r['NW t'], '{:.2f}')} & \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\parbox{\linewidth}{\footnotesize Copied from Costea (2026): baseline = Table 2, Figure 1, "
          r"Table 3; all factors = Figures 3--7. Mean-C / Median-C are the cross-model mean / median of the thesis's nine "
          r"model forecasts for each bond-month. The author evaluates them only as forecasts (no trading strategy), on a "
          r"smaller bond sample than ours (203{,}104 bond-months). ``$R^2$ vs zero'' is printed without units; "
          r"it is consistent across the thesis's tables only if read as a fraction.}",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def _esc(s):
    return (s.replace("%", r"\%").replace("$", r"\$").replace("Π", r"$\Pi$")
             .replace("Δ", r"$\Delta$").replace("²", r"$^2$"))


def write_outputs(out: dict) -> list[str]:
    """CSV + one LaTeX file with every table. Returns the paths written."""
    T = RESULTS / "tables"
    S, cv = out["S"], out["cv"]
    full = out["table"].join(out["table_james"])
    files = {
        "benchmark_table.csv": full,
        "benchmark_vs_rating.csv": out["vs_rating"],
        "benchmark_accuracy.csv": out["accuracy"],
        "benchmark_calendar_year_sharpe.csv": out["year_sharpe"],
        "benchmark_monthly_returns.csv": out["pnl"],
        "benchmark_thesis_combinations.csv": THESIS_COMBOS.assign(
            **{"implied rating-MA R2 vs zero % (DERIVED by us)": thesis_implied_benchmark_r2()}),
        "benchmark_thesis_combinations_fmb.csv": THESIS_COMBOS_FMB,
    }
    for name, d in files.items():
        d.to_csv(T / name)
    tex = (to_latex(out["table"], out["accuracy"]) + "\n"
           + latex_james(out["table_james"], out["table"], S, cv) + "\n"
           + latex_vs_rating(out["vs_rating"], S, cv) + "\n"
           + latex_thesis_combos(THESIS_COMBOS, THESIS_COMBOS_FMB))
    (T / "benchmark_table.tex").write_text(tex)
    return [str(T / n) for n in list(files) + ["benchmark_table.tex"]]


if __name__ == "__main__":
    o = build()
    pd.set_option("display.width", 200)
    print(o["table"].round(3))
    print(o["accuracy"])
    print("expanding months", o["expanding_months"], o["n_used_range"], o["first_full_month"])

"""Lead-lag spillover strategies on characteristic-sorted bond portfolios.

One module for everything in Step 2: portfolio formation, lead-lag estimation,
strategy weights (the thesis's Total/Own/Cross and Avramov's six variants), the
Avramov profit decomposition, and evaluation (stats, turnover, costs).
Every variant is one change to `Config`.

Timing conventions
------------------
Portfolio return tables R are indexed by the month in which the return is
EARNED. A strategy formed at the end of month t uses the signal R_t and earns
R_{t+K}; its payoff series is indexed by t+K.
"""
from __future__ import annotations

from dataclasses import dataclass, replace, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/processed/bond_returns.parquet"

THESIS_VARIANTS = ["D-Total", "D-Own", "D-Cross"]
AVRAMOV_VARIANTS = ["Pi", "Omega", "Omega_d", "Omega_offd", "0-U", "0-L"]
BASELINE_VARIANTS = ["MOM", "REV"]
ALL_VARIANTS = THESIS_VARIANTS + AVRAMOV_VARIANTS + BASELINE_VARIANTS

# rounding resolution used by dense ranking
DENSE_RESOLUTION = {"yield": 1e-4, "duration": 0.01, "market_value": 1e6,
                    "ret1": 1e-4, "ret6": 1e-4, "rating": 1.0}
RATING_CODE = {"IG+": 1, "IG-": 2, "SG": 3}
# rating-dependent one-way cost assumption (decimal)
RATING_COST = {"IG+": 0.0015, "IG-": 0.0020, "SG": 0.0040}


@dataclass(frozen=True)
class Config:
    sort_var: str = "yield"        # yield | duration | market_value | rating | ret1 | ret6 | yield_in_dur
    n_port: int = 30
    ranking: str = "equal"         # equal | dense
    weighting: str = "ew"          # ew | vw
    ret_col: str = "ret_exc_lead"  # ret_exc_lead | ret_texc_lead
    universe: str = "all"          # all | IG | SG
    timing: str = "investable"     # investable | literal_calendar | literal_rowshift
    sort_universe: str = "all"     # all | with_return
    yield_filter: str = "missing"  # missing (main: drop only missing yields) | nonpositive
                                   # (old step-1 rule A/B: also drop yield <= 0) | none (Thesis)
    max_ret: float | None = None   # Avramov: drop bond returns above this; main spec: None
    issuer_level: bool = False     # aggregate bonds to issuers before sorting
    K: int = 1                     # horizon in months
    window: int | None = 120       # number of (signal, outcome) pairs; None = expanding
    min_window: int = 36           # minimum pairs for the expanding window

    def label(self):
        d = asdict(self)
        return ";".join(f"{k}={v}" for k, v in d.items())


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_panel() -> pd.DataFrame:
    """Raw panel plus derived columns, computed once.

    ret_exc_t_cal / ret_texc_t_cal: return EARNED during month t, taken from the
        row dated t-1 of the same cusip (calendar lag; NaN across gaps).
    ret_exc_t_row / ret_texc_t_row: same but from the previous ROW of the cusip,
        even if that row is several months earlier (Thesis-literal ambiguity).
    ret1, ret6: past 1- and 6-month (compounded) ret_exc, known at end of t.
    issuer: permno, or the first 6 characters of the cusip when permno is missing.
    """
    return add_derived(pd.read_parquet(PARQUET))


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns used by load_panel (separate so tests can use toy data)."""
    df = df.sort_values(["cusip", "date"]).reset_index(drop=True)
    for c in ["ret_exc_lead", "ret_texc_lead"]:
        base = c.replace("_lead", "")
        prev = df[["cusip", "date", c]].copy()
        prev["date"] = prev["date"] + pd.offsets.MonthEnd(1)
        df = df.merge(prev.rename(columns={c: f"{base}_t_cal"}), on=["cusip", "date"], how="left")
        df[f"{base}_t_row"] = df.groupby("cusip")[c].shift(1)
    # past returns from a month x cusip matrix of calendar-month returns
    wide = df.pivot(index="date", columns="cusip", values="ret_exc_t_cal")
    ret6 = np.exp(np.log1p(wide.clip(lower=-0.999)).rolling(6, min_periods=6).sum()) - 1
    df = df.merge(ret6.stack().rename("ret6").reset_index(), on=["date", "cusip"], how="left")
    df["ret1"] = df["ret_exc_t_cal"]
    df["flag_yield_nonpos"] = df["yield"] <= 0      # step-1 rule B, kept in the main spec
    df["flag_yield_gt1"] = df["yield"] > 1.0        # step-1 rule C
    df["flag_ret_gt1"] = df["ret_exc_lead"] > 1.0   # Avramov's return cap, kept in the main spec
    df["issuer"] = np.where(df["permno"].notna(), "P" + df["permno"].astype("string"),
                            "C" + df["cusip"].str[:6])
    return df


def bond_panel(cfg: Config, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Bond-month rows ready for sorting.

    Output columns: date (sort date), ret_month (month the return is earned),
    key (bond or issuer id), sort (sorting value), ret, w (market value),
    rating_group, duration.
    """
    df = load_panel() if df is None else df
    d = df
    if cfg.yield_filter == "missing":
        d = d[d["yield"].notna()]
    elif cfg.yield_filter == "nonpositive":
        d = d[d["yield"].notna() & (d["yield"] > 0)]
    elif cfg.yield_filter != "none":
        raise ValueError(cfg.yield_filter)
    if cfg.universe == "IG":
        d = d[d["rating_group"].isin(["IG+", "IG-"])]
    elif cfg.universe == "SG":
        d = d[d["rating_group"] == "SG"]

    base = cfg.ret_col.replace("_lead", "")
    if cfg.timing == "investable":
        ret = d[cfg.ret_col]
        ret_month = d["date"] + pd.offsets.MonthEnd(1)
    elif cfg.timing == "literal_calendar":
        ret = d[f"{base}_t_cal"]
        ret_month = d["date"]
    elif cfg.timing == "literal_rowshift":
        ret = d[f"{base}_t_row"]
        ret_month = d["date"]
    else:
        raise ValueError(cfg.timing)

    out = pd.DataFrame({
        "date": d["date"], "ret_month": ret_month, "key": d["cusip"].astype(str),
        "issuer": d["issuer"], "ret": ret, "w": d["market_value"],
        "rating_group": d["rating_group"].astype(str), "duration": d["duration"],
        "yield": d["yield"], "market_value": d["market_value"],
        "ret1": d["ret1"], "ret6": d["ret6"],
        "flag_nonpos": d["yield"] <= 0, "flag_gt1": d["yield"] > 1.0,
    })
    out["flag_ret_gt1"] = out["ret"] > 1.0          # flagged on the return used, before any cap
    if cfg.max_ret is not None:
        out.loc[out["ret"] > cfg.max_ret, "ret"] = np.nan

    if cfg.issuer_level:
        out = _aggregate_issuers(out)

    sv = cfg.sort_var
    if sv == "rating":
        out["sort"] = out["rating_group"].map(RATING_CODE).astype(float)
    elif sv == "yield_in_dur":
        out["sort"] = out["yield"]
    else:
        out["sort"] = out[sv]
    out = out[out["sort"].notna()]
    if sv == "yield_in_dur":
        out = out[out["duration"].notna()]
    if cfg.sort_universe == "with_return":
        out = out[out["ret"].notna()]
    return out.reset_index(drop=True)


def _aggregate_issuers(b: pd.DataFrame) -> pd.DataFrame:
    """One row per issuer-month: market-value-weighted yield, duration and past
    returns; return = value-weighted average of the bonds with a return."""
    b = b.copy()
    vals = ["yield", "duration", "ret1", "ret6"]
    for c in vals:
        b[c + "_x"] = b[c] * b["w"]
        b[c + "_w"] = b["w"].where(b[c].notna())
    b["ret_x"] = b["ret"] * b["w"]
    b["ret_w"] = b["w"].where(b["ret"].notna())
    b["sg"] = (b["rating_group"] == "SG").astype(int)
    flags = ["flag_nonpos", "flag_gt1", "flag_ret_gt1"]
    b[flags] = b[flags].astype(int)
    g = b.groupby(["date", "issuer"], sort=False)
    agg = g.agg(ret_month=("ret_month", "first"), w=("w", "sum"), sg=("sg", "max"),
                flag_nonpos=("flag_nonpos", "max"), flag_gt1=("flag_gt1", "max"),
                flag_ret_gt1=("flag_ret_gt1", "max"),
                **{c + "_x": (c + "_x", "sum") for c in vals + ["ret"]},
                **{c + "_w": (c + "_w", "sum") for c in vals + ["ret"]}).reset_index()
    out = pd.DataFrame({"date": agg["date"], "ret_month": agg["ret_month"],
                        "key": agg["issuer"], "issuer": agg["issuer"], "w": agg["w"],
                        "market_value": agg["w"]})
    for c in vals + ["ret"]:
        out[c] = (agg[c + "_x"] / agg[c + "_w"]).where(agg[c + "_w"] > 0)
    out["flag_nonpos"] = agg["flag_nonpos"].astype(bool)   # issuer has any flagged bond
    out["flag_gt1"] = agg["flag_gt1"].astype(bool)
    out["flag_ret_gt1"] = agg["flag_ret_gt1"].astype(bool)
    # issuer rating label used only for rating-dependent costs: worst bond
    out["rating_group"] = np.where(agg["sg"] == 1, "SG", "IG-")
    return out


# ---------------------------------------------------------------------------
# Portfolio formation
# ---------------------------------------------------------------------------

def assign_groups(b: pd.DataFrame, cfg: Config) -> pd.Series:
    """Group 1..N per sort date."""
    n = cfg.n_port
    if cfg.sort_var == "rating":
        return b["sort"].astype(int)             # 3 categories -> 3 portfolios
    if cfg.sort_var == "yield_in_dur":
        k = n // 3
        terc = _equal_groups(b.assign(sort=b["duration"]), 3, ["date"])
        inner = _rank_groups(b.assign(terc=terc), k, cfg, by=["date", "terc"])
        return (terc - 1) * k + inner
    return _rank_groups(b, n, cfg, by=["date"])


def _equal_groups(b, n, by):
    rank = b.groupby(by)["sort"].rank(method="first")
    count = b.groupby(by)["sort"].transform("count")
    return ((rank - 1) * n // count + 1).astype(int)


def _rank_groups(b, n, cfg, by):
    if cfg.ranking == "equal":
        return _equal_groups(b, n, by)
    res = DENSE_RESOLUTION["yield" if cfg.sort_var == "yield_in_dur" else cfg.sort_var]
    v = (b["sort"] / res).round()
    dr = v.groupby([b[c] for c in by]).rank(method="dense")
    mx = dr.groupby([b[c] for c in by]).transform("max")
    return np.ceil(dr * n / mx).clip(lower=1).astype(int)


@dataclass
class Portfolios:
    R: pd.DataFrame          # ret_month x N portfolio returns (filled)
    n_bonds: pd.DataFrame    # ret_month x N, bonds with a return
    members: pd.DataFrame    # ret_month, key, group, bw (weight inside group), rating_group, yield flags
    n_filled: int            # number of portfolio-months filled with the cross-sectional mean
    cost: pd.DataFrame       # ret_month x N, average rating-based one-way cost


def form_portfolios(cfg: Config, df: pd.DataFrame | None = None) -> Portfolios:
    b = bond_panel(cfg, df)
    b["group"] = assign_groups(b, cfg)
    n = 3 if cfg.sort_var == "rating" else cfg.n_port
    h = b[b["ret"].notna()].copy()
    if cfg.weighting == "ew":
        h["bw"] = 1.0 / h.groupby(["ret_month", "group"])["ret"].transform("size")
    else:
        h["bw"] = h["w"] / h.groupby(["ret_month", "group"])["w"].transform("sum")
    R = (h["ret"] * h["bw"]).groupby([h["ret_month"], h["group"]]).sum().unstack()
    R = R.reindex(columns=range(1, n + 1))
    nb = h.groupby(["ret_month", "group"]).size().unstack().reindex(columns=range(1, n + 1))
    h["c"] = h["rating_group"].map(RATING_COST).fillna(RATING_COST["SG"])
    cost = (h["c"] * h["bw"]).groupby([h["ret_month"], h["group"]]).sum().unstack()
    cost = cost.reindex(columns=range(1, n + 1))
    R = R[R.notna().any(axis=1)].sort_index()
    n_filled = int(R.isna().sum().sum())
    if n_filled:
        R = R.apply(lambda row: row.fillna(row.mean()), axis=1)
    cost = cost.reindex(R.index).apply(lambda row: row.fillna(row.mean()), axis=1)
    R.index.name = "ret_month"
    members = h[["ret_month", "key", "group", "bw", "rating_group", "flag_nonpos", "flag_gt1", "flag_ret_gt1"]].reset_index(drop=True)
    return Portfolios(R=R, n_bonds=nb.reindex(R.index), members=members,
                      n_filled=n_filled, cost=cost)


# ---------------------------------------------------------------------------
# Lead-lag estimation and weights
# ---------------------------------------------------------------------------

PHI_CACHE: dict[int, np.ndarray] = {}


def phi(n: int) -> np.ndarray:
    if n not in PHI_CACHE:
        PHI_CACHE[n] = np.eye(n) - np.ones((n, n)) / n
    return PHI_CACHE[n]


def estimate(window_R: np.ndarray, K: int) -> dict[str, np.ndarray]:
    """Lead-lag matrices from a block of consecutive monthly returns.

    window_R has rows R_first..R_t; pairs are (R_tau, R_{tau+K}) inside it.
    Returns the thesis's raw cross-moment and Avramov's mu, Omega, M.
    """
    X, Y = window_R[:-K], window_R[K:]
    n = X.shape[0]
    raw = Y.T @ X / n                                   # Omega_K^D, rows = receivers (t+K)
    mu = window_R.mean(axis=0)
    omega = (Y - mu).T @ (X - mu) / n
    return {"raw": raw, "mu": mu, "omega": omega, "M": np.outer(mu, mu) + omega}


def variant_matrix(est: dict, variant: str) -> np.ndarray:
    """The matrix A in w = Phi A R_t for each strategy label."""
    raw, om = est["raw"], est["omega"]
    n = om.shape[0]
    if variant == "D-Total":
        return raw
    if variant == "D-Own":
        return np.diag(np.diag(raw))
    if variant == "D-Cross":
        return raw - np.diag(np.diag(raw))
    if variant == "Pi":
        return est["M"]
    if variant == "Omega":
        return om
    if variant == "Omega_d":
        return np.diag(np.diag(om))
    if variant == "Omega_offd":
        return om - np.diag(np.diag(om))
    if variant == "0-U":              # keep strictly lower triangle: receiver i > transmitter j
        return np.tril(om, -1)
    if variant == "0-L":              # keep strictly upper triangle
        return np.triu(om, 1)
    if variant == "MOM":
        return np.eye(n)
    if variant == "REV":
        return -np.eye(n)
    raise ValueError(variant)


def normalize(w: np.ndarray) -> np.ndarray:
    """Scale longs to +1 and shorts to -1."""
    w = w.copy()
    pos, neg = w > 0, w < 0
    if pos.any():
        w[pos] /= w[pos].sum()
    if neg.any():
        w[neg] /= -w[neg].sum()
    return w


def strategy_weights(R: pd.DataFrame, cfg: Config, variants=ALL_VARIANTS):
    """Weights formed at each month t (index = formation month t).

    Uses only R rows dated <= t: pairs (R_tau, R_{tau+K}) with tau+K <= t.
    """
    A = R.to_numpy()
    T, n = A.shape
    P = phi(n)
    K, W = cfg.K, cfg.window
    out = {v: {} for v in variants}
    for i in range(T):
        n_pairs_avail = i + 1 - K           # pairs whose outcome index <= i
        if W is None:
            if n_pairs_avail < cfg.min_window:
                continue
            block = A[: i + 1]
        else:
            if n_pairs_avail < W:
                continue
            block = A[i + 1 - K - W: i + 1]
        est = estimate(block, K)
        r_t = A[i]
        for v in variants:
            out[v][R.index[i]] = normalize(P @ variant_matrix(est, v) @ r_t)
    return {v: pd.DataFrame.from_dict(d, orient="index", columns=R.columns)
            for v, d in out.items()}


def payoffs(R: pd.DataFrame, weights: pd.DataFrame, K: int) -> pd.Series:
    """pi_{t+K} = w_t' R_{t+K}, indexed by the payoff month t+K."""
    idx = list(R.index)
    pos = {d: j for j, d in enumerate(idx)}
    rows, vals = [], []
    for t, w in weights.iterrows():
        j = pos[t] + K
        if j < len(idx):
            rows.append(idx[j])
            vals.append(float(np.dot(w.to_numpy(), R.iloc[j].to_numpy())))
    return pd.Series(vals, index=pd.DatetimeIndex(rows, name="ret_month"))


@dataclass
class Result:
    cfg: Config
    port: Portfolios
    weights: dict          # variant -> DataFrame (formation month x N)
    pnl: pd.DataFrame      # payoff month x variant


def run(cfg: Config, variants=ALL_VARIANTS, port: Portfolios | None = None) -> Result:
    port = form_portfolios(cfg) if port is None else port
    W = strategy_weights(port.R, cfg, variants)
    pnl = pd.DataFrame({v: payoffs(port.R, W[v], cfg.K) for v in variants})
    return Result(cfg, port, W, pnl)


# ---------------------------------------------------------------------------
# Avramov decomposition (Proposition 2)
# ---------------------------------------------------------------------------

def decomposition(R: pd.DataFrame, K: int = 1) -> dict:
    """In-sample shares of expected profit, eqs. (11)-(12). [Section 5 of spec]"""
    est = estimate(R.to_numpy(), K)
    mu, om = est["mu"], est["omega"]
    n = len(mu)
    P = phi(n)
    total = np.trace(est["M"].T @ P @ est["M"])
    dynamic = np.trace(om.T @ P @ om)
    mu_m = mu.mean()
    s2 = ((mu - mu_m) ** 2).mean()
    static = n ** 2 * s2 * (s2 + mu_m ** 2)
    align = 2 * mu @ om.T @ P @ mu
    own = np.diag(np.diag(om))
    spill = om - own
    m_own = np.trace(own.T @ P @ own) + 2 * mu @ own.T @ P @ mu
    m_spill = np.trace(spill.T @ P @ spill) + 2 * mu @ spill.T @ P @ mu
    m_mixed = 2 * np.trace(own.T @ P @ spill)
    return {"total": total, "dynamic": dynamic, "static": static, "alignment": align,
            "own": m_own, "spill": m_spill, "mixed": m_mixed}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def newey_west_t(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / T
    for L in range(1, min(lags, T - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / T
    return x.mean() / np.sqrt(s / T) if s > 0 else np.nan


def sharpe(x) -> float:
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return np.sqrt(12) * x.mean() / sd if sd > 0 else np.nan


def block_bootstrap_sharpe_ci(x, block=6, n_boot=2000, seed=0, alpha=0.05):
    """Moving-block bootstrap CI for the annualised Sharpe ratio."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 2 * block:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :T]
    s = x[idx]
    sr = np.sqrt(12) * s.mean(axis=1) / s.std(axis=1, ddof=1)
    return tuple(np.quantile(sr, [alpha / 2, 1 - alpha / 2]))


def max_drawdown(x) -> float:
    c = np.cumsum(np.asarray(x, float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float((c - peak).min())


def stats(x: pd.Series, boot=True) -> dict:
    x = x.dropna()
    out = {"months": len(x), "start": x.index.min(), "end": x.index.max(),
           "mean": x.mean(), "vol": x.std(ddof=1), "sharpe": sharpe(x),
           "t_nw6": newey_west_t(x.values, 6), "t_nw12": newey_west_t(x.values, 12),
           "max_dd": max_drawdown(x.values), "hit_rate": (x > 0).mean(),
           "skew": x.skew()}
    if boot:
        lo, hi = block_bootstrap_sharpe_ci(x.values)
        out["sharpe_ci_lo"], out["sharpe_ci_hi"] = lo, hi
    return out


def portfolio_turnover(weights: pd.DataFrame) -> pd.Series:
    """sum_p |w_{p,t} - w_{p,t-1}|, indexed by formation month.
    The first month counts the build-up from zero."""
    d = weights.diff()
    d.iloc[0] = weights.iloc[0]
    return d.abs().sum(axis=1)


def _bond_holdings(res: Result, variant: str):
    """Bond-level holdings h_i = w_{group(i)} * (weight of i inside its group),
    one row per PAYOFF month. Returns (H: payoff month x key, rating per key)."""
    W = res.weights[variant]
    K = res.cfg.K
    idx = list(res.port.R.index)
    pos = {d: j for j, d in enumerate(idx)}
    pmap = {t: idx[pos[t] + K] for t in W.index if pos[t] + K < len(idx)}
    m = res.port.members
    m = m[m["ret_month"].isin(list(pmap.values()))].copy()
    wl = W.stack().rename("wg").reset_index()
    wl.columns = ["form", "group", "wg"]
    wl["ret_month"] = wl["form"].map(pmap)
    m = m.merge(wl[["ret_month", "group", "wg"]], on=["ret_month", "group"], how="left")
    m["h"] = m["wg"] * m["bw"]
    H = m.pivot_table(index="ret_month", columns="key", values="h", aggfunc="sum").fillna(0.0)
    rating = m.drop_duplicates("key").set_index("key")["rating_group"].reindex(H.columns)
    return H, rating


def bond_turnover(res: Result, variant: str) -> pd.Series:
    """sum_i |h_{i,t} - h_{i,t-1}|, indexed by payoff month.
    The first month counts the build-up from zero."""
    H, _ = _bond_holdings(res, variant)
    d = H.diff()
    d.iloc[0] = H.iloc[0]
    return d.abs().sum(axis=1)


def bond_cost(res: Result, variant: str, flat: float | None) -> pd.Series:
    """Bond-level trading cost per payoff month: sum_i |dh_i| * c_i, with c_i
    either `flat` or the rating-based cost."""
    H, rating = _bond_holdings(res, variant)
    d = H.diff()
    d.iloc[0] = H.iloc[0]
    if flat is not None:
        return d.abs().sum(axis=1) * flat
    c = rating.map(RATING_COST).fillna(RATING_COST["SG"]).to_numpy()
    return (d.abs() * c).sum(axis=1)


def portfolio_cost(res: Result, variant: str, flat: float | None) -> pd.Series:
    """Avramov eq. (16): sum_p |dw_p| * TC_p, indexed by payoff month."""
    W = res.weights[variant]
    K = res.cfg.K
    idx = list(res.port.R.index)
    pos = {d: j for j, d in enumerate(idx)}
    to = W.diff()
    to.iloc[0] = W.iloc[0]
    to = to.abs()
    rows, vals = [], []
    for t, row in to.iterrows():
        j = pos[t] + K
        if j >= len(idx):
            continue
        tc = flat if flat is not None else res.port.cost.iloc[j].to_numpy()
        rows.append(idx[j])
        vals.append(float(np.sum(row.to_numpy() * tc)))
    return pd.Series(vals, index=pd.DatetimeIndex(rows, name="ret_month"))


def slice_period(x, start=None, end=None):
    if start is not None:
        x = x[x.index >= pd.Timestamp(start)]
    if end is not None:
        x = x[x.index <= pd.Timestamp(end)]
    return x


def config_with(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)

"""Step 3 contest harness: periods, the holdout lock, benchmarks, and scoring.

Every method script in src/step3/ produces, for each configuration, a `Strat`:
the gross monthly payoff (indexed by payoff month) and the bond-level holdings
H (payoff month x bond key) with the one-way cost rate of each held bond. All
configurations and both benchmarks are then scored by `score` in exactly the
same way.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import leadlag as ll  # noqa: E402

ROOT = ll.ROOT
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
CACHE = ROOT / "data/processed/step3"
WINNER_FILE = RESULTS / "step3_winner.json"

DEV_START, DEV_END = "2007-09-30", "2018-12-31"
HOLD_START, HOLD_END = "2019-01-31", "2024-04-30"
# last row date whose *_lead return is earned in the dev period
DEV_LAST_ROW = "2018-11-30"
FIVE = ["Value-within-firm", "ret_6_1", "capx_gr1", "market", "Bond Age"]
AV = ll.Config(ranking="dense", window=60, universe="SG", ret_col="ret_texc_lead")
SG_COST = ll.RATING_COST["SG"]


# ---------------------------------------------------------------------------
# Periods and the holdout lock
# ---------------------------------------------------------------------------

def winner_committed() -> bool:
    """True only if results/step3_winner.json exists and is committed unchanged."""
    if not WINNER_FILE.exists():
        return False
    rel = str(WINNER_FILE.relative_to(ROOT))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT,
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return tracked and clean


def panel(mode: str) -> pd.DataFrame:
    """Bond panel for a run. 'dev' drops every row whose return is earned after
    2018-12, so no holdout return is ever in memory of a dev run."""
    df = ll.load_panel()
    if mode == "dev":
        return df[df["date"] <= pd.Timestamp(DEV_LAST_ROW)]
    if mode == "holdout":
        if not winner_committed():
            raise RuntimeError("holdout is locked: commit results/step3_winner.json first")
        return df
    raise ValueError(mode)


def period(mode: str):
    return (DEV_START, DEV_END) if mode == "dev" else (HOLD_START, HOLD_END)


def factors() -> pd.DataFrame:
    fac = pd.read_csv(ROOT / "data/raw/factor_model.csv", parse_dates=["date"]).set_index("date")
    fac.index.name = "ret_month"
    return fac


# ---------------------------------------------------------------------------
# Strategy container and bond-level holdings
# ---------------------------------------------------------------------------

@dataclass
class Strat:
    gross: pd.Series        # payoff month -> gross return
    H: pd.DataFrame         # payoff month x bond key -> position
    C: pd.DataFrame         # same shape -> one-way cost rate (NaN where not held)


def holdings_from_groups(W: pd.DataFrame, members: pd.DataFrame, R_index, K: int = 1):
    """Bond positions h_i = w_group(i) * bw_i for weights W formed at t and held
    in t+K. members: ret_month, key, group, bw, rating_group. Returns (H, C)."""
    idx = list(R_index)
    pos = {d: j for j, d in enumerate(idx)}
    pmap = {t: idx[pos[t] + K] for t in W.index if pos[t] + K < len(idx)}
    wl = W.stack().rename("wg").reset_index()
    wl.columns = ["form", "group", "wg"]
    wl["ret_month"] = wl["form"].map(pmap)
    wl = wl.dropna(subset=["ret_month"])
    m = members[members["ret_month"].isin(set(pmap.values()))]
    m = m.merge(wl[["ret_month", "group", "wg"]], on=["ret_month", "group"], how="inner")
    m = m[m["wg"] != 0]
    return holdings_from_rows(m["ret_month"], m["key"], m["wg"] * m["bw"], m["rating_group"])


def holdings_from_rows(ret_month, key, h, rating):
    d = pd.DataFrame({"ret_month": ret_month.values, "key": key.values, "h": h.values,
                      "c": pd.Series(rating.values).map(ll.RATING_COST).fillna(SG_COST).values})
    H = d.pivot_table(index="ret_month", columns="key", values="h", aggfunc="sum").fillna(0.0)
    C = d.pivot_table(index="ret_month", columns="key", values="c", aggfunc="max")
    return H.sort_index(), C.reindex(index=H.index, columns=H.columns)


def bond_turnover_and_cost(s: Strat):
    """Monthly bond-level turnover and rating-based cost (first month = build-up).
    A bond sold in a month where it is no longer held is charged its last known rate."""
    H = s.H.sort_index()
    dH = H.diff()
    dH.iloc[0] = H.iloc[0]
    rate = s.C.reindex(index=H.index, columns=H.columns).ffill().bfill().fillna(SG_COST)
    return dH.abs().sum(axis=1), (dH.abs() * rate).sum(axis=1)


def portfolio_strat(R: pd.DataFrame, W: pd.DataFrame, members: pd.DataFrame, K: int = 1) -> Strat:
    gross = ll.payoffs(R, W, K)
    H, C = holdings_from_groups(W, members, R.index, K)
    return Strat(gross, H, C)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def bench_cfg(universe="SG", ret_col="ret_texc_lead") -> ll.Config:
    return ll.config_with(AV, universe=universe, ret_col=ret_col)


def benchmarks(mode: str, universe="SG", ret_col="ret_texc_lead") -> dict:
    """{'MOM': Strat, 'Pi': Strat, 'port': Portfolios} on benchmark-v1 portfolios. Cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"bench_{mode}_{universe}_{ret_col}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    cfg = bench_cfg(universe, ret_col)
    port = ll.form_portfolios(cfg, panel(mode))
    W = ll.strategy_weights(port.R, cfg, ["MOM", "Pi"])
    out = {v: portfolio_strat(port.R, W[v], port.members) for v in ["MOM", "Pi"]}
    out["port"] = port
    out["W"] = W
    f.write_bytes(pickle.dumps(out))
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def slice_(x, start, end, drop_2020=False):
    x = ll.slice_period(x, start, end)
    if drop_2020:
        x = x[x.index.year != 2020]
    return x


def alpha_vs_mom(y: pd.Series, mom: pd.Series | None, fac: pd.DataFrame):
    X = fac[FIVE] if mom is None else pd.concat([mom.rename("MOM"), fac[FIVE]], axis=1)
    data = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    if len(data) < 24:
        return np.nan, np.nan, len(data)
    fit = sm.OLS(data["y"], sm.add_constant(data.drop(columns="y"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 6})
    return fit.params["const"], fit.tvalues["const"], len(data)


def score(s: Strat, mom: Strat | None, fac: pd.DataFrame, start, end, drop_2020=False) -> dict:
    """All protocol section-5 scores on payoff months in [start, end]."""
    g = slice_(s.gross.dropna(), start, end, drop_2020)
    to, cost = bond_turnover_and_cost(s)
    to, cost = to.reindex(g.index).fillna(0.0), cost.reindex(g.index).fillna(0.0)
    net = g - cost
    out = {"months": len(g), "gross mean %": 100 * g.mean(), "gross SR": ll.sharpe(g),
           "t NW6": ll.newey_west_t(g.values, 6), "turnover": to.mean(),
           "net mean %": 100 * net.mean(), "net SR": ll.sharpe(net),
           "net t NW6": ll.newey_west_t(net.values, 6),
           "break-even bps": 1e4 * g.mean() / to.mean() if to.mean() > 0 else np.nan}
    if mom is None:
        a, t, n = alpha_vs_mom(g, None, fac)
        out.update({"alpha5f %": 100 * a, "alpha5f t": t,
                    "alpha MOM+5f %": np.nan, "alpha MOM+5f t": np.nan})
    else:
        mg = slice_(mom.gross, start, end, drop_2020)
        a5, t5, _ = alpha_vs_mom(g, None, fac)
        a, t, n = alpha_vs_mom(g, mg, fac)
        out.update({"alpha5f %": 100 * a5, "alpha5f t": t5,
                    "alpha MOM+5f %": 100 * a, "alpha MOM+5f t": t})
    out["alpha months"] = n
    out["corr MOM"] = (g.corr(slice_(mom.gross, start, end, drop_2020)) if mom is not None else 1.0)
    return out


def net_series(s: Strat, start, end):
    g = slice_(s.gross.dropna(), start, end)
    _, cost = bond_turnover_and_cost(s)
    return g - cost.reindex(g.index).fillna(0.0)


def bench_rows(mode="dev", universe="SG", ret_col="ret_texc_lead", fac=None, drop_2020=False):
    fac = factors() if fac is None else fac
    b = benchmarks(mode, universe, ret_col)
    start, end = period(mode)
    return {"MOM": score(b["MOM"], None, fac, start, end, drop_2020),
            "Pi": score(b["Pi"], b["MOM"], fac, start, end, drop_2020)}


def placebo_summary(real_sr: float, sims) -> dict:
    sims = np.asarray(sims, float)
    return {"real gross SR": real_sr, "placebo mean SR": sims.mean(), "placebo sd SR": sims.std(ddof=1),
            "placebo 95th pct": np.quantile(sims, 0.95), "runs": len(sims),
            "p-value": (1 + (sims >= real_sr).sum()) / (1 + len(sims))}


def save_rows(name: str, rows: list[dict]):
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / f"step3_{name}.csv", index=False)
    return df


def save_json(name, obj):
    (TABLES / f"step3_{name}.json").write_text(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def cumulative_figure(series: dict, fname: str, title: str):
    """Cumulative net return (sum of monthly returns) for <= 3 named series:
    the method's best configuration, MOM and Pi. Fixed color order."""
    import matplotlib.pyplot as plt
    from common import AQUA, BLUE, ORANGE, save_fig, style_axes
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (name, x), c in zip(series.items(), [BLUE, ORANGE, AQUA]):
        cs = 100 * x.cumsum()
        ax.plot(cs.index, cs.values, color=c, lw=2, label=name)
        ax.annotate(name.split(" (")[0], (cs.index[-1], cs.values[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color="#52514e", va="center")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax, title, "cumulative net return, % (sum of months)")
    return save_fig(fig, fname)


def score_table(rows: list[dict], cols=None) -> str:
    from common import md_table
    df = pd.DataFrame(rows).set_index("config")
    cols = cols or ["description", "months", "gross SR", "t NW6", "turnover", "net SR",
                    "break-even bps", "alpha MOM+5f t", "corr MOM"]
    return md_table(df[[c for c in cols if c in df.columns]], "{:.2f}")


def method_rows(method: str, strats: dict, desc: dict, eligible: dict, mode="dev",
                universe="SG", ret_col="ret_texc_lead", fac=None) -> list[dict]:
    """Score every configuration plus both benchmarks on the same months."""
    fac = factors() if fac is None else fac
    b = benchmarks(mode, universe, ret_col)
    start, end = period(mode)
    rows = []
    for name, s in [("MOM", b["MOM"]), ("Pi", b["Pi"])]:
        r = score(s, None if name == "MOM" else b["MOM"], fac, start, end)
        rows.append({"method": "benchmark", "config": name, "description": f"benchmark-v1 {name}",
                     "eligible": False, "universe": universe, "ret": ret_col, **r})
    for k, s in strats.items():
        r = score(s, b["MOM"], fac, start, end)
        rows.append({"method": method, "config": f"{method}-{k}", "description": desc[k],
                     "eligible": eligible.get(k, True), "universe": universe, "ret": ret_col, **r})
    return rows

"""Track C: combining weak factors (Austin's question) -> results/step4_C.md

Factor returns from Austin's files (data/raw/austin/, the date is the month the return
is earned). Weights formed at the end of month t from returns up to t, earned in t+1.
Costs are an ASSUMPTION: 50 bps per unit of factor turnover (sensitivity 0/25/50/100).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

import common4 as c4
from common4 import h, ll
from common import md_table

TRACK = "C"
FILES = {"bond": "bond_factors", "wf": "bond_factors_within_firm", "firm": "firm_factors",
         "eq": "equity_factor_returns_all", "cl": "equity_factor_returns_cluster"}
SETS = {"bond": ["bond", "wf", "firm"], "all": ["bond", "wf", "firm", "eq", "cl"], "clusters": ["cl"]}
CONFIGS = {
    "1": dict(kind="tsmom", set="bond", L=12),
    "2": dict(kind="tsmom", set="bond", L=1),
    "3": dict(kind="tsmom", set="bond", L=6),
    "4": dict(kind="tsmom", set="all", L=12),
    "5": dict(kind="tsmom", set="clusters", L=12),
    "6": dict(kind="ridge", set="bond", comb="mv"),
    "7": dict(kind="pca", set="bond", comb="mv"),
    "8": dict(kind="ridge", set="bond", comb="erisk"),
    "9": dict(kind="mean", set="bond", comb="mv"),
    "10": dict(kind="mean", set="bond", comb="erisk"),
}
DESC = {
    "1": "factor momentum, 65 bond factors, past 12 months (main)",
    "2": "factor momentum, 65 bond factors, past 1 month",
    "3": "factor momentum, 65 bond factors, past 6 months",
    "4": "factor momentum, all 229 factors, past 12 months",
    "5": "factor momentum, 13 equity clusters, past 12 months",
    "6": "ridge forecast from lagged factors, mean-variance",
    "7": "PCA (5 PCs) forecast, mean-variance",
    "8": "ridge forecast, equal-risk",
    "9": "no timing: rolling mean, mean-variance",
    "10": "no timing: rolling mean, equal-risk",
}
COST_MAIN = 0.0050
COSTS = [0.0, 0.0025, 0.0050, 0.0100]
WIN, VALID, NPC = 120, 24, 5
RIDGE_GRID = [1, 10, 100, 1e3, 1e4]
DEV_END_C = h.DEV_END
HOLD_END_C = "2023-12-31"


def load_factors(mode="dev") -> pd.DataFrame:
    """All 229 factor returns, columns prefixed by file. Dev: months up to 2018-12 only."""
    if mode == "holdout" and not c4.winner4_committed():
        raise RuntimeError("2019+ is locked: commit results/step4_winner.json first")
    out = []
    for p, f in FILES.items():
        d = pd.read_csv(c4.AUSTIN / f"{f}.csv", parse_dates=["date"]).set_index("date")
        d.columns = [f"{p}:{c}" for c in d.columns]
        out.append(d)
    F = pd.concat(out, axis=1).sort_index()
    F.index.name = "ret_month"
    if mode == "dev":
        F = F[F.index <= pd.Timestamp(DEV_END_C)]
    return F


def subset(F, name):
    return F[[c for c in F.columns if c.split(":")[0] in SETS[name]]]


# ---------------------------------------------------------------------------
# Weights (row t = weights formed at the end of month t)
# ---------------------------------------------------------------------------

def tsmom_weights(F: pd.DataFrame, L: int) -> pd.DataFrame:
    s = np.sign(F.rolling(L, min_periods=L).sum())
    return s.div(s.notna().sum(axis=1), axis=0).fillna(0.0).where(s.notna().any(axis=1))


def scale_gross(w):
    a = np.abs(w).sum()
    return w / a if a > 0 else w


def combine(mu, R, how):
    if how == "mv":
        S = LedoitWolf().fit(R).covariance_
        return scale_gross(np.linalg.solve(S, mu))
    return scale_gross(np.sign(mu) / R.std(axis=0, ddof=1))


def ridge_forecast(R: np.ndarray) -> np.ndarray:
    """Next-month forecast of every factor from all lagged factor returns (z-scored in
    the window); penalty chosen on the last VALID pairs of the window."""
    X, Y = R[:-1], R[1:]
    m, s = X.mean(0), X.std(0, ddof=1)
    s[s == 0] = 1.0
    Z = (X - m) / s
    nv = len(Z) - VALID
    errs = [np.mean((Ridge(alpha=a).fit(Z[:nv], Y[:nv]).predict(Z[nv:]) - Y[nv:]) ** 2) for a in RIDGE_GRID]
    a = RIDGE_GRID[int(np.argmin(errs))]
    return Ridge(alpha=a).fit(Z, Y).predict(((R[-1] - m) / s)[None, :])[0]


def pca_forecast(R: np.ndarray) -> np.ndarray:
    Rc = R - R.mean(0)
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    P = R @ Vt[:NPC].T
    X = np.column_stack([np.ones(len(P) - 1), P[:-1]])
    B, *_ = np.linalg.lstsq(X, R[1:], rcond=None)
    return np.concatenate([[1.0], P[-1]]) @ B


def rolling_weights(F: pd.DataFrame, conf: dict, first: pd.Timestamp) -> pd.DataFrame:
    rows = {}
    A = F.values
    for i, t in enumerate(F.index):
        if t < first or i + 1 < WIN:
            continue
        R = A[i + 1 - WIN: i + 1]            # months t-119 .. t
        if conf["kind"] == "ridge":
            mu = ridge_forecast(R)
        elif conf["kind"] == "pca":
            mu = pca_forecast(R)
        else:
            mu = R.mean(0)
        rows[t] = combine(mu, R, conf["comb"])
    return pd.DataFrame.from_dict(rows, orient="index", columns=F.columns)


def weights(F: pd.DataFrame, conf: dict, first="2007-08-31") -> pd.DataFrame:
    Fs = subset(F, conf["set"])
    if conf["kind"] == "tsmom":
        W = tsmom_weights(Fs, conf["L"])
        return W[W.index >= pd.Timestamp(first)].dropna(how="all")
    return rolling_weights(Fs, conf, pd.Timestamp(first))


def payoff(F: pd.DataFrame, W: pd.DataFrame):
    """Gross return in t+1 of weights formed at t, and factor turnover in t+1."""
    idx = list(F.index)
    nxt = {t: idx[j + 1] for j, t in enumerate(idx[:-1])}
    W = W[W.index.isin(nxt)]
    Wp = W.copy()
    Wp.index = [nxt[t] for t in W.index]
    Wp.index.name = "ret_month"
    gross = (Wp * F.reindex(index=Wp.index, columns=Wp.columns)).sum(axis=1)
    dW = Wp.diff()
    dW.iloc[0] = Wp.iloc[0]
    return gross, dW.abs().sum(axis=1)


# ---------------------------------------------------------------------------
# Scores (same keys as the bond strategies; cost = ASSUMED bps per unit turnover)
# ---------------------------------------------------------------------------

def score(gross, to, mom_gross, fac, start, end, cost=COST_MAIN, drop_2020=False):
    g = h.slice_(gross, start, end, drop_2020)
    t = to.reindex(g.index).fillna(0.0)
    net = g - cost * t
    out = {"months": len(g), "gross mean %": 100 * g.mean(), "gross SR": ll.sharpe(g),
           "t NW6": ll.newey_west_t(g.values, 6), "turnover": t.mean(),
           "net mean %": 100 * net.mean(), "net SR": ll.sharpe(net), "net t NW6": ll.newey_west_t(net.values, 6),
           "break-even bps": 1e4 * g.mean() / t.mean() if t.mean() > 0 else np.nan}
    a5, t5, _ = h.alpha_vs_mom(g, None, fac)
    mg = h.slice_(mom_gross, start, end, drop_2020)
    a, ta, n = h.alpha_vs_mom(g, mg, fac)
    out.update({"alpha5f %": 100 * a5, "alpha5f t": t5, "alpha MOM+5f %": 100 * a, "alpha MOM+5f t": ta,
                "alpha months": n, "corr MOM": g.corr(mg)})
    for c in COSTS:
        out[f"net SR @{int(c * 1e4)}bps"] = ll.sharpe(g - c * t)
    return out


def run_all(F, mode="dev"):
    out = {}
    for k, conf in CONFIGS.items():
        out[k] = payoff(F, weights(F, conf))
    return out


def permute(F: pd.DataFrame, seed: int) -> pd.DataFrame:
    perm = np.random.default_rng(seed).permutation(len(F))
    return pd.DataFrame(F.values[perm], index=F.index, columns=F.columns)


def main():
    t0 = time.time()
    F = load_factors("dev")
    fac = h.factors()
    start, end = h.period("dev")
    bm = h.benchmarks("dev")
    res = run_all(F)
    rows = []
    for name, r in h.bench_rows("dev", fac=fac).items():
        rows.append({"method": "benchmark", "config": name, "description": f"benchmark-v1 {name} (bond-level costs)",
                     "eligible": False, **r})
    for k, (g, to) in res.items():
        rows.append({"method": TRACK, "config": f"C-{k}", "description": DESC[k], "eligible": False,
                     **score(g, to, bm["MOM"].gross, fac, start, end)})
    tab = c4.save_rows(f"{TRACK}_dev", rows)
    print(f"built {time.time() - t0:.0f}s")

    # placebo for C-1: month order of the factor return matrix shuffled (1985..2018)
    sims = []
    for seed in range(100):
        g, _ = payoff(permute(F, seed), weights(permute(F, seed), CONFIGS["1"]))
        sims.append(ll.sharpe(h.slice_(g, start, end)))
    plc = h.placebo_summary(ll.sharpe(h.slice_(res["1"][0], start, end)), sims)
    c4.save_json(f"{TRACK}_placebo", plc)

    # simple facts about the factors on dev (individual factor Sharpe ratios, 1985..2018 vs dev)
    Fs = subset(F, "all")
    fd = h.slice_(Fs, start, end)
    facts = {"factors": Fs.shape[1], "median |SR| of single factors, dev": float(fd.apply(ll.sharpe).abs().median()),
             "share of factors with positive mean, dev": float((fd.mean() > 0).mean()),
             "mean pairwise correlation (bond set), dev": float(
                 subset(fd, "bond").corr().values[np.triu_indices(65, 1)].mean())}
    c4.save_json(f"{TRACK}_facts", facts)

    # diagnostic (added after start): what drives the combinations - average weight and
    # share of the dev gross return by factor, and the best single factors (not configurations)
    diag = []
    for k in ["9", "6"]:
        W = weights(F, CONFIGS[k])
        idx = list(F.index)
        nxt = {t: idx[j + 1] for j, t in enumerate(idx[:-1])}
        Wp = W[W.index.isin(nxt)]
        Wp.index = [nxt[t] for t in Wp.index]
        contrib = h.slice_(Wp * F.reindex(index=Wp.index, columns=Wp.columns), start, end).sum()
        share = (contrib / contrib.sum()).sort_values(ascending=False)
        for f in share.index[:6]:
            diag.append({"config": f"C-{k}", "factor": f, "average weight": W[f].mean(),
                         "share of dev gross return": share[f]})
    diag = pd.DataFrame(diag)
    diag.to_csv(h.TABLES / "step4_C_drivers.csv", index=False)
    single = subset(fd_all := h.slice_(F, start, end), "bond").apply(ll.sharpe).sort_values(ascending=False)
    single = single.rename("dev gross SR (no costs)").to_frame().head(8)
    single.index.name = "single factor"
    single.to_csv(h.TABLES / "step4_C_single_factors.csv")
    del fd_all

    best = tab[tab["method"] == TRACK].sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    nets = {f"C-{best} (best C, assumed cost)": h.slice_(res[best][0] - COST_MAIN * res[best][1].reindex(
        res[best][0].index).fillna(0), start, end),
            "MOM": h.net_series(bm["MOM"], start, end), "Pi": h.net_series(bm["Pi"], start, end)}
    f1 = h.cumulative_figure(nets, "step4_C_cumulative.png",
                             "Track C: best factor combination vs benchmarks, dev, net (C: assumed 50 bps)")
    write_report(tab, plc, facts, best, f1, time.time() - t0, diag, single)
    print(tab[["config", "gross SR", "t NW6", "turnover", "net SR", "break-even bps", "alpha MOM+5f t",
               "net SR @0bps", "net SR @100bps"]].round(2).to_string())
    print(plc, facts)


def write_report(tab, plc, facts, best, f1, secs, diag, single):
    L = []
    w = L.append
    w("# Step 4, Track C: combining weak factors\n")
    w("Script: `src/step4/track_c.py`. Tables: `results/tables/step4_C_*`. Development period only "
      "(payoff months 2007-09 to 2018-12; estimation windows may use 1985-2007).\n")
    w("Data: Austin's five factor files (all downloaded): 22 bond factors, 21 within-firm bond factors, "
      "22 firm-level bond factors (together the 65-factor 'bond set'), 151 equity-signal bond factors and "
      "13 equity clusters (229 in all). Each is a monthly long-short return.\n")
    w("**Costs are an assumption.** The files have no cost data. Factor turnover = sum of |change in "
      "factor weight|. Main assumption: 50 bps per unit of factor turnover (a factor has a long and a "
      "short leg of bonds, about 25 bps each). This ignores the factors' own rebalancing inside each "
      "factor, so true costs are higher. MOM and Pi use their real bond-level rating costs.\n")
    w("Facts: " + ", ".join(f"{k} = {v:.3f}" if isinstance(v, float) else f"{k} = {v}" for k, v in facts.items()) + ".\n")
    w("## All configurations (dev, with benchmarks on the same months)\n")
    cols = ["description", "months", "gross SR", "t NW6", "turnover", "net SR", "break-even bps",
            "alpha MOM+5f t", "corr MOM"]
    w(md_table(tab.set_index("config")[cols], "{:.2f}"))
    w("\n## Cost sensitivity (net Sharpe at an ASSUMED cost per unit of factor turnover)\n")
    cs = [c for c in tab.columns if c.startswith("net SR @")]
    w(md_table(tab[tab["method"] == TRACK].set_index("config")[["description"] + cs], "{:.2f}"))
    w(f"\n![cumulative]({f1})\n")
    w("## What drives the combinations (diagnostic, added after start; not new configurations)\n")
    w("Share of the dev gross return of C-9 and C-6 by factor (top 6), and the best single bond "
      "factors on dev (picked with hindsight, so not a fair strategy).\n")
    w(md_table(diag.set_index("config"), "{:.3f}"))
    w("")
    w(md_table(single, "{:.2f}"))
    w("")
    w("## Placebo (main configuration C-1: month order of the factor returns shuffled, 100 runs)\n")
    w("C-1 is long factors whose past year was positive. Factors with a positive average return are "
      "long most of the time even after shuffling, so a positive placebo Sharpe is expected.\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\nRun time {secs:.0f} s.\n")
    (h.RESULTS / "step4_C.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

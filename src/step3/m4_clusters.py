"""M4 Learned groups -> results/step3_M4.md

Issuer return = value-weighted return of its SG bonds (bonds sorted at t,
return earned in t+1, weights = market value at t). At each re-clustering
date, issuers are clustered on the correlation of their returns over the last
60 months (spectral clustering; number of clusters by the eigengap, inside the
window only). Cluster portfolio = equal weight over its issuers. Then the
lead-lag strategy between clusters with the same 60-month window.
"""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score

import harness as h
import leadlag as ll
from common import md_table

METHOD = "M4"
CONFIGS = {
    "1": dict(K="eigengap", variant="Pi", every=12, resid=False),
    "2": dict(K="eigengap", variant="Omega_offd", every=12, resid=False),
    "3": dict(K="eigengap", variant="MOM", every=12, resid=False),
    "4": dict(K=10, variant="Pi", every=12, resid=False),
    "5": dict(K=20, variant="Pi", every=12, resid=False),
    "6": dict(K="eigengap", variant="Pi", every=1, resid=False),
    "7": dict(K="eigengap", variant="Pi", every=12, resid=True),
}
DESC = {
    "1": "eigengap K, Pi, re-cluster yearly (main)",
    "2": "eigengap K, spillover only (off-diagonal Omega)",
    "3": "eigengap K, MOM between clusters",
    "4": "K = 10, Pi",
    "5": "K = 20, Pi",
    "6": "eigengap K, Pi, re-cluster monthly",
    "7": "eigengap K on residual correlations (PC1 removed), Pi",
}
WINDOW, MIN_OBS, K_RANGE = 60, 36, range(3, 16)


def issuer_returns(df, universe="SG", ret_col="ret_texc_lead"):
    """IR: ret_month x issuer (value-weighted bond returns); bonds: rows for holdings."""
    b = ll.bond_panel(ll.Config(universe=universe, ret_col=ret_col), df)
    b = b[b["ret"].notna() & b["w"].notna() & (b["w"] > 0)].copy()
    b["iw"] = b["w"] / b.groupby(["ret_month", "issuer"])["w"].transform("sum")
    IR = (b["ret"] * b["iw"]).groupby([b["ret_month"], b["issuer"]]).sum().unstack().sort_index()
    return IR, b[["ret_month", "key", "issuer", "iw", "rating_group"]]


def affinity(X: np.ndarray, resid: bool) -> np.ndarray:
    """Correlation of standardised returns (missing = 0), negative part set to 0."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    Z = np.nan_to_num((X - mu) / sd)
    if resid:
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        Z = Z - Z @ np.outer(Vt[0], Vt[0])
    C = Z.T @ Z
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)
    A = np.clip(C, 0, None)
    np.fill_diagonal(A, 0.0)
    return A + 1e-6


def eigengap_k(A: np.ndarray) -> int:
    deg = A.sum(axis=1)
    Dm = 1 / np.sqrt(deg)
    Lsym = np.eye(len(A)) - Dm[:, None] * A * Dm[None, :]
    ev = np.sort(np.linalg.eigvalsh(Lsym))
    ks = np.array(list(K_RANGE))
    gaps = ev[ks] - ev[ks - 1]          # gap after the K-th smallest eigenvalue
    return int(ks[np.argmax(gaps)])


def cluster(X: np.ndarray, conf) -> tuple[np.ndarray, int]:
    A = affinity(X, conf["resid"])
    K = eigengap_k(A) if conf["K"] == "eigengap" else int(conf["K"])
    lab = SpectralClustering(n_clusters=K, affinity="precomputed", random_state=0,
                             assign_labels="kmeans", n_init=10).fit_predict(A)
    return lab, K


def strategy(IR: pd.DataFrame, conf, window=WINDOW):
    """For each formation month t (index position i, uses IR rows <= i only):
    issuer -> cluster labels, cluster weights w_c and the cluster return matrix.
    Returns dict t -> (labels Series, w array, K) and the gross payoff Series."""
    A = IR.to_numpy()
    T = len(A)
    plans, pay = {}, {}
    labels = None
    for n, i in enumerate(range(window, T)):
        if n % conf["every"] == 0 or labels is None:
            X = A[i - window: i + 1]
            ok = (np.isfinite(X).sum(axis=0) >= MIN_OBS) & np.isfinite(A[i])
            idx = np.where(ok)[0]
            lab, K = cluster(X[:, idx], conf)
            labels = pd.Series(lab, index=IR.columns[idx])
        cols = IR.columns.get_indexer(labels.index)
        CR = np.column_stack([np.nanmean(np.where(labels.values == c, A[:, cols], np.nan), axis=1)
                              if (labels.values == c).any() else np.full(T, np.nan) for c in range(K)])
        blk = CR[i - window: i + 1]
        rm = np.nanmean(blk, axis=1, keepdims=True)
        blk = np.where(np.isnan(blk), rm, blk)
        r_t = blk[-1]
        if conf["variant"] == "MOM":
            Mx = np.eye(K)
        else:
            est = ll.estimate(blk, 1)
            Mx = ll.variant_matrix(est, conf["variant"])
        w = ll.normalize(ll.phi(K) @ Mx @ r_t)
        plans[IR.index[i]] = (labels, w, K)
        if i + 1 < T:
            nxt = CR[i + 1]
            nxt = np.where(np.isnan(nxt), np.nanmean(nxt), nxt)
            pay[IR.index[i + 1]] = float(w @ nxt)
    gross = pd.Series(pay, name="gross").sort_index()
    gross.index.name = "ret_month"
    return plans, gross


def to_strat(IR, bonds, plans, gross) -> h.Strat:
    """Bond holdings: cluster weight / issuers in the cluster with a return in
    t+1 x bond value weight inside the issuer."""
    idx = list(IR.index)
    rows = []
    for t, (labels, w, K) in plans.items():
        j = idx.index(t) + 1
        if j >= len(idx):
            continue
        m = idx[j]
        have = labels[IR.loc[m, labels.index].notna().values]
        cnt = have.value_counts()
        iw = pd.Series(w[have.values] / cnt.reindex(have.values).values, index=have.index)
        rows.append(pd.DataFrame({"ret_month": m, "issuer": iw.index, "iwt": iw.values}))
    iw = pd.concat(rows)
    bb = bonds.merge(iw, on=["ret_month", "issuer"], how="inner")
    bb = bb[bb["iwt"] != 0]
    H, C = h.holdings_from_rows(bb["ret_month"], bb["key"], bb["iwt"] * bb["iw"], bb["rating_group"])
    return h.Strat(gross, H, C)


def run_config(df, conf, universe="SG", ret_col="ret_texc_lead"):
    IR, bonds = issuer_returns(df, universe, ret_col)
    plans, gross = strategy(IR, conf)
    return to_strat(IR, bonds, plans, gross), plans, IR


def placebo(IR, conf, n_runs=100):
    start, end = h.period("dev")
    sims = []
    for seed in range(n_runs):
        perm = np.random.default_rng(seed).permutation(len(IR))
        IRp = pd.DataFrame(IR.to_numpy()[perm], index=IR.index, columns=IR.columns)
        _, g = strategy(IRp, conf)
        sims.append(ll.sharpe(h.slice_(g, start, end)))
    return sims


def main():
    t0 = time.time()
    df = h.panel("dev")
    fac = h.factors()
    start, end = h.period("dev")
    strats, plans = {}, {}
    for k, conf in CONFIGS.items():
        strats[k], plans[k], IR = run_config(df, conf)
        print(k, f"{time.time() - t0:.0f}s")
    rows = h.method_rows(METHOD, strats, DESC, {}, fac=fac)
    tab = h.save_rows(f"{METHOD}_dev", rows)

    # what the clusters look like (main configuration, at each re-clustering date)
    info = []
    prev = None
    for n, (t, (lab, w, K)) in enumerate(plans["1"].items()):
        if n % 12:
            continue
        sizes = lab.value_counts()
        ari = np.nan
        if prev is not None:
            common = lab.index.intersection(prev.index)
            ari = adjusted_rand_score(prev[common], lab[common])
        info.append({"date": t.date(), "issuers": len(lab), "K": K, "smallest": sizes.min(),
                     "largest": sizes.max(), "ARI vs previous": ari})
        prev = lab
    info = pd.DataFrame(info).set_index("date")
    info.to_csv(h.TABLES / f"step3_{METHOD}_clusters.csv")

    sims = placebo(IR, CONFIGS["1"])
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["1"].gross, start, end)), sims)
    h.save_json(f"{METHOD}_placebo", plc)
    print(f"placebo {time.time() - t0:.0f}s")

    meth = tab[(tab["method"] == METHOD) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni, rc in [("all", "ret_texc_lead"), ("IG", "ret_texc_lead"), ("SG", "ret_exc_lead")]:
        s, _, _ = run_config(df, CONFIGS[best], uni, rc)
        rob += h.method_rows(METHOD, {best: s}, DESC, {}, universe=uni, ret_col=rc, fac=fac)
        print(uni, rc, f"{time.time() - t0:.0f}s")
    rob = h.save_rows(f"{METHOD}_robust", rob)

    b = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"M4-{best} (best M4)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(b["MOM"], start, end), "Pi": h.net_series(b["Pi"], start, end)},
        "step3_M4_cumulative.png", "M4 learned clusters vs benchmarks, dev, net of costs")

    L = []
    w = L.append
    w("# Step 3, M4: learned groups (clusters of issuers)\n")
    w("Script: `src/step3/m4_clusters.py`. Tables: `results/tables/step3_M4_*`. Development period "
      "only (2007-09 to 2018-12), SG, `ret_texc`.\n")
    w("**Idea.** Instead of grouping bonds by yield, let the data say which firms belong "
      "together: firms whose bonds move together end up in the same cluster (for example, "
      "the same industry). Then look for lead-lag links between clusters.\n")
    w("**How.** Each issuer's monthly return is the value-weighted return of its SG bonds. At "
      "each re-clustering date we take the last 60 months, keep issuers with at least 36 "
      "returns, compute their return correlations, and run spectral clustering. The number of "
      "clusters K is picked inside the window by the largest 'eigengap' (a standard rule) for "
      "K between 3 and 15. Each cluster portfolio holds its issuers with equal weight.\n")
    w("**The clusters (main configuration, each yearly re-clustering).** ARI = adjusted Rand "
      "index between this year's and last year's clusters for issuers in both (1 = identical, "
      "0 = unrelated).\n")
    w(md_table(info, "{:.2f}"))
    w("\n## All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![M4 cumulative]({f1})\n")
    w("## Placebo (main configuration M4-1: month order of the issuer return matrix shuffled, "
      "clusters re-estimated in every run, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## Robustness of the best M4 configuration (M4-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "ret", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_M4.md").write_text("\n".join(L))
    print(h.score_table(rows))
    print(info.to_string())
    print(plc)
    print(rob[["config", "universe", "ret", "gross SR", "net SR", "alpha MOM+5f t"]].round(2).to_string())


if __name__ == "__main__":
    main()

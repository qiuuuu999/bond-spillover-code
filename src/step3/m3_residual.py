"""M3 Residual lead-lag -> results/step3_M3.md

On the benchmark portfolios (30 SG dense yield portfolios), remove common
movements inside each 60-month training window before estimating the lead-lag
matrix: (a) time-series regression on factors, residual e = R - F B (the
intercept stays in e), or (b) the first k principal components of the window,
e = R - (R - mu) V V'. Then w_t = Phi M_e e_t with M_e = mu_e mu_e' + Omega_e
estimated on the residuals; e_t is month t's residual (known at the end of t).
The strategy trades the raw portfolios.
"""
import time

import numpy as np
import pandas as pd

import harness as h
import leadlag as ll
from common import md_table

METHOD = "M3"
CONFIGS = {
    "1": dict(remove="5f", mat="M"),
    "2": dict(remove="5f", mat="Omega"),
    "3": dict(remove="mkt", mat="M"),
    "4": dict(remove="pc", k=1, mat="M"),
    "5": dict(remove="pc", k=2, mat="M"),
    "6": dict(remove="pc", k=3, mat="M"),
    "7": dict(remove="pc", k=1, mat="Omega_offd"),
}
DESC = {
    "1": "5-factor residuals, M_e (main)",
    "2": "5-factor residuals, Omega_e only",
    "3": "market-factor residuals, M_e",
    "4": "remove 1 PC, M_e",
    "5": "remove 2 PCs, M_e",
    "6": "remove 3 PCs, M_e",
    "7": "remove 1 PC, off-diagonal Omega_e only",
}
WINDOW = 60


def residualize(block: np.ndarray, Fb: np.ndarray | None, conf):
    """Residuals of the window and the projector used for the last row."""
    if conf["remove"] in ("5f", "mkt"):
        X = np.column_stack([np.ones(len(Fb)), Fb])
        coef, *_ = np.linalg.lstsq(X, block, rcond=None)
        return block - Fb @ coef[1:]
    mu = block.mean(axis=0)
    _, _, Vt = np.linalg.svd(block - mu, full_matrices=False)
    V = Vt[: conf["k"]].T
    return block - (block - mu) @ V @ V.T


def weights(R: pd.DataFrame, F: pd.DataFrame | None, conf, window=WINDOW) -> pd.DataFrame:
    """Weights formed at month t from R and F rows <= t only (F aligned to R.index)."""
    A = R.to_numpy()
    Fa = None if F is None else F.reindex(R.index).to_numpy()
    T, n = A.shape
    P = ll.phi(n)
    out = {}
    for i in range(window, T):
        block = A[i - window: i + 1]
        Fb = None if Fa is None else Fa[i - window: i + 1]
        if Fb is not None and np.isnan(Fb).any():
            continue
        E = residualize(block, Fb, conf)
        est = ll.estimate(E, 1)
        if conf["mat"] == "M":
            Mx = est["M"]
        elif conf["mat"] == "Omega":
            Mx = est["omega"]
        else:
            Mx = est["omega"] - np.diag(np.diag(est["omega"]))
        out[R.index[i]] = ll.normalize(P @ Mx @ E[-1])
    return pd.DataFrame.from_dict(out, orient="index", columns=R.columns)


def factor_frame(conf, fac):
    if conf["remove"] == "5f":
        return fac[h.FIVE]
    if conf["remove"] == "mkt":
        return fac[["market"]]
    return None


def placebo(R, fac, conf, n_runs=100):
    start, end = h.period("dev")
    F = factor_frame(conf, fac)
    F = None if F is None else F.reindex(R.index)
    sims = []
    for seed in range(n_runs):
        perm = np.random.default_rng(seed).permutation(len(R))
        Rp = pd.DataFrame(R.to_numpy()[perm], index=R.index, columns=R.columns)
        Fp = None if F is None else pd.DataFrame(F.to_numpy()[perm], index=R.index, columns=F.columns)
        sims.append(ll.sharpe(h.slice_(ll.payoffs(Rp, weights(Rp, Fp, conf), 1), start, end)))
    return sims


def run_config(port, fac, conf):
    W = weights(port.R, factor_frame(conf, fac), conf)
    return h.portfolio_strat(port.R, W, port.members)


def main():
    t0 = time.time()
    fac = h.factors()
    start, end = h.period("dev")
    b = h.benchmarks("dev")
    port = b["port"]
    strats = {k: run_config(port, fac, c) for k, c in CONFIGS.items()}
    print(f"configs {time.time() - t0:.0f}s")
    rows = h.method_rows(METHOD, strats, DESC, {}, fac=fac)
    tab = h.save_rows(f"{METHOD}_dev", rows)

    # how much of the portfolio variance the removed part explains (average over windows)
    R = port.R.to_numpy()
    share = {}
    for k in [1, 2, 3]:
        v = []
        for i in range(WINDOW, len(R)):
            blk = R[i - WINDOW: i + 1] - R[i - WINDOW: i + 1].mean(axis=0)
            s = np.linalg.svd(blk, compute_uv=False) ** 2
            v.append(s[:k].sum() / s.sum())
        share[f"variance share of first {k} PC(s)"] = float(np.mean(v))
    for name, cols in [("5-factor", h.FIVE), ("market", ["market"])]:
        v = []
        Fa = fac[cols].reindex(port.R.index).to_numpy()
        for i in range(WINDOW, len(R)):
            blk = R[i - WINDOW: i + 1]
            E = residualize(blk, Fa[i - WINDOW: i + 1], {"remove": "5f"})
            dm = blk - blk.mean(axis=0)
            em = E - E.mean(axis=0)
            v.append(1 - (em ** 2).sum() / (dm ** 2).sum())
        share[f"variance share explained by {name} factor(s)"] = float(np.mean(v))
    h.save_json(f"{METHOD}_variance_shares", share)

    sims = placebo(port.R, fac, CONFIGS["1"])
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["1"].gross, start, end)), sims)
    h.save_json(f"{METHOD}_placebo", plc)
    print(f"placebo {time.time() - t0:.0f}s")

    meth = tab[(tab["method"] == METHOD) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni, rc in [("all", "ret_texc_lead"), ("IG", "ret_texc_lead"), ("SG", "ret_exc_lead")]:
        bb = h.benchmarks("dev", uni, rc)
        s = run_config(bb["port"], fac, CONFIGS[best])
        rob += h.method_rows(METHOD, {best: s}, DESC, {}, universe=uni, ret_col=rc, fac=fac)
    rob = h.save_rows(f"{METHOD}_robust", rob)

    f1 = h.cumulative_figure(
        {f"M3-{best} (best M3)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(b["MOM"], start, end), "Pi": h.net_series(b["Pi"], start, end)},
        "step3_M3_cumulative.png", "M3 residual lead-lag vs benchmarks, dev, net of costs")

    L = []
    w = L.append
    w("# Step 3, M3: residual lead-lag\n")
    w("Script: `src/step3/m3_residual.py`. Tables: `results/tables/step3_M3_*`. Development period "
      "only (2007-09 to 2018-12), SG, `ret_texc`, on the benchmark's 30 yield portfolios.\n")
    w("**Idea.** All 30 portfolios move up and down together with the market. That common "
      "movement can hide or fake the lead-lag links between portfolios. So we first take out "
      "the common part, inside each 60-month training window only, and then look for lead-lag "
      "links in what is left (the residuals). The positions use this month's residuals as the "
      "signal and trade the ordinary portfolios.\n")
    w("**How big is the common part?** (average over training windows)\n")
    w(md_table(pd.DataFrame([share]).T.rename(columns={0: "share"}), "{:.3f}"))
    w("\n## All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![M3 cumulative]({f1})\n")
    w("## Placebo (main configuration M3-1: month order of portfolio and factor returns shuffled "
      "together, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## Robustness of the best M3 configuration (M3-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "ret", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_M3.md").write_text("\n".join(L))
    print(h.score_table(rows))
    print(share)
    print(plc)
    print(rob[["config", "universe", "ret", "gross SR", "net SR", "alpha MOM+5f t"]].round(2).to_string())


if __name__ == "__main__":
    main()

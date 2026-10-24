"""M5 Cleaner matrix, less trading -> results/step3_M5.md

On the benchmark portfolios: shrink or filter the lead-lag matrix estimated in
the 60-month window (t-filter, reduced rank, ridge predictive regression) and/or
slow down trading (partial adjustment towards the target, no-trade band).
"""
import time

import numpy as np
import pandas as pd

import harness as h
import leadlag as ll
from common import md_table

METHOD = "M5"
CONFIGS = {
    "1": dict(mat="tfilter", trade="partial", theta=0.5, n_port=30),
    "2": dict(mat="tfilter", trade="none", n_port=30),
    "3": dict(mat="rank", r=1, trade="none", n_port=30),
    "4": dict(mat="rank", r=3, trade="none", n_port=30),
    "5": dict(mat="ridge", trade="none", n_port=30),
    "6": dict(mat="pi", trade="partial", theta=0.5, n_port=30),
    "7": dict(mat="pi", trade="band", band=0.03, n_port=30),
    "8": dict(mat="tfilter", trade="partial", theta=0.5, n_port=10),
}
DESC = {
    "1": "t-filter |t|>2 + partial adjustment 0.5 (main)",
    "2": "t-filter |t|>2, no adjustment",
    "3": "reduced rank 1 (+ mu mu')",
    "4": "reduced rank 3 (+ mu mu')",
    "5": "ridge predictive regression",
    "6": "Pi + partial adjustment 0.5",
    "7": "Pi + no-trade band 0.03",
    "8": "t-filter + 10 portfolios + partial adjustment 0.5",
}
WINDOW = 60


def t_stats(block: np.ndarray) -> np.ndarray:
    """OLS t of the slope in r_i,tau+1 = a + b r_j,tau (rows i, columns j)."""
    X, Y = block[:-1], block[1:]
    n = len(X)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    vx, vy = (Xc ** 2).mean(0), (Yc ** 2).mean(0)
    cov = Yc.T @ Xc / n
    b = cov / vx[None, :]
    s2 = np.clip(vy[:, None] - b ** 2 * vx[None, :], 1e-16, None) * n / (n - 2)
    return b / np.sqrt(s2 / (n * vx[None, :]))


def target(block: np.ndarray, conf) -> np.ndarray:
    n = block.shape[1]
    P = ll.phi(n)
    r_t = block[-1]
    est = ll.estimate(block, 1)
    mu, om = est["mu"], est["omega"]
    if conf["mat"] == "pi":
        return ll.normalize(P @ est["M"] @ r_t)
    if conf["mat"] == "tfilter":
        return ll.normalize(P @ (np.outer(mu, mu) + om * (np.abs(t_stats(block)) > 2)) @ r_t)
    if conf["mat"] == "rank":
        U, s, Vt = np.linalg.svd(om)
        k = conf["r"]
        return ll.normalize(P @ (np.outer(mu, mu) + (U[:, :k] * s[:k]) @ Vt[:k]) @ r_t)
    if conf["mat"] == "ridge":
        X, Y = block[:-1], block[1:]
        mx, my = X.mean(0), Y.mean(0)
        Xc, Yc = X - mx, Y - my
        lam = (Xc ** 2).mean() * len(X)
        B = np.linalg.solve(Xc.T @ Xc + lam * np.eye(n), Xc.T @ Yc)
        return ll.normalize(P @ (my + (r_t - mx) @ B))
    raise ValueError(conf["mat"])


def weights(R: pd.DataFrame, conf, window=WINDOW) -> pd.DataFrame:
    """Weights formed at month t from R rows <= t (and the previous weights)."""
    A = R.to_numpy()
    out, prev = {}, None
    for i in range(window, len(A)):
        w = target(A[i - window: i + 1], conf)
        if prev is not None and conf["trade"] == "partial":
            w = ll.normalize(conf["theta"] * w + (1 - conf["theta"]) * prev)
        elif prev is not None and conf["trade"] == "band":
            w = ll.normalize(np.where(np.abs(w - prev) < conf["band"], prev, w))
        out[R.index[i]] = w
        prev = w
    return pd.DataFrame.from_dict(out, orient="index", columns=R.columns)


def portfolios(mode, conf, universe="SG", ret_col="ret_texc_lead"):
    b = h.benchmarks(mode, universe, ret_col)
    if conf["n_port"] == 30:
        return b["port"]
    cfg = ll.config_with(h.bench_cfg(universe, ret_col), n_port=conf["n_port"])
    return ll.form_portfolios(cfg, h.panel(mode))


def run_config(port, conf):
    return h.portfolio_strat(port.R, weights(port.R, conf), port.members)


def placebo(R, conf, n_runs=100):
    start, end = h.period("dev")
    sims = []
    for seed in range(n_runs):
        perm = np.random.default_rng(seed).permutation(len(R))
        Rp = pd.DataFrame(R.to_numpy()[perm], index=R.index, columns=R.columns)
        sims.append(ll.sharpe(h.slice_(ll.payoffs(Rp, weights(Rp, conf), 1), start, end)))
    return sims


def main():
    t0 = time.time()
    fac = h.factors()
    start, end = h.period("dev")
    strats, ports = {}, {}
    for k, conf in CONFIGS.items():
        ports[k] = portfolios("dev", conf)
        strats[k] = run_config(ports[k], conf)
    print(f"configs {time.time() - t0:.0f}s")
    rows = h.method_rows(METHOD, strats, DESC, {}, fac=fac)
    tab = h.save_rows(f"{METHOD}_dev", rows)

    # how sparse is the t-filtered matrix?
    R = ports["1"].R.to_numpy()
    kept = [np.mean(np.abs(t_stats(R[i - WINDOW: i + 1])) > 2) for i in range(WINDOW, len(R))]
    sparsity = {"share of Omega entries kept by the t-filter (avg)": float(np.mean(kept)),
                "share expected by chance at |t|>2": 0.0455}
    h.save_json(f"{METHOD}_sparsity", sparsity)

    sims = placebo(ports["1"].R, CONFIGS["1"])
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["1"].gross, start, end)), sims)
    h.save_json(f"{METHOD}_placebo", plc)
    print(f"placebo {time.time() - t0:.0f}s")

    meth = tab[(tab["method"] == METHOD) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni, rc in [("all", "ret_texc_lead"), ("IG", "ret_texc_lead"), ("SG", "ret_exc_lead")]:
        s = run_config(portfolios("dev", CONFIGS[best], uni, rc), CONFIGS[best])
        rob += h.method_rows(METHOD, {best: s}, DESC, {}, universe=uni, ret_col=rc, fac=fac)
    rob = h.save_rows(f"{METHOD}_robust", rob)

    b = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"M5-{best} (best M5)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(b["MOM"], start, end), "Pi": h.net_series(b["Pi"], start, end)},
        "step3_M5_cumulative.png", "M5 cleaner matrix / less trading vs benchmarks, dev, net of costs")

    L = []
    w = L.append
    w("# Step 3, M5: cleaner matrix, less trading\n")
    w("Script: `src/step3/m5_clean.py`. Tables: `results/tables/step3_M5_*`. Development period "
      "only (2007-09 to 2018-12), SG, `ret_texc`, benchmark portfolios.\n")
    w("**Idea.** The 30 x 30 lead-lag matrix has 900 entries estimated from 60 months, so most "
      "of it is noise. Noise makes the positions jump around, and jumping around costs money. "
      "Two fixes: (1) clean the matrix (keep only clearly non-zero entries, keep only its main "
      "patterns, or shrink it), (2) trade more slowly (move only half way to the new target "
      "each month, or do not trade small changes).\n")
    w(md_table(pd.DataFrame([sparsity]).T.rename(columns={0: "value"}), "{:.3f}"))
    w("\n## All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![M5 cumulative]({f1})\n")
    w("## Placebo (main configuration M5-1: month order of portfolio returns shuffled, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## Robustness of the best M5 configuration (M5-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "ret", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_M5.md").write_text("\n".join(L))
    print(h.score_table(rows))
    print(sparsity)
    print(plc)
    print(rob[["config", "universe", "ret", "gross SR", "net SR", "alpha MOM+5f t"]].round(2).to_string())


if __name__ == "__main__":
    main()

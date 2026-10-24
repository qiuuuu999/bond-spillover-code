"""M1 Liquid leads illiquid -> results/step3_M1.md

At the end of month t, SG bonds are sorted into yield groups, and each yield
group is split by market value (size = liquidity proxy). L = large-bond
portfolios, S = small-bond portfolios. Only the S portfolios are traded:
w_S = Phi B r_L,t, with B the (S at t+1, L at t) block of the lead-lag matrix
estimated in the last 60 months.
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

import harness as h
import leadlag as ll
from common import md_table

METHOD = "M1"
CONFIGS = {
    "1": dict(ny=5, ns=2, mat="M", weighting="ew", direction="L->S"),
    "2": dict(ny=5, ns=2, mat="Omega", weighting="ew", direction="L->S"),
    "3": dict(ny=10, ns=2, mat="M", weighting="ew", direction="L->S"),
    "4": dict(ny=5, ns=3, mat="M", weighting="ew", direction="L->S"),
    "5": dict(ny=5, ns=2, mat="none", weighting="ew", direction="L->S"),
    "6": dict(ny=5, ns=2, mat="M", weighting="vw", direction="L->S"),
    "7": dict(ny=5, ns=2, mat="M", weighting="ew", direction="S->L"),
}
DESC = {
    "1": "5 yield x 2 size, M-block (main)",
    "2": "5 x 2, Omega-block only",
    "3": "10 x 2, M-block",
    "4": "5 x 3 size terciles, M-block",
    "5": "5 x 2, no estimation: Phi r_L",
    "6": "5 x 2, value-weighted, M-block",
    "7": "control: small leads large (not eligible)",
}
ELIGIBLE = {"7": False}
WINDOW = 60


def portfolios(df, conf, universe="SG", ret_col="ret_texc_lead"):
    """Double-sorted portfolios. Group id = (yield group - 1) * ns + size group,
    size group 1 = smallest bonds. Returns (R, members) like ll.form_portfolios."""
    ny, ns = conf["ny"], conf["ns"]
    cfg = ll.Config(sort_var="yield", universe=universe, ret_col=ret_col)
    b = ll.bond_panel(cfg, df)
    b = b[b["market_value"].notna() & (b["market_value"] > 0)].copy()  # size must be known to sort
    b["yg"] = ll._equal_groups(b, ny, ["date"])
    b["sg"] = ll._equal_groups(b.assign(sort=b["market_value"]), ns, ["date", "yg"])
    b["group"] = (b["yg"] - 1) * ns + b["sg"]
    hld = b[b["ret"].notna()].copy()
    key = [hld["ret_month"], hld["group"]]
    if conf["weighting"] == "ew":
        hld["bw"] = 1.0 / hld.groupby(["ret_month", "group"])["ret"].transform("size")
    else:
        hld["bw"] = hld["w"] / hld.groupby(["ret_month", "group"])["w"].transform("sum")
    n = ny * ns
    R = (hld["ret"] * hld["bw"]).groupby(key).sum().unstack().reindex(columns=range(1, n + 1))
    R = R[R.notna().any(axis=1)].sort_index()
    R = R.apply(lambda row: row.fillna(row.mean()), axis=1)
    R.index.name = "ret_month"
    members = hld[["ret_month", "key", "group", "bw", "rating_group"]].reset_index(drop=True)
    return R, members


def legs(conf):
    ny, ns = conf["ny"], conf["ns"]
    S = [k * ns for k in range(ny)]              # column positions (0-based) of smallest size group
    L = [k * ns + ns - 1 for k in range(ny)]     # largest size group
    return (S, L) if conf["direction"] == "L->S" else (L, S)


def weights(R: pd.DataFrame, conf, window=WINDOW) -> pd.DataFrame:
    """Weights formed at each month t (index = formation month), using R rows <= t only."""
    A = R.to_numpy()
    T, n = A.shape
    recv, send = legs(conf)
    P = ll.phi(len(recv))
    out = {}
    for i in range(window, T):
        r_send = A[i, send]
        if conf["mat"] == "none":
            wr = P @ r_send
        else:
            est = ll.estimate(A[i - window: i + 1], 1)
            Mx = est["M"] if conf["mat"] == "M" else est["omega"]
            wr = P @ Mx[np.ix_(recv, send)] @ r_send
        w = np.zeros(n)
        w[recv] = ll.normalize(wr)
        out[R.index[i]] = w
    return pd.DataFrame.from_dict(out, orient="index", columns=R.columns)


def run_config(df, conf, universe="SG", ret_col="ret_texc_lead"):
    R, members = portfolios(df, conf, universe, ret_col)
    W = weights(R, conf)
    return h.portfolio_strat(R, W, members), R


def predictive_regressions(R, conf):
    """Pooled r_recv(k),t+1 = a + b r_send(k),t + c r_recv(k),t over all dev months,
    raw and cross-sectionally demeaned, Driscoll-Kraay (NW 6) standard errors."""
    rows = []
    for direction in ["L->S", "S->L"]:
        recv, send = legs({**conf, "direction": direction})
        for kind in ["raw", "demeaned"]:
            A = R.to_numpy()
            if kind == "demeaned":
                A = A - A.mean(axis=1, keepdims=True)
            y, x1, x2, tcode = [], [], [], []
            for t in range(len(A) - 1):
                for r_, s_ in zip(recv, send):
                    y.append(A[t + 1, r_]); x1.append(A[t, s_]); x2.append(A[t, r_]); tcode.append(t)
            X = sm.add_constant(np.column_stack([x1, x2]))
            fit = sm.OLS(np.array(y), X).fit(cov_type="hac-groupsum",
                                             cov_kwds={"time": np.array(tcode), "maxlags": 6})
            rows.append({"direction": direction, "returns": kind, "obs": len(y),
                         "b (other size, t)": fit.params[1], "t b": fit.tvalues[1],
                         "c (own, t)": fit.params[2], "t c": fit.tvalues[2]})
    return pd.DataFrame(rows)


def placebo(R, conf, n_runs=100):
    start, end = h.period("dev")
    sims = []
    for seed in range(n_runs):
        perm = np.random.default_rng(seed).permutation(len(R))
        Rp = pd.DataFrame(R.to_numpy()[perm], index=R.index, columns=R.columns)
        g = h.slice_(ll.payoffs(Rp, weights(Rp, conf), 1), start, end)
        sims.append(ll.sharpe(g))
    return sims


def main():
    t0 = time.time()
    df = h.panel("dev")
    fac = h.factors()
    start, end = h.period("dev")
    strats, Rs = {}, {}
    for k, conf in CONFIGS.items():
        strats[k], Rs[k] = run_config(df, conf)
        print(k, f"{time.time() - t0:.0f}s")
    rows = h.method_rows(METHOD, strats, DESC, ELIGIBLE, fac=fac)
    tab = h.save_rows(f"{METHOD}_dev", rows)

    reg = predictive_regressions(ll.slice_period(Rs["1"], None, end), CONFIGS["1"])
    sims = placebo(Rs["1"], CONFIGS["1"])
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["1"].gross, start, end)), sims)
    h.save_json(f"{METHOD}_placebo", plc)
    print(f"placebo done {time.time() - t0:.0f}s")

    meth = tab[(tab["method"] == METHOD) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni, rc in [("all", "ret_texc_lead"), ("IG", "ret_texc_lead"), ("SG", "ret_exc_lead")]:
        s, _ = run_config(df, CONFIGS[best], uni, rc)
        rob += h.method_rows(METHOD, {best: s}, DESC, ELIGIBLE, universe=uni, ret_col=rc, fac=fac)
    rob = h.save_rows(f"{METHOD}_robust", rob)

    b = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"M1-{best} (best M1)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(b["MOM"], start, end), "Pi": h.net_series(b["Pi"], start, end)},
        "step3_M1_cumulative.png", "M1 liquid leads illiquid vs benchmarks, dev, net of costs")

    L = []
    w = L.append
    w("# Step 3, M1: liquid bonds lead illiquid bonds\n")
    w("Script: `src/step3/m1_liquidity.py`. Tables: `results/tables/step3_M1_*.csv`. "
      "Development period only (2007-09 to 2018-12), SG bonds, `ret_texc`.\n")
    w("**Idea.** Large bonds trade more often, so news may show up in their prices first. "
      "If so, last month's return of large bonds should predict next month's return of small "
      "bonds with a similar yield. We trade only the small-bond portfolios, using the large-bond "
      "portfolios as the signal.\n")
    w("**Portfolios.** Each month, SG bonds are cut into yield groups (equal counts), then each "
      "yield group is cut by market value. Bonds with a missing market value cannot be sorted by "
      "size and are left out (very few).\n")
    w("## 1. Direct test: do large bonds predict small bonds?\n")
    w("Pooled regression over all dev months (2002-2018) of the next-month return of the "
      "receiving portfolio on this month's return of the other-size portfolio in the same yield "
      "group (b), controlling for the receiver's own return (c). 5 yield x 2 size. "
      "Driscoll-Kraay t (6 lags). 'demeaned' removes the cross-sectional average each month, "
      "which is what a long-short strategy trades.\n")
    w(md_table(reg.set_index("direction"), "{:.3f}"))
    w("\n## 2. All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![M1 cumulative]({f1})\n")
    w("## 3. Placebo (main configuration M1-1, time order of portfolio months shuffled, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## 4. Robustness of the best M1 configuration (M1-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "ret", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_M1.md").write_text("\n".join(L))
    print(h.score_table(rows))
    print(reg.round(3).to_string())
    print(plc)
    print(rob[["config", "universe", "ret", "gross SR", "net SR", "alpha MOM+5f t"]].round(2).to_string())


if __name__ == "__main__":
    main()

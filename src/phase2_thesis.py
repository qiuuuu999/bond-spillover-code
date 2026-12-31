"""Phase 2: reproduce the thesis's Table 4 -> results/04_phase2_thesis.md

The thesis's stated choices: 30 equal-weighted yield (or duration) portfolios, ret_exc,
raw lead-lag cross-moment, Total/Own/Cross, +1/-1 scaling, OOS 2012-09..2023-12.
Unstated choices searched here: sort timing, sort universe, training window.
No yield filter (the author did not use one).
"""
import itertools
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import leadlag as ll
from common import AQUA, BLUE, ORANGE, RESULTS, md_table, save_fig, style_axes

THESIS = {  # Table 4, p. 24
    ("yield", "D-Total"): 0.982, ("yield", "D-Own"): 0.849, ("yield", "D-Cross"): 0.949,
    ("duration", "D-Total"): -0.195, ("duration", "D-Own"): 0.350, ("duration", "D-Cross"): -0.273,
}
THESIS_MEAN, THESIS_VOL, THESIS_MONTHS = 0.00877, 0.03092, 136
OOS = ("2012-09-30", "2023-12-31")
V = ["D-Total", "D-Own", "D-Cross"]


def main():
    t0 = time.time()
    rows = []
    pnls = {}
    for sv, timing, su in itertools.product(["yield", "duration"],
                                            ["investable", "literal_calendar", "literal_rowshift"],
                                            ["all", "with_return"]):
        base = ll.Config(sort_var=sv, timing=timing, sort_universe=su, yield_filter="none")
        port = ll.form_portfolios(base)
        for win in [36, 60, 120, None]:
            cfg = ll.config_with(base, window=win)
            res = ll.run(cfg, V, port=port)
            pnls[(sv, timing, su, win)] = res.pnl
            for v in V:
                full = res.pnl[v].dropna()
                sl = ll.slice_period(full, *OOS)
                rows.append({
                    "sort": sv, "timing": timing, "sort_universe": su,
                    "window": "expanding" if win is None else win, "variant": v,
                    "oos_start": full.index.min().date(), "oos_months": len(full),
                    "sharpe_full": ll.sharpe(full), "sharpe_thesis_oos": ll.sharpe(sl),
                    "mean_thesis_oos": sl.mean(), "vol_thesis_oos": sl.std(),
                    "months_thesis_oos": len(sl),
                })
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "tables" / "04_thesis_search.csv", index=False)

    # distance to Table 4 on the thesis's OOS (six Sharpe ratios)
    key = ["timing", "sort_universe", "window"]
    tab["thesis"] = [THESIS[(s, v)] for s, v in zip(tab["sort"], tab["variant"])]
    tab["sq_err"] = (tab["sharpe_thesis_oos"] - tab["thesis"]) ** 2
    fit = tab.groupby(key)["sq_err"].sum().pipe(np.sqrt).rename("RMSE x sqrt(6)").to_frame()
    fit["yield RMSE"] = tab[tab["sort"] == "yield"].groupby(key)["sq_err"].mean().pipe(np.sqrt)
    fit["duration RMSE"] = tab[tab["sort"] == "duration"].groupby(key)["sq_err"].mean().pipe(np.sqrt)
    yt = tab[(tab["sort"] == "yield") & (tab["variant"] == "D-Total")].set_index(key)
    fit["yield Total mean"] = yt["mean_thesis_oos"]
    fit["yield Total vol"] = yt["vol_thesis_oos"]
    fit = fit.sort_values("RMSE x sqrt(6)")
    fit.to_csv(RESULTS / "tables" / "04_thesis_fit.csv")
    best = fit.index[0]
    best_inv = ("investable",) + tuple(fit.xs("investable", level="timing").index[0])

    def comparison(spec):
        timing, su, win = spec
        sub = tab[(tab["timing"] == timing) & (tab["sort_universe"] == su) & (tab["window"] == win)]
        out = []
        for sv in ["yield", "duration"]:
            r = sub[sub["sort"] == sv].set_index("variant")
            out.append({"sort": sv,
                        **{f"Sharpe {v[2:]} (ours / the thesis)": f"{r.loc[v, 'sharpe_thesis_oos']:.3f} / {THESIS[(sv, v)]:.3f}" for v in V},
                        "mean Total (ours)": f"{r.loc['D-Total', 'mean_thesis_oos']:.5f}",
                        "vol Total (ours)": f"{r.loc['D-Total', 'vol_thesis_oos']:.5f}",
                        "OOS months": int(r.loc["D-Total", "months_thesis_oos"])})
        return pd.DataFrame(out).set_index("sort")

    # cumulative plot of the best match vs the thesis's Fig. 16 shape
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, spec, title in [(axes[0], best, "Best overall match"), (axes[1], best_inv, "Best investable-timing match")]:
        win = None if spec[2] == "expanding" else spec[2]
        p = ll.slice_period(pnls[("yield", spec[0], spec[1], win)], *OOS)
        for v, c in zip(V, [BLUE, ORANGE, AQUA]):
            ax.plot(p.index, (1 + p[v]).cumprod() - 1, color=c, lw=2, label=v[2:])
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax, f"{title}: yield, {spec[0]}, W={spec[2]}", "cumulative return (compounded)")
    f1 = save_fig(fig, "04_thesis_cumulative.png")

    L = []
    w = L.append
    w("# 04 Phase 2: reproducing the thesis's Table 4\n")
    w("Script: `src/phase2_thesis.py`. Fixed (the thesis's stated choices): N = 30 equal-count, "
      "equal-weighted portfolios; `ret_exc_lead`; raw lead-lag cross-moment; Total / Own / "
      "Cross; +1/-1 scaling; no yield filter; K = 1. Searched (not stated in the thesis): "
      "sort timing (3), which bonds are sorted (2), window (4) = 24 combinations, each for "
      "yield and duration sorts. All Sharpe ratios below are on the thesis's OOS period "
      "2012-09 to 2023-12 unless marked 'full'.\n")
    w("Timing labels: `investable` = sort on yield at the end of month t, return during t+1. "
      "`literal_calendar` = sort on yield at the end of month t, return during month t "
      "(lag by calendar month). `literal_rowshift` = the same but lag = previous row of the "
      "cusip, even across gaps. Sort universe: `all` = every bond with a sort value; "
      "`with_return` = only bonds whose return exists.\n")
    w("## Best match\n")
    w(f"Best overall (smallest error on the six Sharpe ratios): **timing = {best[0]}, sort "
      f"universe = {best[1]}, window = {best[2]}**.\n")
    w(md_table(comparison(best)))
    w(f"\nThesis Table 4: mean {THESIS_MEAN}, vol {THESIS_VOL}, {THESIS_MONTHS} OOS months.\n")
    w(f"Best with investable timing: **sort universe = {best_inv[1]}, window = {best_inv[2]}**.\n")
    w(md_table(comparison(best_inv)))
    w(f"\n![cumulative]({f1})\n")
    def sh(sv, timing, v, su="all", win=120):
        r = tab[(tab["sort"] == sv) & (tab["timing"] == timing) & (tab["sort_universe"] == su)
                & (tab["window"] == win) & (tab["variant"] == v)]
        return float(r["sharpe_thesis_oos"].iloc[0])

    w("## What this means\n")
    w(f"- **Reproduced.** With the literal same-month yield sort, all bonds sorted, and a "
      f"120-month window, all six Sharpe ratios are within 0.05 of Table 4, and the yield "
      f"Total mean and vol are within 3% and 1% of hers. The cumulative curves (left plot) "
      f"look like the thesis's Figure 16 (Own ~3.1, Total ~2.2, Cross ~1.4 at the end). The remaining "
      f"small gap is most likely tie handling or the exact quantile function, which we "
      f"cannot see.\n"
      f"- **So the author most likely sorted on the end-of-month yield of the same month whose "
      f"return enters the portfolio** (look-ahead in portfolio formation) and used a 120-month "
      f"window. Calendar lag vs row shift makes no visible difference (only ~200 rows differ).\n"
      f"- **Fixing the timing** (sort at t, return in t+1), everything else equal: "
      f"Total {sh('yield','literal_calendar','D-Total'):.2f} -> {sh('yield','investable','D-Total'):.2f}, "
      f"Own {sh('yield','literal_calendar','D-Own'):.2f} -> {sh('yield','investable','D-Own'):.2f}, "
      f"**Cross {sh('yield','literal_calendar','D-Cross'):.2f} -> {sh('yield','investable','D-Cross'):.2f}**. "
      f"The total profit survives, but the pure spillover part was inflated by the timing. "
      f"This makes sense: re-sorting on the same month's yield moves bonds that just fell "
      f"into higher-yield portfolios, which creates artificial co-movement between neighbouring "
      f"portfolios.\n"
      f"- **Duration** sorts are negative or near zero under every choice, as in the thesis.\n"
      f"- Most of the cumulative gain comes from two episodes: late 2015 - 2016 (energy/"
      f"high-yield sell-off and rebound) and 2020 (COVID). Phases 4-5 check how much the "
      f"result depends on them.\n")
    w("## All 24 combinations ranked by fit\n")
    w("RMSE over the three Sharpe ratios of each sort; the first column is over all six.\n")
    w(md_table(fit.reset_index().set_index("timing"), "{:.3f}"))
    w("\n## Full table\n")
    w("Every combination and variant, Sharpe on the thesis's OOS and on the full OOS that each "
      "window allows: `results/tables/04_thesis_search.csv`.\n")
    piv = tab.pivot_table(index=["sort", "timing", "sort_universe", "window"], columns="variant",
                          values="sharpe_thesis_oos").reset_index().set_index("sort")[
        ["timing", "sort_universe", "window"] + V]
    w(md_table(piv, "{:.3f}"))
    w(f"\nRun time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "04_phase2_thesis.md").write_text("\n".join(L))
    print(fit.head(8).round(3))
    print("best", best, "best investable", best_inv)


if __name__ == "__main__":
    main()

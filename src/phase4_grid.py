"""Phase 4: robustness grid -> results/06_phase4_grid.md, results/tables/06_grid.csv

Baseline = Avramov-faithful (yield, 30 EW, dense, W=60, no yield filter, no return cap,
ret_exc, all bonds, K=1). Each row changes ONE thing (plus a few SG
interactions). Every configuration is evaluated on the common OOS period
2012-09 .. 2023-12 (136 months), so the 120-month window fits.
Subperiods use a 36-month window so the OOS can start in 2005-08.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import leadlag as ll
from common import AQUA, BLUE, ORANGE, RESULTS, md_table, save_fig, style_axes

OOS = ("2012-09-30", "2023-12-31")
BASE = ll.Config(ranking="dense", window=60)
KEY_VARIANTS = ["Pi", "Omega", "Omega_d", "Omega_offd", "0-U", "0-L", "D-Total", "D-Own", "D-Cross", "MOM"]
SUBPERIODS = {"pre-2008": ("2005-01-31", "2007-12-31"), "2008-2009": ("2008-01-31", "2009-12-31"),
              "2010-2019": ("2010-01-31", "2019-12-31"), "2020-2024": ("2020-01-31", "2024-12-31")}


def grid():
    g = [("baseline", "Avramov-faithful", BASE)]
    g += [("return", "ret_texc_lead", ll.config_with(BASE, ret_col="ret_texc_lead"))]
    g += [("weighting", "value-weighted", ll.config_with(BASE, weighting="vw"))]
    g += [("n_port", str(n), ll.config_with(BASE, n_port=n)) for n in [10, 20, 50]]
    g += [("ranking", "equal-count", ll.config_with(BASE, ranking="equal"))]
    g += [("n_port", f"{n} equal-count", ll.config_with(BASE, n_port=n, ranking="equal")) for n in [10, 20, 50]]
    g += [("sort_var", s, ll.config_with(BASE, sort_var=s))
          for s in ["duration", "market_value", "ret1", "ret6", "yield_in_dur"]]
    g += [("sort_var", "rating (3 groups)", ll.config_with(BASE, sort_var="rating", ranking="equal"))]
    g += [("universe", u, ll.config_with(BASE, universe=u)) for u in ["IG", "SG"]]
    g += [("issuer_level", "issuers (permno / cusip6)", ll.config_with(BASE, issuer_level=True))]
    g += [("K", str(k), ll.config_with(BASE, K=k)) for k in [2, 3, 6]]
    g += [("window", str(wn), ll.config_with(BASE, window=wn)) for wn in [36, 120]]
    g += [("window", "expanding", ll.config_with(BASE, window=None, min_window=36))]
    # interactions that matter for the junk-vs-safe question
    g += [("SG interaction", "SG + ret_texc", ll.config_with(BASE, universe="SG", ret_col="ret_texc_lead")),
          ("SG interaction", "SG + value-weighted", ll.config_with(BASE, universe="SG", weighting="vw")),
          ("SG interaction", "SG + equal-count", ll.config_with(BASE, universe="SG", ranking="equal")),
          ("SG interaction", "SG + 10 portfolios", ll.config_with(BASE, universe="SG", n_port=10)),
          ("SG interaction", "SG + issuers", ll.config_with(BASE, universe="SG", issuer_level=True)),
          ("IG interaction", "IG + ret_texc", ll.config_with(BASE, universe="IG", ret_col="ret_texc_lead")),
          ("old filters", "drop yield <= 0 and bond returns > 100%",
           ll.config_with(BASE, yield_filter="nonpositive", max_ret=1.0)),
          ("Daria-style", "investable, equal-count, W=120, no max_ret",
           ll.Config(window=120))]
    return g


def evaluate(cfg, port=None):
    res = ll.run(cfg, port=port)
    out = []
    for v in ll.ALL_VARIANTS:
        x = ll.slice_period(res.pnl[v], *OOS)
        s = ll.stats(x)
        # mean monthly portfolio-level turnover over the formation months whose payoff
        # is in the OOS; the very first month (build-up from zero) is excluded
        to = ll.portfolio_turnover(res.weights[v]).iloc[1:]
        k = pd.offsets.MonthEnd(cfg.K)
        s["turnover_port"] = ll.slice_period(to, pd.Timestamp(OOS[0]) - k, pd.Timestamp(OOS[1]) - k).mean()
        s["variant"] = v
        out.append(s)
    return res, out


def main():
    t0 = time.time()
    rows = []
    for dim, val, cfg in grid():
        res, stats = evaluate(cfg)
        nb = res.port.n_bonds
        for s in stats:
            rows.append({"dimension": dim, "value": val, **s,
                         "n_port_eff": res.port.R.shape[1],
                         "avg_bonds_per_port": float(np.nanmean(nb.to_numpy())) if nb is not None else np.nan,
                         "min_bonds_per_port": float(np.nanmin(nb.to_numpy())) if nb is not None else np.nan,
                         "filled_port_months": res.port.n_filled, "config": cfg.label()})
        print(f"{dim:15s} {val:40s} Pi={rows[-len(stats)]['sharpe']:.2f}  ({time.time() - t0:.0f}s)")
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "tables" / "06_grid.csv", index=False)

    # subperiods (W = 36 so the OOS starts in 2005-08)
    sub_rows = []
    for name, cfg in [("all bonds", ll.config_with(BASE, window=36)),
                      ("SG only", ll.config_with(BASE, window=36, universe="SG")),
                      ("all, ret_texc", ll.config_with(BASE, window=36, ret_col="ret_texc_lead"))]:
        res = ll.run(cfg, ["Pi", "Omega_d", "Omega_offd", "0-U"])
        for per, (a, b) in SUBPERIODS.items():
            for v in ["Pi", "Omega_d", "Omega_offd", "0-U"]:
                x = ll.slice_period(res.pnl[v], a, b)
                s = ll.stats(x, boot=False)
                sub_rows.append({"sample": name, "period": per, "variant": v, **s})
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(RESULTS / "tables" / "06_subperiods.csv", index=False)

    # --- figure: Sharpe by configuration for Pi / own / spill
    piv = tab.pivot_table(index=["dimension", "value"], columns="variant", values="sharpe", sort=False)
    order = [(d, v) for d, v, _ in grid()]
    piv = piv.loc[order]
    fig, ax = plt.subplots(figsize=(9, 11))
    y = np.arange(len(piv))[::-1]
    for v, c, lab in [("Pi", BLUE, "Π (full)"), ("Omega_d", ORANGE, "Ωd (own)"), ("Omega_offd", AQUA, "Ω∅d (spill)")]:
        ax.scatter(piv[v], y, color=c, s=40, label=lab, zorder=3)
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_yticks(y, [f"{d}: {v}" for d, v in piv.index], fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(axis="x", color="#e4e3df")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Annualised Sharpe by configuration (OOS 2012-09 to 2023-12)", loc="left", fontsize=11)
    ax.set_xlabel("Sharpe ratio", fontsize=9)
    f1 = save_fig(fig, "06_sharpe_by_config.png")

    # --- markdown
    L = []
    w = L.append
    w("# 06 Phase 4: robustness grid\n")
    w("Script: `src/phase4_grid.py`. Tidy results (one row per configuration x strategy, all "
      "statistics): `results/tables/06_grid.csv`.\n")
    w("**Baseline** = the Avramov-faithful setup of Phase 3: yield sort, 30 equal-weighted "
      "portfolios, dense ranking, rolling 60-month window, no yield filter and no return cap (nothing removed), "
      "ret_exc_lead, all bonds, K = 1. Each row changes one thing. **All rows use the same OOS "
      "period, 2012-09 to 2023-12 (136 months)**, so numbers differ from Phase 3 (which starts "
      "in 2007-09). Mean in % per month; t = Newey-West, 6 lags.\n")
    w(f"![sharpe by config]({f1})\n")
    w("## Main table\n")
    show = []
    for (d, v), g in tab.groupby(["dimension", "value"], sort=False):
        gi = g.set_index("variant")
        show.append({
            "dimension": d, "value": v,
            "Π mean %": 100 * gi.loc["Pi", "mean"], "Π t": gi.loc["Pi", "t_nw6"], "Π SR": gi.loc["Pi", "sharpe"],
            "own SR": gi.loc["Omega_d", "sharpe"], "spill SR": gi.loc["Omega_offd", "sharpe"],
            "spill t": gi.loc["Omega_offd", "t_nw6"],
            "0-U SR": gi.loc["0-U", "sharpe"], "0-L SR": gi.loc["0-L", "sharpe"],
            "D-Total SR": gi.loc["D-Total", "sharpe"], "D-Cross SR": gi.loc["D-Cross", "sharpe"],
            "MOM SR": gi.loc["MOM", "sharpe"],
            "bonds/port": gi.loc["Pi", "avg_bonds_per_port"],
        })
    show = pd.DataFrame(show).set_index("dimension")
    w(md_table(show, "{:.2f}"))
    w("\nColumns: Π = Avramov full; own = Ωd; spill = Ω∅d (spillover only); 0-U / 0-L = "
      "directional spillovers; D-Total / D-Cross = Daria's raw-moment versions; MOM = plain "
      "own-portfolio momentum (Lo-MacKinlay weights Φ R_t, no estimation).\n")

    w("## Subperiods\n")
    w("Same baseline but a 36-month window, so the OOS starts in 2005-08. 'pre-2008' is short "
      "(28 months: 2005-09 to 2007-12) and the ret_exc series ends in 2023-12.\n")
    sp = sub.pivot_table(index=["sample", "period"], columns="variant", values="sharpe", sort=False)
    sp_mean = sub.pivot_table(index=["sample", "period"], columns="variant", values="mean", sort=False) * 100
    sp_n = sub.pivot_table(index=["sample", "period"], columns="variant", values="months", sort=False)
    st = pd.DataFrame({
        "months": sp_n["Pi"].astype(int),
        "Π mean %": sp_mean["Pi"], "Π SR": sp["Pi"], "own SR": sp["Omega_d"],
        "spill SR": sp["Omega_offd"], "0-U SR": sp["0-U"],
    }).reset_index().set_index("sample")
    w(md_table(st, "{:.2f}"))
    def sr(d, v, var="Pi"):
        return float(tab[(tab.dimension == d) & (tab.value == v) & (tab.variant == var)]["sharpe"].iloc[0])

    w("\n## Reading: what is robust and what is fragile\n")
    w(f"- **Robust.** The yield-sorted lead-lag profit is positive in almost every yield "
      f"configuration: number of portfolios (10-50), ranking, weighting, return series, issuer "
      f"aggregation, windows of 60 months or more. Π Sharpe stays between about 0.7 and 1.1.\n"
      f"- **Pure credit returns.** For all bonds, ret_texc gives Π Sharpe {sr('return','ret_texc_lead'):.2f} vs "
      f"{sr('baseline','Avramov-faithful'):.2f}; for SG, {sr('SG interaction','SG + ret_texc'):.2f} vs "
      f"{sr('universe','SG'):.2f}. The effect is not an interest-rate effect.\n"
      f"- **Junk vs safe.** This is the most important nuance. With ret_exc, IG bonds show the "
      f"*highest* Sharpe ({sr('universe','IG'):.2f}), but with pure credit returns IG drops to "
      f"{sr('IG interaction','IG + ret_texc'):.2f} while SG stays at {sr('SG interaction','SG + ret_texc'):.2f}. "
      f"So the IG 'predictability' is largely Treasury/rate moves (IG returns over T-bills "
      f"carry a lot of duration risk), and the credit part is concentrated in junk bonds, as "
      f"Avramov et al. find. SG results survive every SG variation tried (Sharpe "
      f"{min(sr('SG interaction', v) for v in ['SG + ret_texc','SG + value-weighted','SG + equal-count','SG + 10 portfolios']):.2f}"
      f"-{max(sr('SG interaction', v) for v in ['SG + ret_texc','SG + value-weighted','SG + equal-count','SG + 10 portfolios']):.2f}; "
      f"issuer-level {sr('SG interaction','SG + issuers'):.2f}).\n"
      f"- **Credit, not maturity.** Sorting on duration gives nothing (Π Sharpe "
      f"{sr('sort_var','duration'):.2f}); sorting on yield *within* duration terciles keeps most "
      f"of it ({sr('sort_var','yield_in_dur'):.2f}).\n"
      f"- **Other sorts.** Size (market value) {sr('sort_var','market_value'):.2f}, past 1-month return "
      f"{sr('sort_var','ret1'):.2f}, past 6-month return {sr('sort_var','ret6'):.2f}, rating with only 3 "
      f"portfolios {sr('sort_var','rating (3 groups)'):.2f}. Size is close to yield (small issues tend to "
      f"be riskier bonds; this was not checked further); the other sorts are weaker.\n"
      f"- **Horizon.** It is a one-month effect. K = 2 gives {sr('K','2'):.2f}, K = 3 gives "
      f"{sr('K','3'):.2f}. (K = 6 gives {sr('K','6'):.2f}, with a t-stat of only about 1.5.)\n"
      f"- **Window.** A 36-month window is clearly worse ({sr('window','36'):.2f}); 60, 120 and "
      f"expanding are similar. Short windows estimate the 30x30 matrix too noisily.\n"
      f"- **Ranking.** Dense ranking raises the mean profit (the extreme portfolios are smaller "
      f"and more extreme) but also the volatility; equal-count ranking gives a *higher* Sharpe "
      f"here ({sr('ranking','equal-count'):.2f} vs {sr('baseline','Avramov-faithful'):.2f}).\n"
      f"- **A warning sign: plain momentum.** The simplest rule, own-portfolio momentum "
      f"with no estimation at all (MOM), has a Sharpe of {sr('baseline','Avramov-faithful','MOM'):.2f} "
      f"in the baseline, *higher* than the estimated Π. Phase 7 looks at this.\n"
      f"- **Subperiods.** Strong before 2008 (short sample), weak in 2008-2009 for all bonds, "
      f"steady in 2010-2019 (Sharpe about 0.6-0.7), and in 2020-2023 the own part turns "
      f"negative while the spillover part stays positive, especially for SG bonds.\n")
    w(f"\nRun time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "06_phase4_grid.md").write_text("\n".join(L))
    print("wrote 06_phase4_grid.md")


if __name__ == "__main__":
    main()

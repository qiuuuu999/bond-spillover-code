"""Phase 7: is it new information? -> results/09_phase7_baselines.md

1. Simple baselines on the same portfolios: own-portfolio momentum (MOM,
   Lo-MacKinlay weights Phi R_t), static high-minus-low yield (G_N - G_1),
   equal- and value-weighted bond market.
2. Spanning regressions with Newey-West (6 lags) t-statistics: strategy
   returns on the market, on the Dick-Nielsen et al. 5-factor model
   (data/raw/factor_model.csv), and on the MOM baseline.
The factor file's dates are the month in which the return is earned (its
`market` column equals our value-weighted ret_exc market, correlation 1.000).
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm

import leadlag as ll
from common import RESULTS, md_table

AV = ll.Config(ranking="dense", window=60)
DARIA_INV = ll.Config(window=120)
FACTORS = ll.ROOT / "data/raw/factor_model.csv"
FIVE = ["Value-within-firm", "ret_6_1", "capx_gr1", "market", "Bond Age"]
END = "2023-12-31"

SAMPLES = [
    ("Daria investable (all, W=120)", DARIA_INV, ["D-Total", "D-Own", "D-Cross"], "2012-09-30"),
    ("Avramov all bonds", AV, ["Pi", "Omega_d", "Omega_offd", "0-U"], None),
    ("Avramov SG", ll.config_with(AV, universe="SG"), ["Pi", "Omega_d", "Omega_offd", "0-U"], None),
    ("Avramov SG, ret_texc", ll.config_with(AV, universe="SG", ret_col="ret_texc_lead"), ["Pi", "Omega_offd"], None),
]


def ew_market(universe):
    df = ll.load_panel()
    d = df[df["yield"] > 0]
    if universe == "SG":
        d = d[d["rating_group"] == "SG"]
    d = d[d["ret_exc_lead"].notna() & (d["ret_exc_lead"] <= 1.0)]
    m = d.groupby(d["date"] + pd.offsets.MonthEnd(1))["ret_exc_lead"].mean()
    m.index.name = "ret_month"
    return m


def reg(y, X, lags=6):
    data = pd.concat([y.rename("y"), X], axis=1).dropna()
    fit = sm.OLS(data["y"], sm.add_constant(data.drop(columns="y"))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags})
    return fit, len(data)


def main():
    t0 = time.time()
    fac = pd.read_csv(FACTORS, parse_dates=["date"]).set_index("date")
    fac.index.name = "ret_month"
    mkt = {"all": ew_market("all"), "SG": ew_market("SG")}

    base_rows, reg_rows, corr_tabs = [], [], {}
    for name, cfg, variants, start in SAMPLES:
        res = ll.run(cfg)
        start = start or res.pnl[variants[0]].dropna().index.min()
        pnl = ll.slice_period(res.pnl, start, END)
        R = ll.slice_period(res.port.R, start, END)
        hml = R.iloc[:, -1] - R.iloc[:, 0]
        uni = "SG" if cfg.universe == "SG" else "all"
        series = {v: pnl[v] for v in variants}
        series["MOM (own momentum)"] = pnl["MOM"]
        series[f"HML yield (G{R.shape[1]} - G1)"] = hml
        series[f"EW bond market ({uni})"] = ll.slice_period(mkt[uni], start, END)
        series["VW bond market (factor file)"] = ll.slice_period(fac["market"], start, END)
        for k, x in series.items():
            s = ll.stats(x.dropna(), boot=False)
            base_rows.append({"sample": name, "series": k, "months": s["months"],
                              "mean %": 100 * s["mean"], "Sharpe": s["sharpe"], "t NW6": s["t_nw6"]})
        corr_tabs[name] = pd.DataFrame(series).corr()

        for v in variants:
            y = pnl[v]
            specs = {
                "market": fac[["market"]],
                "5-factor": fac[FIVE],
                "5-factor + term + size": fac[FIVE + ["term", "Market Value*"]],
                "MOM + market": pd.concat([pnl["MOM"].rename("MOM"), fac["market"]], axis=1),
                "5-factor + MOM": pd.concat([fac[FIVE], pnl["MOM"].rename("MOM")], axis=1),
                "5-factor, excluding 2020": fac.loc[fac.index.year != 2020, FIVE],
            }
            if v in ("Omega_offd", "D-Cross"):
                own = "Omega_d" if v == "Omega_offd" else "D-Own"
                specs["own-only strategy + MOM"] = pd.concat([pnl[own].rename("own"), pnl["MOM"].rename("MOM")], axis=1)
            for sname, X in specs.items():
                fit, n = reg(y, ll.slice_period(X, start, END))
                row = {"sample": name, "strategy": v, "regressors": sname, "months": n,
                       "alpha %/month": 100 * fit.params["const"], "alpha t": fit.tvalues["const"],
                       "R2": fit.rsquared}
                for b in ["market", "MOM", "own", "term", "ret_6_1"]:
                    if b in fit.params:
                        row[f"beta {b}"] = fit.params[b]
                        row[f"t {b}"] = fit.tvalues[b]
                reg_rows.append(row)
        print(name, f"{time.time() - t0:.0f}s")

    base = pd.DataFrame(base_rows)
    regs = pd.DataFrame(reg_rows)
    base.to_csv(RESULTS / "tables" / "09_baselines.csv", index=False)
    regs.to_csv(RESULTS / "tables" / "09_spanning.csv", index=False)

    L = []
    w = L.append
    w("# 09 Phase 7: is it new information?\n")
    w("Script: `src/phase7_baselines.py`. Tables: `results/tables/09_baselines.csv`, "
      "`results/tables/09_spanning.csv`.\n")
    w("**Factor file.** The download worked: `data/raw/factor_model.csv` is a real CSV with "
      "monthly factors from 1985-03 to 2023-12: Value-within-firm, ret_6_1 (firm-level equity "
      "momentum), capx_gr1 (capex growth), market, Bond Age (the Dick-Nielsen, Feldhütter, "
      "Pedersen & Stolborg 5-factor model) plus 'Market Value*' and 'term'. Its `market` "
      "column equals our value-weighted ret_exc market return month by month (correlation "
      "1.000), so its dates mean 'month in which the return is earned', the same convention as "
      "our strategy returns.\n")
    w("## 1. Baselines on the same portfolios\n")
    w("MOM = own-portfolio momentum: weights proportional to Φ R_t (long the portfolios that "
      "did better than average last month), scaled to +1/-1. No estimation at all. HML yield = "
      "long the highest-yield portfolio, short the lowest (static, rebalanced monthly).\n")
    w(md_table(base.set_index("sample"), "{:.2f}"))
    w("\n## 2. Correlations between strategies and baselines\n")
    for name, c in corr_tabs.items():
        w(f"**{name}**\n")
        w(md_table(c, "{:.2f}"))
        w("")
    w("## 3. Spanning regressions (alpha = what is left after the regressors)\n")
    w("Alpha in % per month, Newey-West t (6 lags). '5-factor' = Value-within-firm, ret_6_1, "
      "capx_gr1, market, Bond Age.\n")
    show = regs[["sample", "strategy", "regressors", "months", "alpha %/month", "alpha t", "R2",
                 "beta ret_6_1", "t ret_6_1", "beta MOM", "t MOM", "beta own", "t own"]].set_index("sample")
    w(md_table(show, "{:.2f}"))

    def a(sample, v, spec, col="alpha t"):
        r = regs[(regs["sample"] == sample) & (regs["strategy"] == v) & (regs["regressors"] == spec)]
        return float(r[col].iloc[0])

    def bl(sample, series, col="Sharpe"):
        r = base[(base["sample"] == sample) & (base["series"] == series)]
        return float(r[col].iloc[0])

    w("\n## Reading\n")
    w(f"- **The market does not explain it.** Market-adjusted alphas are about as large as the "
      f"raw means (Avramov all Π: {a('Avramov all bonds','Pi','market','alpha %/month'):.2f}% per month, "
      f"t = {a('Avramov all bonds','Pi','market'):.2f}; SG Π: {a('Avramov SG','Pi','market','alpha %/month'):.2f}%, "
      f"t = {a('Avramov SG','Pi','market'):.2f}). This is Avramov's eq. (17) test, and we confirm it.\n"
      f"- **The 5-factor model explains a good part of it.** With the Dick-Nielsen et al. "
      f"5-factor model, the alphas fall to {a('Avramov all bonds','Pi','5-factor','alpha %/month'):.2f}% "
      f"(t = {a('Avramov all bonds','Pi','5-factor'):.2f}) for all bonds and "
      f"{a('Avramov SG','Pi','5-factor','alpha %/month'):.2f}% (t = {a('Avramov SG','Pi','5-factor'):.2f}) "
      f"for SG: no longer significant. The factor doing the work is **firm-level equity momentum "
      f"(ret_6_1)**: beta t = {a('Avramov all bonds','Pi','5-factor','t ret_6_1'):.1f} (all) and "
      f"{a('Avramov SG','Pi','5-factor','t ret_6_1'):.1f} (SG). Bonds of firms whose stock went up "
      f"tend to do well next month; the bond lead-lag strategy partly picks this up. Excluding "
      f"2020, the 5-factor alpha is only {a('Avramov all bonds','Pi','5-factor, excluding 2020','alpha %/month'):.2f}% "
      f"(t = {a('Avramov all bonds','Pi','5-factor, excluding 2020'):.2f}) for all bonds and "
      f"{a('Avramov SG','Pi','5-factor, excluding 2020','alpha %/month'):.2f}% "
      f"(t = {a('Avramov SG','Pi','5-factor, excluding 2020'):.2f}) for SG.\n"
      f"- **Plain momentum explains most of the rest.** The simplest baseline, own-portfolio "
      f"momentum with no estimation (MOM), has Sharpe {bl('Avramov all bonds','MOM (own momentum)'):.2f} (all) "
      f"and {bl('Avramov SG','MOM (own momentum)'):.2f} (SG), at least as high as the estimated "
      f"strategies, and the correlation with Π is high (tables above). Controlling for MOM and the "
      f"market, the alpha of Π is {a('Avramov all bonds','Pi','MOM + market','alpha %/month'):.2f}% "
      f"(t = {a('Avramov all bonds','Pi','MOM + market'):.2f}) for all bonds and "
      f"{a('Avramov SG','Pi','MOM + market','alpha %/month'):.2f}% (t = {a('Avramov SG','Pi','MOM + market'):.2f}) for SG.\n"
      f"- **Spillover beyond own.** The spillover-only strategy Ω∅d, after controlling for the "
      f"own-only strategy and MOM, has alpha {a('Avramov all bonds','Omega_offd','own-only strategy + MOM','alpha %/month'):.2f}% "
      f"(t = {a('Avramov all bonds','Omega_offd','own-only strategy + MOM'):.2f}) for all bonds and "
      f"{a('Avramov SG','Omega_offd','own-only strategy + MOM','alpha %/month'):.2f}% "
      f"(t = {a('Avramov SG','Omega_offd','own-only strategy + MOM'):.2f}) for SG. Daria's investable "
      f"Cross: {a('Daria investable (all, W=120)','D-Cross','own-only strategy + MOM','alpha %/month'):.2f}% "
      f"(t = {a('Daria investable (all, W=120)','D-Cross','own-only strategy + MOM'):.2f}). So in our "
      f"data there is **no significant spillover profit beyond own-portfolio momentum**.\n"
      f"- **The one partial exception is the directional 0-U strategy** (links from lower-yield to "
      f"higher-yield portfolios): after MOM and the market its alpha is still "
      f"{a('Avramov all bonds','0-U','MOM + market','alpha %/month'):.2f}% (t = {a('Avramov all bonds','0-U','MOM + market'):.2f}) "
      f"for all bonds and {a('Avramov SG','0-U','MOM + market','alpha %/month'):.2f}% "
      f"(t = {a('Avramov SG','0-U','MOM + market'):.2f}) for SG: economically large, statistically "
      f"weak.\n"
      f"- **Interpretation.** In a portfolio setting, much of what the estimated 30x30 lead-lag "
      f"matrix captures is already in the very simple rule 'buy the portfolios that just did "
      f"well', and part of it overlaps with equity momentum. MOM is not purely 'own' "
      f"predictability either: its weights Φ R_t subtract the average return, so its profit "
      f"depends on own autocovariances minus the average cross-autocovariance (Lo & MacKinlay "
      f"1990). **Any new method should be judged against MOM and the 5-factor model, not only "
      f"against zero.**\n")
    w(f"\nRun time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "09_phase7_baselines.md").write_text("\n".join(L))
    print(regs[["sample", "strategy", "regressors", "alpha %/month", "alpha t"]].round(2).to_string())


if __name__ == "__main__":
    main()

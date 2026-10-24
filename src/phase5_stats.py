"""Phase 5: statistics -> results/07_phase5_stats.md

Full statistics (mean, vol, Sharpe, NW t (6 and 12 lags), block-bootstrap 95%
CI for Sharpe, max drawdown, hit rate) for the headline strategies, plus a
multiple-testing view: number of strategies tried, Bonferroni t threshold and
the Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).
Every grid strategy already has the same statistics in results/tables/06_grid.csv.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import leadlag as ll
from common import BLUE, ORANGE, RESULTS, md_table, save_fig, style_axes

AV = ll.Config(ranking="dense", window=60)
DARIA_INV = ll.Config(window=120)
DARIA_LIT = ll.Config(window=120, timing="literal_calendar", yield_filter="none")

HEADLINES = [
    # name, config, variant, oos
    ("Daria reproduction (literal timing, NOT investable): Total", DARIA_LIT, "D-Total", ("2012-09-30", "2023-12-31")),
    ("Daria reproduction (literal timing, NOT investable): Cross", DARIA_LIT, "D-Cross", ("2012-09-30", "2023-12-31")),
    ("Daria, investable timing: Total", DARIA_INV, "D-Total", ("2012-09-30", "2023-12-31")),
    ("Daria, investable timing: Own", DARIA_INV, "D-Own", ("2012-09-30", "2023-12-31")),
    ("Daria, investable timing: Cross", DARIA_INV, "D-Cross", ("2012-09-30", "2023-12-31")),
    ("Avramov, all bonds: Π", AV, "Pi", (None, None)),
    ("Avramov, all bonds: own Ωd", AV, "Omega_d", (None, None)),
    ("Avramov, all bonds: spill Ω∅d", AV, "Omega_offd", (None, None)),
    ("Avramov, all bonds: 0-U", AV, "0-U", (None, None)),
    ("Avramov, SG: Π", ll.config_with(AV, universe="SG"), "Pi", (None, None)),
    ("Avramov, SG: own Ωd", ll.config_with(AV, universe="SG"), "Omega_d", (None, None)),
    ("Avramov, SG: spill Ω∅d", ll.config_with(AV, universe="SG"), "Omega_offd", (None, None)),
    ("Avramov, SG, ret_texc: Π", ll.config_with(AV, universe="SG", ret_col="ret_texc_lead"), "Pi", (None, "2023-12-31")),
    ("Avramov, SG, ret_texc: spill Ω∅d", ll.config_with(AV, universe="SG", ret_col="ret_texc_lead"), "Omega_offd", (None, "2023-12-31")),
    ("Avramov, IG, ret_texc: Π", ll.config_with(AV, universe="IG", ret_col="ret_texc_lead"), "Pi", (None, "2023-12-31")),
]

N_TRIALS = {
    "Phase 2 (Daria search: 2 sorts x 24 settings x 3 variants)": 2 * 24 * 3,
    "Phase 3 (2 universes x 2 returns x 2 rankings x 6 variants)": 2 * 2 * 2 * 6,
    "Phase 4 (33 configurations x 9 lead-lag variants; MOM/REV baselines not counted)": 33 * 9,
}


def expected_max_sr(n_trials, sr_var_monthly):
    """Expected best monthly Sharpe among n_trials skill-less strategies."""
    em = 0.5772156649
    return np.sqrt(sr_var_monthly) * ((1 - em) * norm.ppf(1 - 1 / n_trials)
                                      + em * norm.ppf(1 - 1 / (n_trials * np.e)))


def deflated_sharpe(x, n_trials, sr_var_monthly):
    """Probability that the true Sharpe exceeds the best Sharpe expected from
    n_trials unskilled strategies (DSR, Bailey & Lopez de Prado 2014)."""
    x = np.asarray(x, float)
    T = len(x)
    sr = x.mean() / x.std(ddof=1)                         # monthly
    g3 = pd.Series(x).skew()
    g4 = pd.Series(x).kurt() + 3.0
    sr0 = expected_max_sr(n_trials, sr_var_monthly)
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return norm.cdf(z), sr0 * np.sqrt(12)


def main():
    t0 = time.time()
    cache = {}
    rows, series = [], {}
    for name, cfg, v, (a, b) in HEADLINES:
        if cfg not in cache:
            cache[cfg] = ll.run(cfg)
        x = ll.slice_period(cache[cfg].pnl[v], a, b).dropna()
        series[name] = x
        rows.append({"strategy": name, **ll.stats(x)})
    st = pd.DataFrame(rows).set_index("strategy")
    st.to_csv(RESULTS / "tables" / "07_headline_stats.csv")

    grid = pd.read_csv(RESULTS / "tables" / "06_grid.csv")
    grid_ll = grid[~grid["variant"].isin(["MOM", "REV"])]
    n_total = sum(N_TRIALS.values())
    # (a) DSR paper: variance of the monthly Sharpe across the trials actually run
    sr_var = (grid_ll["sharpe"] / np.sqrt(12)).var()
    bonf_t = norm.ppf(1 - 0.025 / n_total)

    dsr_rows = []
    for name, x in series.items():
        row = {"strategy": name, "Sharpe": ll.sharpe(x), "t NW6": ll.newey_west_t(x.values, 6),
               f"passes Bonferroni (|t| > {bonf_t:.2f})": bool(abs(ll.newey_west_t(x.values, 6)) > bonf_t)}
        for n in [n_total, 20]:
            row[f"DSR(a) N={n}"] = deflated_sharpe(x.values, n, sr_var)[0]
        # (b) variance of the Sharpe that pure noise would produce with this sample length
        for n in [n_total, 20]:
            row[f"DSR(b) N={n}"] = deflated_sharpe(x.values, n, 1.0 / len(x))[0]
        row[f"SR0(a) N={n_total}"] = deflated_sharpe(x.values, n_total, sr_var)[1]
        row[f"SR0(b) N={n_total}"] = deflated_sharpe(x.values, n_total, 1.0 / len(x))[1]
        dsr_rows.append(row)
    dsr = pd.DataFrame(dsr_rows).set_index("strategy")
    dsr.to_csv(RESULTS / "tables" / "07_multiple_testing.csv")

    # grid-wide: how many configurations clear the bars
    g_pi = grid[grid["variant"] == "Pi"]
    n_sig_nw = int((g_pi["t_nw6"] > 1.96).sum())
    passing = grid_ll[grid_ll["t_nw6"].abs() > bonf_t]
    n_bonf = len(passing)
    n_bonf_mom = int((grid[grid["variant"] == "MOM"]["t_nw6"] > bonf_t).sum())

    # --- concentration: how much of the profit comes from a few months
    conc = []
    for name, x in series.items():
        tot = x.sum()
        no2020 = x[x.index.year != 2020]
        nocrisis = x[~x.index.year.isin([2008, 2009, 2020])]
        trimmed = x.drop(x.nlargest(5).index)
        conc.append({"strategy": name, "total (sum)": tot,
                     "share from best 10 months": x.nlargest(10).sum() / tot,
                     "share from 2020": x[x.index.year == 2020].sum() / tot,
                     "best month": f"{x.idxmax():%Y-%m} ({100 * x.max():.1f}%)",
                     "SR all": ll.sharpe(x), "SR without 2020": ll.sharpe(no2020),
                     "SR without 2008-09 and 2020": ll.sharpe(nocrisis),
                     "SR without best 5 months": ll.sharpe(trimmed),
                     "t NW6 without 2020": ll.newey_west_t(no2020.values, 6)})
    conc = pd.DataFrame(conc).set_index("strategy")
    conc.to_csv(RESULTS / "tables" / "07_concentration.csv")

    # --- forest plot of bootstrap CIs
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(st))[::-1]
    ax.hlines(y, st["sharpe_ci_lo"], st["sharpe_ci_hi"], color=BLUE, lw=2)
    ax.scatter(st["sharpe"], y, color=BLUE, s=40, zorder=3)
    lit = [i for i, n in enumerate(st.index) if "literal" in n]
    ax.scatter(st["sharpe"].iloc[lit], y[lit], color=ORANGE, s=40, zorder=4, label="not investable (reproduction only)")
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.set_yticks(y, st.index, fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax, "Sharpe ratio with 95% block-bootstrap CI (blocks of 6 months)")
    ax.grid(axis="x", color="#e4e3df")
    f1 = save_fig(fig, "07_sharpe_ci.png")

    L = []
    w = L.append
    w("# 07 Phase 5: statistics\n")
    w("Script: `src/phase5_stats.py`. The same statistics for **every** strategy in the "
      "robustness grid are in `results/tables/06_grid.csv` (columns mean, vol, sharpe, t_nw6, "
      "t_nw12, sharpe_ci_lo/hi, max_dd, hit_rate, skew).\n")
    w("Definitions: mean and vol are monthly (decimal); Sharpe is annualised (x sqrt 12); t NW6 / "
      "NW12 = Newey-West t-statistic of the mean with 6 / 12 lags; CI = 95% moving-block "
      "bootstrap interval for the Sharpe (blocks of 6 months, 2,000 draws); max_dd = largest "
      "peak-to-trough fall of the cumulative (summed) return; hit rate = share of months with a "
      "positive return.\n")
    w("OOS: Daria rows 2012-09 to 2023-12; Avramov rows 2007-09 to the end of the return "
      "series (2023-12).\n")
    w("## 1. Headline strategies\n")
    cols = ["months", "mean", "vol", "sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "t_nw6", "t_nw12",
            "max_dd", "hit_rate", "skew"]
    w(md_table(st[cols], "{:.3f}"))
    w(f"\n![CI]({f1})\n")
    w("## 2. Multiple testing\n")
    w("Strategies tried in this study (each is one return series that could have been "
      "reported as 'the' result):\n")
    for k, v in N_TRIALS.items():
        w(f"- {k}: {v}")
    w(f"- **Total: {n_total}.** (Subperiod slices and the 200 placebo runs are not counted; "
      "they are not candidate strategies.)\n")
    w(f"**Bonferroni.** With {n_total} tries, a two-sided 5% test needs |t| > {bonf_t:.2f}. "
      f"In the grid, {n_bonf} of {len(grid_ll)} lead-lag strategy series pass this bar"
      + (": " + "; ".join(f"{r.dimension} = {r.value}, {r.variant} (t = {r.t_nw6:.2f})" for r in passing.itertuples()) if n_bonf else "")
      + f". By contrast the plain own-momentum baseline (MOM) passes in {n_bonf_mom} of 33 "
      f"configurations. {n_sig_nw} of {len(g_pi)} Π strategies have NW t > 1.96. Bonferroni is "
      "very conservative here because the strategies are highly correlated (same data, small "
      "changes).\n")
    w(f"**Deflated Sharpe Ratio (DSR).** DSR is the probability that a strategy's true Sharpe "
      f"is above SR0, the Sharpe you would expect from the *best* of N worthless strategies. It "
      f"also corrects for skewness and fat tails. DSR > 0.95 is the usual bar. SR0 depends on how "
      f"spread out Sharpe ratios are across tries. We show two versions:\n"
      f"- **(a)** the spread actually observed across all {len(grid_ll)} grid lead-lag strategies "
      f"(annualised sd {np.sqrt(sr_var * 12):.2f}). This is the recipe in the DSR paper, but here "
      f"it is harsh: much of the spread comes from deliberately different designs (duration "
      f"sorts, K = 3, ...), not from luck.\n"
      f"- **(b)** the spread that pure noise would create with this many months (variance 1/T "
      f"of the monthly Sharpe, annualised sd about {np.sqrt(12 / 196):.2f} for 196 months).\n"
      f"Because our tries are strongly correlated, the effective N is much smaller than "
      f"{n_total}; we show N = {n_total} and N = 20.\n")
    w(md_table(dsr, "{:.3f}"))
    w("\n## 3. How concentrated are the profits?\n")
    w("Share of the total (summed) profit that comes from the 10 best months and from 2020, "
      "and the Sharpe ratio after removing crisis years or the 5 best months.\n")
    w(md_table(conc.drop(columns=["total (sum)"]), "{:.2f}"))
    w("\n## Reading\n")
    inv = dsr[~dsr.index.str.contains("literal")]
    av = st.filter(like='Avramov', axis=0).drop(index='Avramov, IG, ret_texc: Π')
    w(f"- **Bonferroni:** none of the headline strategies passes (needs |t| > {bonf_t:.2f}; the "
      f"best headline t is {st['t_nw6'].max():.2f}).\n"
      f"- **DSR (a), observed spread:** no investable strategy reaches 0.95 even with N = 20 "
      f"(best {inv['DSR(a) N=20'].max():.2f}, {inv['DSR(a) N=20'].idxmax()}). With N = {n_total} "
      f"all are below {inv[f'DSR(a) N={n_total}'].max():.2f}.\n"
      f"- **DSR (b), noise spread:** with N = 20, {int((inv['DSR(b) N=20'] > 0.95).sum())} of "
      f"{len(inv)} investable headline strategies pass 0.95; with N = {n_total}, "
      f"{int((inv[f'DSR(b) N={n_total}'] > 0.95).sum())} pass.\n"
      f"- **Bootstrap CIs.** For the investable all-bond and SG strategies, the 95% CIs exclude "
      f"zero, but they are wide (for a Sharpe of about 0.8, roughly 0.3 to 1.3). With 136-196 "
      f"months a Sharpe ratio is measured with a standard error of about 0.3.\n"
      f"- **IG with pure credit returns** is not significant (Sharpe "
      f"{st.loc['Avramov, IG, ret_texc: Π', 'sharpe']:.2f}, CI includes zero).\n"
      f"- **Drawdowns** of the Avramov strategies (excluding IG) are {-100*av['max_dd'].max():.0f}-"
      f"{-100*av['max_dd'].min():.0f}% (sum of monthly returns) against a mean of "
      f"{100*av['mean'].min():.1f}-{100*av['mean'].max():.1f}% a month: losses come in long streaks.\n"
      f"- **Concentration.** For the Avramov strategies, the 10 best months (of 196) deliver "
      f"{100*conc.loc['Avramov, all bonds: Π','share from best 10 months']:.0f}% (all) and "
      f"{100*conc.loc['Avramov, SG: Π','share from best 10 months']:.0f}% (SG) of the total profit; "
      f"2020 alone delivers {100*conc.loc['Avramov, all bonds: Π','share from 2020']:.0f}%. Without "
      f"2020 the Π Sharpe falls to {conc.loc['Avramov, all bonds: Π','SR without 2020']:.2f} (all) and "
      f"{conc.loc['Avramov, SG: Π','SR without 2020']:.2f} (SG); without the 5 best months to "
      f"{conc.loc['Avramov, all bonds: Π','SR without best 5 months']:.2f} and "
      f"{conc.loc['Avramov, SG: Π','SR without best 5 months']:.2f}. The strategy is to a large "
      f"extent a 'crisis rebound' strategy: it earns most when credit markets crash and recover "
      f"(March 2020 alone: +34% for Π). Still, without 2020 the NW t-statistics stay between "
      f"{conc.filter(like='Avramov', axis=0).drop(index='Avramov, IG, ret_texc: Π')['t NW6 without 2020'].min():.1f} and "
      f"{conc.filter(like='Avramov', axis=0)['t NW6 without 2020'].max():.1f}, so it is not only one episode.\n")
    w(f"- **Honest summary:** the evidence is individually significant at conventional levels "
      f"(t about {av['t_nw6'].min():.1f}-{av['t_nw6'].max():.1f}) and robust across many design choices, but it does not survive the "
      f"strictest multiple-testing corrections. It is real-looking but not overwhelming.\n")
    w(f"\nRun time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "07_phase5_stats.md").write_text("\n".join(L))
    print(st[["months", "mean", "sharpe", "sharpe_ci_lo", "sharpe_ci_hi", "t_nw6", "max_dd"]].round(3).to_string())
    print(dsr.round(3).to_string())
    print("bonf", bonf_t, n_bonf, n_sig_nw, "sr sd ann", np.sqrt(sr_var * 12))


if __name__ == "__main__":
    main()

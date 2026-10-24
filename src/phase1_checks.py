"""Phase 1: correctness checks -> results/03_phase1_checks.md

1. pytest suite (tests/test_leadlag.py), output saved.
2. Synthetic: planted link (portfolio 30 leads 20 with coefficient 0.2) and
   no-link null, many simulated paths.
3. Placebo: shuffle the time order of the REAL portfolio returns, 100 times.
"""
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import leadlag as ll
from common import BLUE, ORANGE, RESULTS, md_table, save_fig, style_axes

sys.path.insert(0, str(ll.ROOT / "tests"))
from test_leadlag import simulate  # noqa: E402

MAIN = ["D-Total", "D-Own", "D-Cross", "Pi", "Omega", "Omega_d", "Omega_offd"]


def synthetic(n_paths=50):
    rows = []
    for planted in [0.2, 0.0]:
        for seed in range(n_paths):
            R = simulate(T=257, planted=planted, seed=1000 + seed)
            port = ll.Portfolios(R=R, n_bonds=None, members=None, n_filled=0, cost=None)
            res = ll.run(ll.Config(window=60), MAIN, port=port)
            est = ll.estimate(R.to_numpy(), 1)
            coef = est["omega"][19, 29] / R[30].var()
            row = {"planted": planted, "seed": seed, "coef_20_on_30": coef}
            row.update({v: ll.sharpe(res.pnl[v]) for v in MAIN})
            rows.append(row)
    return pd.DataFrame(rows)


def placebo(cfg, n_rep=100, seed=0):
    port = ll.form_portfolios(cfg)
    actual = ll.run(cfg, MAIN, port=port).pnl.apply(ll.sharpe)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_rep):
        perm = rng.permutation(len(port.R))
        Rs = pd.DataFrame(port.R.to_numpy()[perm], index=port.R.index, columns=port.R.columns)
        p2 = ll.Portfolios(R=Rs, n_bonds=None, members=None, n_filled=0, cost=None)
        rows.append(ll.run(cfg, MAIN, port=p2).pnl.apply(ll.sharpe))
    return actual, pd.DataFrame(rows)


def main():
    t0 = time.time()
    L = []
    w = L.append
    w("# 03 Phase 1: correctness checks\n")
    w("Script: `src/phase1_checks.py`. Tests: `tests/test_leadlag.py`. Module: `src/leadlag.py`.\n")

    # 1. pytest
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        str(ll.ROOT / "tests")], capture_output=True, text=True, cwd=ll.ROOT)
    tail = r.stdout.strip().splitlines()[-1]
    w("## 1. Unit tests (pytest)\n")
    w(f"Result: **{tail}** (exit code {r.returncode}).\n")
    w("What is tested:\n"
      "- **Timing.** Lagging `ret_exc_lead` by one calendar month gives the return earned in "
      "month t. Across a gap in a bond's history the lag is missing, never the return from "
      "an older month (toy panel, and the full real panel). The row-shift version that does "
      "cross gaps is kept only for the Daria reproduction.\n"
      "- **Investable timing.** Sort on the row dated t; the return used is the lead on the "
      "same row; it is dated t+1.\n"
      "- **Ranking.** Equal-count groups differ in size by at most one bond; dense groups are "
      "monotone, ties share a group, outliers go to the top group.\n"
      "- **Weights.** Every month, longs sum to +1 and shorts to -1 for all 11 variants "
      "(synthetic and real data).\n"
      "- **No look-ahead.** Overwriting every return after month t with 99 does not change "
      "any weight formed at or before t (windows 60, 36 with K=3, expanding). The first "
      "position needs a full window. The payoff is exactly K months after formation. On "
      "real data the 120-month window gives OOS 2012-09 to 2023-12, 136 months = Daria's.\n"
      "- **Decomposition.** Avramov eq. (11) and eq. (12) both add up to ||Phi M||_F^2.\n"
      "- **Synthetic.** A planted link is recovered (see below) and the null gives Sharpe ~ 0.\n")
    (RESULTS / "tables").mkdir(exist_ok=True, parents=True)
    (RESULTS / "tables" / "03_pytest_output.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        (RESULTS / "STOP_REASON.md").write_text("pytest failed:\n\n```\n" + r.stdout + "\n```\n")
        raise SystemExit("tests failed")

    # 2. synthetic
    syn = synthetic()
    syn.to_csv(RESULTS / "tables" / "03_synthetic.csv", index=False)
    w("## 2. Synthetic data\n")
    w("50 simulated paths of 257 months (our sample length) x 30 portfolios: a common "
      "factor with loadings 0.5..1.5, idiosyncratic noise (2% monthly), and in the 'planted' "
      "case r_20,t+1 += 0.2 x r_30,t. Strategies use a rolling 60-month window.\n")
    tab = []
    for p in [0.2, 0.0]:
        row = {"case": f"planted = {p}",
               "est. coef 20<-30 (mean, sd)":
                   f"{syn.loc[syn.planted == p, 'coef_20_on_30'].mean():.3f} "
                   f"({syn.loc[syn.planted == p, 'coef_20_on_30'].std():.3f})"}
        for v in MAIN:
            s = syn.loc[syn.planted == p, v]
            row[v] = f"{s.mean():.2f} ({s.std():.2f})"
        tab.append(row)
    w("Mean (sd) of the annualised Sharpe ratio across the 50 paths:\n")
    w(md_table(pd.DataFrame(tab).set_index("case")))
    w("\nReading: with a planted link the estimated coefficient is close to 0.2 and the "
      "spillover-only strategies (D-Cross, Omega_offd) earn a clearly positive Sharpe. "
      "Own-only is also positive because receiver 20 is correlated with transmitter 30 "
      "through the common factor, so 20's own lag carries some of 30's signal. With no "
      "planted link every variant is centred on zero.\n")

    # 3. placebo
    w("## 3. Placebo: shuffled time order of the real portfolio returns\n")
    w("The 30 portfolio returns of each month are kept together (cross-section intact) but "
      "the months are put in random order, which destroys any lead-lag relation. 100 "
      "shuffles per configuration.\n")
    cfgs = {
        "Daria-style (yield, 30 EW equal-count, W=120)": ll.Config(window=120),
        "Avramov-style (yield, 30 EW dense, W=60, max ret 100%)": ll.Config(window=60, ranking="dense", max_ret=1.0),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (name, cfg) in zip(axes, cfgs.items()):
        actual, pl = placebo(cfg)
        pl.to_csv(RESULTS / "tables" / f"03_placebo_{'daria' if 'Daria' in name else 'avramov'}.csv", index=False)
        tab = pd.DataFrame({
            "actual Sharpe": actual,
            "placebo mean": pl.mean(), "placebo sd": pl.std(),
            "placebo 5%": pl.quantile(0.05), "placebo 95%": pl.quantile(0.95),
            "share placebo >= actual": (pl >= actual).mean(),
        })
        tab.index.name = "variant"
        w(f"**{name}**\n")
        w(md_table(tab, "{:.3f}"))
        w("")
        key = "D-Total" if "Daria" in name else "Pi"
        ax.hist(pl[key], bins=20, color=BLUE)
        ax.axvline(actual[key], color=ORANGE, lw=2, label=f"actual {actual[key]:.2f}")
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax, f"Placebo Sharpe, {key}: {name.split(' (')[0]}", "count")
    f = save_fig(fig, "03_placebo.png")
    w(f"![placebo]({f})\n")
    w("Reading:\n"
      "- The covariance-based variants (Omega, Omega_d, Omega_offd) are centred on zero after "
      "shuffling, so the machinery does not create profits out of nothing.\n"
      "- The raw-moment variants (Daria's D-Total/D-Own/D-Cross, and Avramov's full Pi) are "
      "centred a little above zero (about 0.06-0.19). Their matrix contains mu mu', a static "
      "bet that portfolios with high average returns keep them; shuffling months does not "
      "destroy average returns. This is Avramov's 'static' (cross-sectional) component, not a "
      "lead-lag effect. It is one reason to look at the Omega variants for 'pure' spillovers.\n"
      "- 'share placebo >= actual' is a permutation p-value. For all variants it is at most "
      "0.05: the actual lead-lag profits are far in the right tail of the placebo.\n")
    w(f"Run time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "03_phase1_checks.md").write_text("\n".join(L))
    print("wrote results/03_phase1_checks.md")


if __name__ == "__main__":
    main()

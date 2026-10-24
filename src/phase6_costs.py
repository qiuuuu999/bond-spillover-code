"""Phase 6: implementability -> results/08_phase6_costs.md

Turnover and net-of-cost performance of the main investable strategies.
Two cost bases:
  portfolio-level  sum_p |dw_p| * c_p           (Avramov eq. 16)
  bond-level       sum_i |dh_i| * c_i           (also charges bonds moving
                                                 in and out of portfolios)
Costs: flat one-way 0/10/25/50/100 bps, and rating-based
(IG+ 15, IG- 20, SG 40 bps one-way). Turnover-reduced variant: weights
averaged over the last 3 formation months, then rescaled to +1/-1.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import leadlag as ll
from common import AQUA, BLUE, ORANGE, RESULTS, md_table, save_fig, style_axes

AV = ll.Config(ranking="dense", window=60)
DARIA_INV = ll.Config(window=120)
FLAT_BPS = [0, 10, 25, 50, 100]
STRATS = [
    ("Daria investable: Total", DARIA_INV, "D-Total", "2012-09-30"),
    ("Daria investable: Cross", DARIA_INV, "D-Cross", "2012-09-30"),
    ("Avramov all: Π", AV, "Pi", None),
    ("Avramov all: own Ωd", AV, "Omega_d", None),
    ("Avramov all: spill Ω∅d", AV, "Omega_offd", None),
    ("Avramov SG: Π", ll.config_with(AV, universe="SG"), "Pi", None),
    ("Avramov SG: own Ωd", ll.config_with(AV, universe="SG"), "Omega_d", None),
    ("Avramov SG: spill Ω∅d", ll.config_with(AV, universe="SG"), "Omega_offd", None),
    ("Avramov SG, ret_texc: Π", ll.config_with(AV, universe="SG", ret_col="ret_texc_lead"), "Pi", None),
    ("Baseline MOM, all (Avramov portfolios)", AV, "MOM", None),
    ("Baseline MOM, SG (Avramov portfolios)", ll.config_with(AV, universe="SG"), "MOM", None),
]
END = "2023-12-31"


def smoothed(res, variant, k=3):
    """Average the last k weight vectors and rescale to +1/-1."""
    W = res.weights[variant]
    S = W.rolling(k, min_periods=1).mean()
    S = S.apply(lambda r: pd.Series(ll.normalize(r.to_numpy()), index=r.index), axis=1)
    return ll.Result(res.cfg, res.port, {variant: S}, None)


def evaluate(name, res, variant, start):
    gross = ll.slice_period(ll.payoffs(res.port.R, res.weights[variant], res.cfg.K), start, END)
    to_p = ll.portfolio_turnover(res.weights[variant]).iloc[1:]
    to_b = ll.bond_turnover(res, variant).iloc[1:]
    to_b = ll.slice_period(to_b, start, END)
    to_p = to_p[to_p.index.isin([d - pd.offsets.MonthEnd(res.cfg.K) for d in gross.index])]
    row = {"strategy": name, "months": len(gross), "gross mean %": 100 * gross.mean(),
           "gross SR": ll.sharpe(gross),
           "turnover port.": to_p.mean(), "turnover bond": to_b.mean()}
    nets = {}
    for base, fn in [("port", ll.portfolio_cost), ("bond", ll.bond_cost)]:
        for bps in FLAT_BPS + ["rating"]:
            c = fn(res, variant, None if bps == "rating" else bps / 1e4)
            net = (gross - c.reindex(gross.index).fillna(0.0))
            nets[(base, bps)] = net
            row[f"{base} net SR @{bps}"] = ll.sharpe(net)
            row[f"{base} net mean % @{bps}"] = 100 * net.mean()
        row[f"{base} net t @rating"] = ll.newey_west_t(nets[(base, 'rating')].values, 6)
        row[f"break-even bps ({base})"] = 1e4 * gross.mean() / (to_p.mean() if base == "port" else to_b.mean())
    return row, nets


def main():
    t0 = time.time()
    rows, curves, cache = [], {}, {}
    for name, cfg, v, start in STRATS:
        if cfg not in cache:
            cache[cfg] = ll.run(cfg)
        res = cache[cfg]
        start = start or res.pnl[v].dropna().index.min()
        r, nets = evaluate(name, res, v, start)
        rows.append(r)
        curves[name] = nets
        if v in ("Pi", "D-Total"):
            sres = smoothed(res, v)
            r2, nets2 = evaluate(name + " [3-month smoothed]", sres, v, start)
            rows.append(r2)
            curves[name + " [3-month smoothed]"] = nets2
        print(f"{name:45s} {time.time() - t0:.0f}s")
    tab = pd.DataFrame(rows).set_index("strategy")
    tab.to_csv(RESULTS / "tables" / "08_costs.csv")

    # --- figure: net Sharpe vs flat cost (bond-level)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    picks = [("Avramov all: Π", BLUE), ("Avramov SG: Π", ORANGE),
             ("Avramov SG: Π [3-month smoothed]", AQUA), ("Daria investable: Total", "#eda100")]
    for ax, base in zip(axes, ["port", "bond"]):
        for name, c in picks:
            ys = [tab.loc[name, f"{base} net SR @{b}"] for b in FLAT_BPS]
            ax.plot(FLAT_BPS, ys, color=c, lw=2, marker="o", ms=5, label=name)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xlabel("one-way cost (bps)", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        title = "portfolio-level turnover (Avramov eq. 16)" if base == "port" else "bond-level turnover"
        style_axes(ax, f"Net Sharpe vs cost: {title}", "annualised Sharpe")
    f1 = save_fig(fig, "08_net_sharpe_vs_cost.png")

    L = []
    w = L.append
    w("# 08 Phase 6: implementability (turnover and trading costs)\n")
    w("Script: `src/phase6_costs.py`. Full table: `results/tables/08_costs.csv`.\n")
    w("**Turnover** is the monthly sum of absolute changes in positions. The strategy is +1 "
      "long and -1 short (gross 2), so a turnover of 2 means 'the whole book is replaced every "
      "month' and 4 means 'flipped from long to short'.\n"
      "- *portfolio-level* (Avramov eq. 16): only changes in the 30 portfolio weights.\n"
      "- *bond-level*: changes in each bond's holding, which also counts bonds entering and "
      "leaving a portfolio when the yield sort is redone. This is what a real investor trades.\n")
    w("**Costs** are one-way (paid on every unit traded). Rating-based: IG+ 15 bps, IG- 20 "
      "bps, SG 40 bps one-way, i.e. half of Avramov's average round trips (52 bps all, 81 bps "
      "NIG, p. 18). This is our assumption: we have no bid-ask data. **Break-even** = the flat "
      "one-way cost that makes the net mean exactly zero.\n")
    w("**Smoothed variant**: positions averaged over the last 3 months, rescaled to +1/-1.\n")
    w(f"![net sharpe vs cost]({f1})\n")
    w("## Turnover, break-even and rating-based net results\n")
    t1 = tab[["months", "gross mean %", "gross SR", "turnover port.", "turnover bond",
              "break-even bps (port)", "break-even bps (bond)",
              "port net SR @rating", "bond net SR @rating", "bond net mean % @rating", "bond net t @rating"]]
    w(md_table(t1, "{:.2f}"))
    w("\n## Net Sharpe at flat one-way costs\n")
    for base in ["port", "bond"]:
        w(f"**{base}-level turnover**\n")
        t2 = tab[[f"{base} net SR @{b}" for b in FLAT_BPS]]
        t2.columns = [f"{b} bps" for b in FLAT_BPS]
        w(md_table(t2, "{:.2f}"))
        w("")

    def g(n, c):
        return tab.loc[n, c]
    w("## Reading\n")
    w(f"- **Turnover is high.** The estimated strategies replace a large part of the book every "
      f"month: about {g('Avramov all: Π', 'turnover port.'):.1f} (portfolio-level) and "
      f"{g('Avramov all: Π', 'turnover bond'):.1f} (bond-level) for Avramov Π on all bonds. The "
      f"bond-level number is higher because the yield sort moves bonds between portfolios.\n"
      f"- **Break-even costs** (bond-level) are about {g('Avramov all: Π', 'break-even bps (bond)'):.0f} bps "
      f"one-way for all bonds and {g('Avramov SG: Π', 'break-even bps (bond)'):.0f} bps for SG. "
      f"Realistic one-way costs for junk bonds are about 25-50 bps (more in a crisis), so the "
      f"margin is thin.\n"
      f"- **Rating-based costs** (bond-level): net Sharpe "
      f"{g('Avramov all: Π', 'bond net SR @rating'):.2f} (all, Π), "
      f"{g('Avramov SG: Π', 'bond net SR @rating'):.2f} (SG, Π), "
      f"{g('Avramov SG: spill Ω∅d', 'bond net SR @rating'):.2f} (SG, spillover only).\n"
      f"- **Smoothing** cuts bond-level turnover from {g('Avramov SG: Π', 'turnover bond'):.1f} to "
      f"{g('Avramov SG: Π [3-month smoothed]', 'turnover bond'):.1f} (SG) and changes the rating-based "
      f"net Sharpe from {g('Avramov SG: Π', 'bond net SR @rating'):.2f} to "
      f"{g('Avramov SG: Π [3-month smoothed]', 'bond net SR @rating'):.2f}; gross Sharpe goes from "
      f"{g('Avramov SG: Π', 'gross SR'):.2f} to {g('Avramov SG: Π [3-month smoothed]', 'gross SR'):.2f} "
      f"(the signal is a one-month signal, so smoothing also dilutes it).\n"
      f"- **The two turnover measures are close.** Bond-level turnover is only about 15-25% higher "
      f"than portfolio-level, so Avramov's eq. (16) does not badly understate costs here. The main "
      f"cost driver is that the positions themselves flip almost completely every month "
      f"(turnover close to 2 = the whole long-short book).\n"
      f"- **After realistic costs nothing is significant.** With rating-based costs the net "
      f"t-statistics (bond-level) are {tab[tab.index.str.startswith('Avramov')]['bond net t @rating'].min():.1f} to "
      f"{tab[tab.index.str.startswith('Avramov')]['bond net t @rating'].max():.1f} for the Avramov strategies "
      f"and the net Sharpe ratios are {tab[tab.index.str.startswith('Avramov')]['bond net SR @rating'].min():.2f}-"
      f"{tab[tab.index.str.startswith('Avramov')]['bond net SR @rating'].max():.2f}. Daria's investable strategy is near zero or negative "
      f"after costs. The pure spillover strategies lose most of their profit to costs.\n"
      f"- The 'realistic' cost range for junk bonds (25-50 bps one-way) comes from Avramov's own "
      f"TRACE estimates (81 bps round trip for NIG) and Edwards, Harris & Piwowar (2007), as cited "
      f"in Avramov p. 18. Costs are much higher in crises, and a large part of the gross profit "
      f"comes from crisis months (March 2020 alone, see Phase 5), so a flat cost is probably "
      f"too kind.\n")
    w(f"\nRun time: {time.time() - t0:.0f} s.\n")
    (RESULTS / "08_phase6_costs.md").write_text("\n".join(L))
    print(t1.round(2).to_string())


if __name__ == "__main__":
    main()

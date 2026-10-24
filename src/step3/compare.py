"""Comparison table and figure for the Step 3 report (reads saved tables only).

-> results/tables/step3_comparison.csv, results/figures/step3_dev_net_sharpe.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import harness as h
from common import AQUA, BLUE, MUTED, ORANGE, md_table, save_fig, style_axes


def main():
    conf = pd.read_csv(h.TABLES / "step3_all_configs_dev.csv")
    bench = pd.read_csv(h.TABLES / "step3_M1_dev.csv").query("method == 'benchmark'")
    hold = pd.read_csv(h.TABLES / "step3_holdout.csv").query("universe == 'SG'")
    plc = {m: json.loads((h.TABLES / f"step3_{m}_placebo.json").read_text()) for m in ["M1", "M2", "M3", "M4", "M5"]}
    win = json.loads(h.WINNER_FILE.read_text())

    # best configuration of each method by dev net Sharpe (eligible only), plus the winner
    best = conf[conf["eligible"]].sort_values("net SR", ascending=False).groupby("method").head(1)
    best = best.set_index("method").sort_index()
    rows = []
    for name in ["MOM", "Pi"]:
        b = bench.set_index("config").loc[name]
        hd = hold[(hold["strategy"] == name) & (hold["sample"] == "holdout")].iloc[0]
        hx = hold[(hold["strategy"] == name) & (hold["sample"] == "holdout excl. 2020")].iloc[0]
        rows.append({"row": f"benchmark {name}", "dev gross SR": b["gross SR"], "dev net SR": b["net SR"],
                     "dev alpha t (MOM+5f)": b["alpha MOM+5f t"], "dev turnover": b["turnover"],
                     "hold gross SR": hd["gross SR"], "hold net SR": hd["net SR"],
                     "hold net SR excl. 2020": hx["net SR"], "hold alpha t (MOM+5f)": hd["alpha MOM+5f t"]})
    for m, r in best.iterrows():
        row = {"row": f"{m} best: {r['config']}", "dev gross SR": r["gross SR"], "dev net SR": r["net SR"],
               "dev alpha t (MOM+5f)": r["alpha MOM+5f t"], "dev turnover": r["turnover"]}
        rows.append(row)
    w = conf.set_index("config").loc[win["label"]]
    hd = hold[(hold["strategy"] == win["label"]) & (hold["sample"] == "holdout")].iloc[0]
    hx = hold[(hold["strategy"] == win["label"]) & (hold["sample"] == "holdout excl. 2020")].iloc[0]
    rows.append({"row": f"WINNER {win['label']}", "dev gross SR": w["gross SR"], "dev net SR": w["net SR"],
                 "dev alpha t (MOM+5f)": w["alpha MOM+5f t"], "dev turnover": w["turnover"],
                 "hold gross SR": hd["gross SR"], "hold net SR": hd["net SR"],
                 "hold net SR excl. 2020": hx["net SR"], "hold alpha t (MOM+5f)": hd["alpha MOM+5f t"]})
    comp = pd.DataFrame(rows).set_index("row")
    comp.to_csv(h.TABLES / "step3_comparison.csv")

    # figure: dev net Sharpe of all 36 configurations, benchmarks as reference lines
    c = conf.sort_values("net SR")
    fig, ax = plt.subplots(figsize=(8, 8))
    col = np.where(c["alpha MOM+5f t"] > 1.5, ORANGE, BLUE)
    col = np.where(~c["eligible"], "#b5b3ad", col)
    ax.barh(c["config"], c["net SR"], color=col, height=0.6)
    for name, cc, ls in [("MOM", AQUA, "-"), ("Pi", MUTED, "--")]:
        v = bench.set_index("config").loc[name, "net SR"]
        ax.axvline(v, color=cc, lw=2, ls=ls)
        ax.annotate(f"{name} {v:.2f}", (v, len(c) - 0.5), xytext=(3, 0), textcoords="offset points",
                    fontsize=8, color=MUTED)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.tick_params(axis="y", labelsize=8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="alpha t vs MOM+5f > 1.5 (qualifies)"),
                       Patch(color=BLUE, label="does not qualify"),
                       Patch(color="#b5b3ad", label="control, not eligible")],
              frameon=False, fontsize=8, loc="lower right")
    style_axes(ax, "All 36 configurations: dev net Sharpe (SG, ret_texc, rating-based costs)",
               None)
    ax.grid(axis="x", color="#e4e3df")
    f = save_fig(fig, "step3_dev_net_sharpe.png")

    allc = conf[["config", "description", "eligible", "gross SR", "t NW6", "turnover", "net SR",
                 "break-even bps", "alpha MOM+5f t", "corr MOM"]].set_index("config")
    pl = pd.DataFrame(plc).T[["real gross SR", "placebo mean SR", "placebo 95th pct", "p-value"]]
    pl.index.name = "method (main config)"
    (h.TABLES / "step3_comparison.md").write_text(
        md_table(comp, "{:.2f}") + "\n\n" + md_table(allc, "{:.2f}") + "\n\n" + md_table(pl, "{:.2f}") + f"\n\n{f}\n")
    print(md_table(comp, "{:.2f}"))
    print(md_table(pl, "{:.3f}"))


if __name__ == "__main__":
    main()

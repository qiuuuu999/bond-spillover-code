"""Comparison table and figure for the Step 4 report (reads saved tables only).

-> results/tables/step4_comparison.csv/.md, results/figures/step4_dev_net_sharpe.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common4 as c4
from common4 import h
from common import AQUA, BLUE, MUTED, ORANGE, md_table, save_fig, style_axes


def main():
    allc = pd.read_csv(h.TABLES / "step4_all66_dev.csv")
    s4 = allc[allc["track"].str.startswith("Step 4")].copy()
    bench = pd.read_csv(h.TABLES / "step4_A_dev.csv").query("method == 'benchmark'").set_index("config")
    hold = pd.read_csv(h.TABLES / "step4_holdout.csv")
    win = json.loads(c4.WINNER4.read_text())

    rows = []
    for name in ["MOM", "Pi"]:
        b = bench.loc[name]
        rows.append({"config": name, "track": "benchmark-v1", "description": f"benchmark {name}",
                     "eligible": False, "dev gross SR": b["gross SR"], "dev net SR": b["net SR"],
                     "dev turnover": b["turnover"], "dev break-even bps": b["break-even bps"],
                     "dev alpha t (MOM+5f)": b["alpha MOM+5f t"]})
    for _, r in s4.iterrows():
        rows.append({"config": r["config"], "track": r["track"].replace("Step 4 ", "Track "),
                     "description": r["description"], "eligible": bool(r["eligible"]),
                     "dev gross SR": r["gross SR"], "dev net SR": r["net SR"], "dev turnover": r["turnover"],
                     "dev break-even bps": r["break-even bps"], "dev alpha t (MOM+5f)": r["alpha MOM+5f t"]})
    comp = pd.DataFrame(rows).set_index("config")
    comp["qualifies (alpha t > 1.5)"] = comp["eligible"] & (comp["dev alpha t (MOM+5f)"] > c4.ALPHA_BAR)
    comp["dev net SR > MOM and Pi"] = comp["dev net SR"] > max(bench.loc["MOM", "net SR"], bench.loc["Pi", "net SR"])
    for samp, col in [("2019+", "2019+ net SR"), ("2019+ excl. 2020", "2019+ excl. 2020 net SR")]:
        hs = hold[hold["sample"] == samp].set_index("strategy")["net SR"]
        comp[col] = comp.index.map(hs)
    comp.to_csv(h.TABLES / "step4_comparison.csv")
    (h.TABLES / "step4_comparison.md").write_text(md_table(comp, "{:.2f}") + "\n")

    c = s4.sort_values("net SR")
    fig, ax = plt.subplots(figsize=(8, 8))
    col = np.where(c["track"] == "Step 4 C", MUTED, np.where(c["alpha MOM+5f t"] > c4.ALPHA_BAR, ORANGE, BLUE))
    col = np.where((~c["eligible"].astype(bool)) & (c["track"] != "Step 4 C"), "#b5b3ad", col)
    ax.barh(c["config"] + "  " + c["description"].str.slice(0, 38), c["net SR"], color=col, height=0.6)
    for (name, cc, ls), dy in zip([("MOM", AQUA, "-"), ("Pi", MUTED, "--")], [0.2, 1.0]):
        v = bench.loc[name, "net SR"]
        ax.axvline(v, color=cc, lw=2, ls=ls)
        ax.annotate(f"{name} {v:.2f}", (v, len(c) - 1 + dy), xytext=(3, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, va="bottom")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.tick_params(axis="y", labelsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="Track A/B, alpha t > 1.5 (qualifies)"),
                       Patch(color=BLUE, label="Track A/B, does not qualify"),
                       Patch(color="#b5b3ad", label="control, not eligible"),
                       Patch(color=MUTED, label="Track C, ASSUMED cost, not eligible")],
              frameon=False, fontsize=8, loc="upper left")
    style_axes(ax, f"Step 4, all 30 configurations: dev net Sharpe (SG; winner {win['label']})", None)
    ax.grid(axis="x", color="#e4e3df")
    f = save_fig(fig, "step4_dev_net_sharpe.png")
    print(md_table(comp, "{:.2f}"))
    print(f)


if __name__ == "__main__":
    main()

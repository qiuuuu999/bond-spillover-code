"""Where do the flagged bonds land? -> results/10_yield_flags.md,
results/tables/10_flag_counts.csv

Main spec removes NOTHING: no yield filter (only missing yields are excluded,
they cannot be sorted) and no cap on bond returns. Flags: yield <= 0 (old
rule B), yield > 1 (rule C), return > 1 (Avramov's old cap; flagged on the
return in the holding month). Counts are bonds held in each portfolio (sorted
AND with a return in the holding month), per return month and portfolio, for
the main configurations.
"""
import pandas as pd

import leadlag as ll
from common import RESULTS, md_table

AV = ll.Config(ranking="dense", window=60)
CONFIGS = [
    ("Avramov all (dense, 30)", AV),
    ("Avramov SG (dense, 30)", ll.config_with(AV, universe="SG")),
    ("Avramov IG (dense, 30)", ll.config_with(AV, universe="IG")),
    ("Daria investable (equal-count, 30)", ll.Config(window=120)),
]
# count column, members flag column, label
FLAGS = [("n_yield_le0", "flag_nonpos", "yield<=0"),
         ("n_yield_gt1", "flag_gt1", "yield>1"),
         ("n_ret_gt1", "flag_ret_gt1", "return>1")]
COLS = [c for c, _, _ in FLAGS]


def counts(port):
    m = port.members
    g = m.groupby(["ret_month", "group"])
    return pd.DataFrame({"n_bonds": g.size(),
                         **{c: g[f].sum() for c, f, _ in FLAGS}}).reset_index()


def main():
    tidy, summ, by_group, big = [], [], {}, None
    for name, cfg in CONFIGS:
        port = ll.form_portfolios(cfg)
        c = counts(port)
        c.insert(0, "config", name)
        tidy.append(c)
        n = port.R.shape[1]
        tot = c[["n_bonds"] + COLS].sum()
        e = {k: c.loc[c["group"] == k, COLS].sum() for k in (1, n)}
        row = {"config": name, "months": c["ret_month"].nunique(),
               "bond-months held": int(tot["n_bonds"])}
        for col, _, lab in FLAGS:
            row[f"{lab} bond-months"] = int(tot[col])
            row[f"{lab} in group 1 (lowest)"] = int(e[1][col])
            row[f"{lab} in group N (highest)"] = int(e[n][col])
            row[f"months with any {lab}"] = int((c.groupby("ret_month")[col].sum() > 0).sum())
            row[f"max {lab} in one portfolio-month"] = int(c[col].max())
        summ.append(row)
        by_group[name] = c.groupby("group")[["n_bonds"] + COLS].sum()
        if big is None:   # list of the return > 1 bond-months in the main spec
            m = port.members[port.members["flag_ret_gt1"]]
            b = ll.bond_panel(cfg)
            big = m.merge(b[["ret_month", "key", "ret", "yield"]], on=["ret_month", "key"])
        print(name, row)
    tidy = pd.concat(tidy, ignore_index=True)
    tidy.to_csv(RESULTS / "tables" / "10_flag_counts.csv", index=False)
    summ = pd.DataFrame(summ).set_index("config").T

    main_c = tidy[tidy["config"] == CONFIGS[0][0]]
    yr = lambda p: p.groupby(p.index.year).sum().astype(int)  # noqa: E731

    L = []
    w = L.append
    w("# 10 Flagged bonds in the unfiltered main specification\n")
    w("Script: `src/phase2b_yield_flags.py`. Full tidy table (one row per configuration x "
      "return month x portfolio): `results/tables/10_flag_counts.csv`, columns `n_bonds`, "
      "`n_yield_le0`, `n_yield_gt1`, `n_ret_gt1`.\n")
    w("After Austin's instruction the main specification removes nothing: every bond with a yield "
      "is kept, including yields <= 0 and yields above 100% (1.0), and bond returns above 100% "
      "are no longer removed. Bonds with a missing yield are still excluded because they cannot "
      "be sorted. Three flag columns mark the extreme values: `flag_yield_nonpos` (yield <= 0, the "
      "old step-1 rule B), `flag_yield_gt1` (yield > 1, rule C) and `flag_ret_gt1` (return in the "
      "holding month > 1, Avramov's old cap). Counts below are bonds actually **held**: sorted at "
      "the end of month t and with a return in month t+1. Group 1 = lowest yield, group N = "
      "highest yield.\n")
    w("## Summary\n")
    w(md_table(summ, "{:,.0f}"))
    w("\n## Main spec (Avramov all bonds): flagged bond-months by portfolio, whole sample\n")
    bg = by_group[CONFIGS[0][0]].T
    bg.index = ["bonds held", "yield <= 0", "yield > 1", "return > 1"]
    w(md_table(bg, "{:,.0f}"))
    w("\n## Main spec: flagged bonds per year, summed over months, by portfolio\n")
    w("Only portfolios that ever hold a flagged bond are shown.\n")
    for col, _, lab in FLAGS:
        y = yr(main_c.pivot(index="ret_month", columns="group", values=col).fillna(0))
        y = y.loc[:, y.sum() > 0]
        y = y.loc[y.sum(axis=1) > 0]
        w(f"**{lab}**\n")
        w(md_table(y, "{:,.0f}") if len(y) else "none\n")
        w("")
    w("## Main spec: every held bond-month with a return above 100%\n")
    big = big.sort_values("ret", ascending=False)
    big = big.assign(ret_month=big["ret_month"].dt.strftime("%Y-%m"))[
        ["ret_month", "key", "group", "rating_group", "yield", "ret", "bw"]]
    big.columns = ["return month", "cusip", "group", "rating", "yield at sort", "return", "weight in group"]
    w(md_table(big.set_index("return month"), "{:.3f}"))
    (RESULTS / "10_yield_flags.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

"""Step 2: yield-sorted portfolios -> data/processed/portfolios/ and results/02_portfolios.md.

Timing (main, "investable" version)
    Row dated t: sort bonds on yield_t (known at the end of month t), then the
    portfolio return is the average of ret_*_lead on that row, which is earned
    during month t+1. Output tables are indexed by the month the return is
    EARNED (t+1), so "2008-09-30" means the return during September 2008,
    from groups formed with yields at 2008-08-31.

Daria-literal version (replication check only)
    Her thesis says she rebuilt the month-t return as lag(ret_exc_lead) and
    sorted on yield in month t. Read literally, the sort uses the yield at the
    END of the same month the return is earned in. We build that too (lagging
    by calendar month, no yield filter) so we can compare.

Groups: G1 = lowest yield ... GN = highest. Equal-sized by rank each month
(ties broken by cusip order). Bonds with a valid yield are sorted whether or
not next month's return exists; the group return averages the bonds whose
return is available (EW), or weights them by market_value at t (VW).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (AQUA, BLUE, ORANGE, PORT_DIR, RESULTS, RET_COLS, clean_sample, load,
                    md_table, save_fig, style_axes, yield_flags)

GROUP_COUNTS = [30, 10]          # 30 = Daria's choice; 10 = deciles (the default in the task)
UNIVERSES = ["all", "SG"]
WEIGHTS = ["ew", "vw"]


def assign_groups(df, n_groups, by="date"):
    """Equal-count yield groups 1..n_groups within each month."""
    rank = df.groupby(by)["yield"].rank(method="first")
    count = df.groupby(by)["yield"].transform("count")
    return ((rank - 1) * n_groups // count + 1).astype(int)


def group_returns(df, ret_col, weight):
    """Monthly group returns, wide (rows = formation date, columns = group)."""
    d = df[df[ret_col].notna()]
    if weight == "ew":
        r = d.groupby(["date", "group"])[ret_col].mean()
    else:
        w = d["market_value"]
        num = (d[ret_col] * w).groupby([d["date"], d["group"]]).sum()
        r = num / w.groupby([d["date"], d["group"]]).sum()
    return r.unstack("group")


def to_return_month(wide):
    out = wide.copy()
    out.index = out.index + pd.offsets.MonthEnd(1)
    out.index.name = "ret_month"
    return out


def colnames(wide):
    wide.columns = [f"G{g}" for g in wide.columns]
    return wide


def build(sample, n_groups):
    """All tables for one universe and one number of groups."""
    s = sample.copy()
    s["group"] = assign_groups(s, n_groups)
    tables = {}
    for ret_col in RET_COLS:
        for weight in WEIGHTS:
            tables[f"{weight}_{ret_col}"] = colnames(to_return_month(group_returns(s, ret_col, weight)))
        n_ret = s[s[ret_col].notna()].groupby(["date", "group"]).size().unstack()
        tables[f"nbonds_with_{ret_col}"] = colnames(to_return_month(n_ret))
    tables["nbonds_sorted"] = colnames(to_return_month(s.groupby(["date", "group"]).size().unstack()))
    tables["avg_yield"] = colnames(to_return_month(s.groupby(["date", "group"])["yield"].mean().unstack()))
    # drop months in which no return of either kind exists (row date 2024-04)
    has_ret = tables["ew_ret_exc_lead"].notna().any(axis=1) | tables["ew_ret_texc_lead"].notna().any(axis=1)
    keep = has_ret[has_ret].index
    return {k: v.loc[v.index.intersection(keep)] for k, v in tables.items()}


def daria_literal(df, n_groups=30):
    """Month-t return = ret_exc_lead from the row dated t-1 (calendar lag),
    sorted on yield at t. No yield filter (only NaN yields cannot be sorted)."""
    prev = df[["cusip", "date", "ret_exc_lead"]].copy()
    prev["date"] = prev["date"] + pd.offsets.MonthEnd(1)
    prev = prev.rename(columns={"ret_exc_lead": "ret_exc_t"})
    d = df[df["yield"].notna()].merge(prev, on=["cusip", "date"], how="left")
    d["group"] = assign_groups(d, n_groups)
    wide = d[d["ret_exc_t"].notna()].groupby(["date", "group"])["ret_exc_t"].mean().unstack()
    wide.index.name = "ret_month"
    return colnames(wide)


def summarize(t):
    ret = {k: v for k, v in t.items() if k.startswith(("ew_", "vw_"))}
    rows = {}
    for g in t["avg_yield"].columns:
        row = {}
        for k, v in ret.items():
            row[f"mean% {k}"] = 100 * v[g].mean()
            row[f"std% {k}"] = 100 * v[g].std()
        row["avg yield %"] = 100 * t["avg_yield"][g].mean()
        row["avg bonds sorted"] = t["nbonds_sorted"][g].mean()
        row["avg bonds w/ ret_exc"] = t["nbonds_with_ret_exc_lead"][g].mean()
        row["min bonds w/ ret_exc"] = t["nbonds_with_ret_exc_lead"][g].min()
        rows[g] = row
    out = pd.DataFrame(rows).T
    out.index.name = "group"
    return out


def short_table(summ):
    """The columns asked for, for the markdown report."""
    cols = {
        "mean% ew_ret_exc_lead": "EW mean %", "std% ew_ret_exc_lead": "EW std %",
        "mean% vw_ret_exc_lead": "VW mean %", "std% vw_ret_exc_lead": "VW std %",
        "mean% ew_ret_texc_lead": "EW mean % (texc)", "mean% vw_ret_texc_lead": "VW mean % (texc)",
        "avg yield %": "avg yield %", "avg bonds sorted": "avg bonds",
        "min bonds w/ ret_exc": "min bonds w/ ret",
    }
    t = summ[list(cols)].rename(columns=cols)
    t["avg bonds"] = t["avg bonds"].round().astype(int)
    t["min bonds w/ ret"] = t["min bonds w/ ret"].astype(int)
    return t


def plot_tables(t, label):
    groups = np.arange(1, t["avg_yield"].shape[1] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, ret_col in zip(axes, RET_COLS):
        width = 0.4
        ax.bar(groups - width / 2, 100 * t[f"ew_{ret_col}"].mean(), width, color=BLUE, label="equal-weighted")
        ax.bar(groups + width / 2, 100 * t[f"vw_{ret_col}"].mean(), width, color=ORANGE, label="value-weighted")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel("yield group (1 = lowest yield)", fontsize=9)
        style_axes(ax, f"{label}: avg monthly {ret_col}", "% per month")
    f1 = save_fig(fig, f"02_{label}_mean_returns.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].bar(groups, 100 * t["avg_yield"].mean(), color=BLUE)
    axes[0].set_xlabel("yield group", fontsize=9)
    style_axes(axes[0], "average yield", "% per year")
    axes[1].bar(groups, t["nbonds_sorted"].mean(), color=BLUE, label="sorted")
    axes[1].bar(groups, t["nbonds_with_ret_exc_lead"].mean(), color=ORANGE, width=0.5, label="with ret_exc")
    axes[1].legend(frameon=True, fontsize=8, loc="lower center")
    axes[1].set_xlabel("yield group", fontsize=9)
    style_axes(axes[1], "average bonds per group", "bonds")
    ew = t["ew_ret_exc_lead"].dropna(how="all")
    n = ew.shape[1]
    picks = [("G1", BLUE), (f"G{(n + 1) // 2}", AQUA), (f"G{n}", ORANGE)]
    for g, c in picks:
        axes[2].plot(ew.index, ew[g].fillna(0).cumsum(), color=c, lw=2, label=g)
    axes[2].legend(frameon=False, fontsize=8)
    style_axes(axes[2], "cumulative EW ret_exc (sum of monthly)", "cumulative return")
    f2 = save_fig(fig, f"02_{label}_yield_counts_cum.png")
    return f1, f2


def save_tables(tables, label):
    PORT_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        v.to_parquet(PORT_DIR / f"{label}_{k}.parquet")
        v.to_csv(PORT_DIR / f"{label}_{k}.csv")


def filter_robustness(df):
    """Compare the all-bond 30-group EW ret_exc portfolios under three yield rules."""
    f = yield_flags(df)
    samples = {
        "main (drop A, B)": df[~(f.A_missing | f.B_nonpositive)],
        "no filter (only A)": df[~f.A_missing],
        "drop A, B and C": df[~(f.A_missing | f.B_nonpositive | f.C_above_100pct)],
    }
    out = {}
    for name, s in samples.items():
        s = s.copy()
        s["group"] = assign_groups(s, 30)
        out[name] = group_returns(s, "ret_exc_lead", "ew")
    base = out["main (drop A, B)"]
    rows = {}
    for name, w in out.items():
        rows[name] = {
            "rows used": len(samples[name]),
            "G1 mean %": 100 * w[1].mean(), "G30 mean %": 100 * w[30].mean(),
            "G30-G1 mean %": 100 * (w[30] - w[1]).mean(),
            "max |diff vs main| any group-month, %": 100 * (w - base).abs().max().max(),
        }
    t = pd.DataFrame(rows).T
    t["rows used"] = t["rows used"].astype(int)
    t.index.name = "sample"
    return t


def main():
    df = load()
    clean = clean_sample(df)
    print(f"raw rows {len(df):,}; after yield rule A/B {len(clean):,}")

    L = []
    w = L.append
    w("# 02 Yield-sorted portfolios\n")
    w("Script: `src/step2_portfolios.py`. Tables in `data/processed/portfolios/` "
      "(parquet + csv, rows = month, columns = G1..GN).\n")
    w("**How the portfolios are built (main version).** Each month-end t, take every bond with a "
      "valid yield (yield rule: drop missing and <= 0). Rank by yield and cut into N equal-sized "
      "groups, G1 = lowest yield. The group's return is the average next-month return of its "
      "bonds (`ret_*_lead`, earned during month t+1), equal-weighted (EW) or weighted by "
      "market_value at t (VW). Bonds whose next-month return is missing are sorted but do not "
      "enter the average. Groups are rebuilt every month. **Tables are dated by the month the "
      "return is earned** (t+1). Daria used N = 30, EW, ret_exc_lead; we also give N = 10, VW, and "
      "ret_texc_lead.\n")
    w("Return months available: ret_exc_lead Aug 2002 - Dec 2023 (257 months); ret_texc_lead "
      "Aug 2002 - Apr 2024 (261 months). Means below use every available month for each column.\n")
    w("File naming: `{universe}_yield{N}_{table}`, where universe is `all` or `SG` "
      "(sorted within SG bonds only), and table is `ew_ret_exc_lead`, `vw_ret_exc_lead`, "
      "`ew_ret_texc_lead`, `vw_ret_texc_lead`, `nbonds_sorted`, `nbonds_with_ret_exc_lead`, "
      "`nbonds_with_ret_texc_lead`, `avg_yield` (yield at formation).\n")

    headline = {}
    for universe in UNIVERSES:
        sample = clean if universe == "all" else clean[clean["rating_group"] == "SG"]
        for n in GROUP_COUNTS:
            label = f"{universe}_yield{n}"
            tables = build(sample, n)
            save_tables(tables, label)
            summ = summarize(tables)
            summ.to_csv(RESULTS / "tables" / f"02_summary_{label}.csv")
            f1, f2 = plot_tables(tables, label)
            ew, vw = tables["ew_ret_exc_lead"], tables["vw_ret_exc_lead"]
            headline[label] = {
                "months": int(ew.notna().any(axis=1).sum()),
                "EW bottom (G1) %": 100 * ew["G1"].mean(), "EW top (GN) %": 100 * ew[f"G{n}"].mean(),
                "EW top-bottom %": 100 * (ew[f"G{n}"] - ew["G1"]).mean(),
                "VW top-bottom %": 100 * (vw[f"G{n}"] - vw["G1"]).mean(),
                "avg bonds/group": tables["nbonds_sorted"].mean().mean(),
                "min bonds w/ ret in any group-month": int(tables["nbonds_with_ret_exc_lead"].min().min()),
            }
            title = "all bonds" if universe == "all" else "SG (junk) bonds only"
            w(f"## {label}: {title}, {n} groups\n")
            w(f"![mean returns]({f1})\n\n![yield, counts, cumulative]({f2})\n")
            w("Average monthly return and std in % (ret_exc_lead unless marked texc), average "
              "formation yield in % per year, average number of bonds sorted per month, and the "
              "smallest number of bonds with a return in any month. Full table with all columns: "
              f"`results/tables/02_summary_{label}.csv`.\n")
            w(md_table(short_table(summ), "{:.3f}"))
            w("")
            print("done", label)

    # Daria-literal comparison
    lit = daria_literal(df)
    lit.to_parquet(PORT_DIR / "daria_literal_all_yield30_ew_ret_exc.parquet")
    lit.to_csv(PORT_DIR / "daria_literal_all_yield30_ew_ret_exc.csv")
    main30 = pd.read_parquet(PORT_DIR / "all_yield30_ew_ret_exc_lead.parquet")
    common_idx = main30.dropna(how="all").index.intersection(lit.dropna(how="all").index)
    comp = pd.DataFrame({
        "main (sort at t, return t+1) mean %": 100 * main30.loc[common_idx].mean(),
        "Daria-literal (sort at t, return t) mean %": 100 * lit.loc[common_idx].mean(),
    })
    comp["corr of monthly series"] = [main30.loc[common_idx, g].corr(lit.loc[common_idx, g]) for g in comp.index]
    comp.index.name = "group"
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(1, 31)
    ax.bar(x - 0.2, comp.iloc[:, 0], 0.4, color=BLUE, label="main: yield at t, return in t+1")
    ax.bar(x + 0.2, comp.iloc[:, 1], 0.4, color=ORANGE, label="Daria-literal: yield at t, return in t")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("yield group (1 = lowest yield)", fontsize=9)
    style_axes(ax, "30 EW yield groups, avg monthly ret_exc: timing matters", "% per month")
    f3 = save_fig(fig, "02_timing_main_vs_daria_literal.png")

    w("## Timing check: our version vs. a literal reading of Daria\n")
    w(f"Same months ({common_idx.min():%Y-%m} to {common_idx.max():%Y-%m}, {len(common_idx)} months), "
      "30 EW groups, ret_exc. 'Daria-literal' sorts on the yield at the END of the month whose "
      "return it measures. A bond whose price falls during the month gets a higher yield, so it "
      "is pushed into a high group in that same month: high groups then show low returns and low "
      "groups high returns, purely mechanically. Those groups also cannot be traded, because you "
      "only learn the group at the end of the month.\n")
    w(f"![timing]({f3})\n")
    w(md_table(comp, "{:.3f}"))
    top_bottom_main = comp.iloc[-1, 0] - comp.iloc[0, 0]
    top_bottom_lit = comp.iloc[-1, 1] - comp.iloc[0, 1]
    w(f"\nG30 - G1 average: main {top_bottom_main:.3f}% vs. Daria-literal {top_bottom_lit:.3f}% per month.\n")

    w("## Does the yield filter matter?\n")
    w("All bonds, 30 EW groups, ret_exc_lead, under three yield rules (see 01_data_check.md):\n")
    w(md_table(filter_robustness(df), "{:.3f}"))
    w("")

    hl = pd.DataFrame(headline).T
    hl.index.name = "table"
    hl = hl.astype({"months": int, "min bonds w/ ret in any group-month": int})
    hl.to_csv(RESULTS / "tables" / "02_headline.csv")
    w("## Headline (ret_exc_lead)\n")
    w(md_table(hl, "{:.3f}"))
    (RESULTS / "02_portfolios.md").write_text("\n".join(L))
    print("wrote results/02_portfolios.md")


if __name__ == "__main__":
    main()

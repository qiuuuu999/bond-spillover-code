"""Step 1: data check -> results/01_data_check.md (+ figures and CSV tables).

Nothing is dropped here. The yield rules are only counted and reported;
they are applied in step2_portfolios.py via common.clean_sample().
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (AQUA, BLUE, FIGS, ORANGE, RATINGS, RESULTS, RET_COLS, load, md_table,
                    save_fig, style_axes, yield_flags)

TABLES = RESULTS / "tables"
RATING_COLORS = dict(zip(RATINGS, [BLUE, ORANGE, AQUA]))


def overview(df):
    out = {
        "rows": len(df),
        "columns": df.shape[1],
        "months": df["date"].nunique(),
        "first month": df["date"].min().date(),
        "last month": df["date"].max().date(),
        "unique bonds (cusip)": df["cusip"].nunique(),
        "unique issuers (permno, where present)": df["permno"].nunique(),
        "duplicate (cusip, date) rows": int(df.duplicated(["cusip", "date"]).sum()),
        "dates not at month end": int((~df["date"].dt.is_month_end).sum()),
    }
    for c in RET_COLS:
        last = df.loc[df[c].notna(), "date"].max()
        out[f"last row date with non-missing {c}"] = last.date()
    return pd.DataFrame({"value": out}).rename_axis("item")


def bonds_per_month(df):
    n = df.groupby(["date", "rating_group"], observed=True).size().unstack()[RATINGS]
    n["all"] = n.sum(axis=1)
    n.to_csv(TABLES / "bonds_per_month.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(n.index, n["all"], color=BLUE, lw=2)
    style_axes(axes[0], "Bonds per month (all)", "number of bonds")
    for r in RATINGS:
        axes[1].plot(n.index, n[r], color=RATING_COLORS[r], lw=2, label=r)
    axes[1].legend(frameon=False, fontsize=9)
    style_axes(axes[1], "Bonds per month by rating group", "number of bonds")
    fig_path = save_fig(fig, "01_bonds_per_month.png")

    # seasonality: each month's count vs. a centred 13-month rolling median
    dev = 100 * (n["all"] / n["all"].rolling(13, center=True, min_periods=6).median() - 1)
    season = dev.groupby(dev.index.month).mean().round(1).to_frame("avg % vs. local median")
    season["months more than 8% below"] = (dev < -8).groupby(dev.index.month).sum()
    season.index.name = "calendar month"

    yearly = n.groupby(n.index.year).mean().round(0).astype(int)
    yearly.index.name = "year (avg per month)"
    summary = n["all"].describe(percentiles=[0.1, 0.5, 0.9]).round(0)
    smallest = n["all"].nsmallest(5)
    largest = n["all"].nlargest(3)
    return n, yearly, summary, smallest, largest, season, fig_path


def missing_values(df):
    miss = pd.DataFrame({"missing": df.isna().sum(), "pct": 100 * df.isna().mean()})
    by_rating = df.groupby("rating_group", observed=True)[RET_COLS + ["yield", "duration", "permno"]] \
        .apply(lambda g: 100 * g.isna().mean()).T[RATINGS]
    both = pd.Series({
        "both returns missing": int((df.ret_exc_lead.isna() & df.ret_texc_lead.isna()).sum()),
        "only ret_exc_lead missing": int((df.ret_exc_lead.isna() & df.ret_texc_lead.notna()).sum()),
        "only ret_texc_lead missing": int((df.ret_exc_lead.notna() & df.ret_texc_lead.isna()).sum()),
    }, name="rows").to_frame()
    return miss, by_rating.round(2), both


def missing_returns_per_month(df):
    m = df.groupby("date")[RET_COLS].apply(lambda g: 100 * g.isna().mean())
    m.to_csv(TABLES / "missing_returns_pct_per_month.csv")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(m.index, m["ret_exc_lead"], color=BLUE, lw=2, label="ret_exc_lead")
    ax.plot(m.index, m["ret_texc_lead"], color=ORANGE, lw=2, label="ret_texc_lead")
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax, "Share of bonds with a missing (next-month) return, by row date", "% of rows")
    fig_path = save_fig(fig, "01_missing_returns_per_month.png")
    yearly = m.groupby(m.index.year).mean().round(1)
    yearly.index.name = "year (avg % missing)"
    fully_missing = m[m.eq(100).any(axis=1)].round(1)
    fully_missing.index = fully_missing.index.date
    fully_missing.index.name = "row date"
    return yearly, fully_missing, fig_path


def yield_check(df):
    y = df["yield"]
    q = [0, 0.0001, 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999, 0.9999, 1]
    pct = y.quantile(q).to_frame("yield")
    pct.index = [f"{100 * v:g}%" for v in q]
    pct.index.name = "percentile"

    cols = ["date", "cusip", "permno", "market_value", "yield", "duration", "rating_group", "ret_exc_lead"]
    worst_low = df.nsmallest(12, "yield")[cols].set_index("date")
    worst_high = df.nlargest(12, "yield")[cols].set_index("date")
    for t in (worst_low, worst_high):
        t.index = t.index.date
        t.index.name = "date"

    flags = yield_flags(df)
    rows = {}
    for rule in flags.columns:
        hit = df.loc[flags[rule], "rating_group"].value_counts().reindex(RATINGS).fillna(0).astype(int)
        rows[rule] = {**hit.to_dict(), "total": int(flags[rule].sum()),
                      "% of all rows": 100 * flags[rule].mean()}
    main = flags["A_missing"] | flags["B_nonpositive"]
    hit = df.loc[main, "rating_group"].value_counts().reindex(RATINGS).fillna(0).astype(int)
    rows["MAIN = A or B (applied)"] = {**hit.to_dict(), "total": int(main.sum()),
                                       "% of all rows": 100 * main.mean()}
    rule_counts = pd.DataFrame(rows).T
    rule_counts.index.name = "rule"
    rule_counts = rule_counts.astype({r: int for r in RATINGS + ["total"]})
    rule_counts["% of all rows"] = rule_counts["% of all rows"].astype(float)

    # share of each rating group's rows removed by the main rule
    group_share = (100 * main.groupby(df["rating_group"], observed=True).mean()).reindex(RATINGS)

    # where in time do rule B and C rows sit, and what returns do they have
    by_year = pd.DataFrame({
        "B_nonpositive": flags["B_nonpositive"].groupby(df["date"].dt.year).sum(),
        "C_above_100pct": flags["C_above_100pct"].groupby(df["date"].dt.year).sum(),
    }).astype(int)
    by_year.index.name = "year"
    ret_of_flagged = pd.DataFrame({
        rule: df.loc[flags[rule], "ret_exc_lead"].describe()
        for rule in ["B_nonpositive", "C_above_100pct"]
    }).T
    ret_of_flagged.index.name = "ret_exc_lead of flagged rows"
    dur_of_flagged = pd.DataFrame({
        rule: df.loc[flags[rule], "duration"].describe()[["count", "mean", "50%", "min", "max"]]
        for rule in ["B_nonpositive", "C_above_100pct"]
    }).T
    dur_of_flagged.index.name = "duration of flagged rows"

    # distribution plot: inside a sane window, log-scale counts
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    inside = y[(y > -0.2) & (y < 0.5)]
    axes[0].hist(inside, bins=200, color=BLUE)
    axes[0].axvline(0, color=ORANGE, lw=1.5)
    style_axes(axes[0], "yield, rows with -0.2 < yield < 0.5", "rows")
    tail = y[(y > 0.3) & (y < 12)]
    axes[1].hist(tail, bins=120, color=BLUE)
    axes[1].axvline(1.0, color=ORANGE, lw=1.5)
    axes[1].set_yscale("log")
    style_axes(axes[1], "Right tail: 0.3 < yield < 12 (log count); line = rule C", "rows (log)")
    fig_path = save_fig(fig, "01_yield_distribution.png")
    return pct, worst_low, worst_high, rule_counts, group_share, by_year, ret_of_flagged, dur_of_flagged, fig_path


def return_stats(df):
    def stats(s):
        s = s.dropna()
        return pd.Series({
            "N": len(s), "mean": s.mean(), "std": s.std(), "min": s.min(),
            "p0.1": s.quantile(0.001), "p1": s.quantile(0.01), "median": s.median(),
            "p99": s.quantile(0.99), "p99.9": s.quantile(0.999), "max": s.max(),
            "skew": s.skew(), "kurtosis": s.kurt(),
        })

    out = {}
    for c in RET_COLS:
        rows = {"all": stats(df[c])}
        for r in RATINGS:
            rows[r] = stats(df.loc[df["rating_group"] == r, c])
        t = pd.DataFrame(rows).T
        t["N"] = t["N"].astype(int)
        t.index.name = c
        out[c] = t

    cols = ["date", "cusip", "rating_group", "yield", "market_value", "ret_exc_lead", "ret_texc_lead"]
    extremes = {}
    for c in RET_COLS:
        for name, f in [("largest", df.nlargest), ("smallest", df.nsmallest)]:
            t = f(10, c)[cols].set_index("date")
            t.index = t.index.date
            t.index.name = "date"
            extremes[f"10 {name} {c}"] = t
    corr = df[RET_COLS].corr().iloc[0, 1]
    big = {c: int((df[c].abs() > 0.5).sum()) for c in RET_COLS}
    return out, extremes, corr, big


def other_checks(df):
    """Things that matter later: gaps inside a bond's history, tiny bonds."""
    d = df[["cusip", "date", "ret_exc_lead"]].sort_values(["cusip", "date"])
    prev_date = d.groupby("cusip")["date"].shift(1)
    expected_prev = d["date"] - pd.offsets.MonthEnd(1)
    has_prev = prev_date.notna()
    gap = has_prev & (prev_date != expected_prev)
    prev_ret = d.groupby("cusip")["ret_exc_lead"].shift(1)
    wrong_lag = gap & prev_ret.notna()
    mv = df["market_value"]
    return pd.Series({
        "rows whose previous row (same cusip) is NOT the previous calendar month": int(gap.sum()),
        "  ... of which a naive row-shift lag would pick up a non-missing (wrong-month) return": int(wrong_lag.sum()),
        "bonds with at least one gap": int(d.loc[gap, "cusip"].nunique()),
        "rows with market_value < $1 million": int((mv < 1e6).sum()),
        "rows with market_value < $100,000": int((mv < 1e5).sum()),
        "rows with missing permno (no CRSP stock link)": int(df["permno"].isna().sum()),
    }, name="count").to_frame().rename_axis("check")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    df = load()

    ov = overview(df)
    n, n_yearly, n_summary, n_small, n_large, n_season, fig_n = bonds_per_month(df)
    miss, miss_by_rating, miss_both = missing_values(df)
    miss_yearly, fully_missing, fig_m = missing_returns_per_month(df)
    (y_pct, worst_low, worst_high, rule_counts, group_share, rule_years,
     ret_flagged, dur_flagged, fig_y) = yield_check(df)
    rstats, extremes, corr, big = return_stats(df)
    other = other_checks(df)
    rule_counts.to_csv(TABLES / "yield_rule_counts.csv")
    for c, t in rstats.items():
        t.to_csv(TABLES / f"return_stats_{c}.csv")

    L = []
    w = L.append
    w("# 01 Data check: bond_returns.csv\n")
    w("Script: `src/step1_data_check.py`. Nothing is dropped in this step; the yield rule chosen "
      "here is applied in step 2. Returns are decimals (0.01 = 1%). `yield` is also a decimal "
      "(0.05 = 5% per year).\n")
    w("## 1. Overview\n")
    w(md_table(ov))
    w("\nRating groups (rows): " + ", ".join(f"{k}: {v:,}" for k, v in
                                             df["rating_group"].value_counts().reindex(RATINGS).items()) + ".\n")
    w("These match Daria's Table 1 exactly (1,875,765 rows, 49,987 bonds, 262 months, "
      "IG+ 815,455 / IG- 714,102 / SG 346,208), so we have the same file she used.\n")

    w("## 2. Bonds per month\n")
    w(f"![bonds per month]({fig_n})\n")
    w("Distribution of the monthly count (all bonds):\n")
    w(md_table(n_summary.to_frame("bonds per month").rename_axis("stat"), "{:,.0f}"))
    w("\nFive smallest months: " + ", ".join(f"{d:%Y-%m} ({v:,})" for d, v in n_small.items()) +
      ". Three largest: " + ", ".join(f"{d:%Y-%m} ({v:,})" for d, v in n_large.items()) + ".\n")
    w("**December effect.** The dips in the plot are almost all Decembers. Compared with a "
      "centred 13-month median, December has about 13% fewer bonds, and in 19 of 22 years it "
      "is more than 8% below. Likely cause: fewer trades around year end, so more bonds have "
      "no usable month-end price. This means the December portfolios are built from a smaller "
      "(and probably more liquid) set of bonds.\n")
    w(md_table(n_season, "{:.1f}"))
    w("\nAverage per month, by year (full month-by-month table in `results/tables/bonds_per_month.csv`):\n")
    w(md_table(n_yearly))

    w("\n## 3. Missing values per column\n")
    w(md_table(miss.rename_axis("column"), "{:.2f}"))
    w("\n% missing by rating group:\n")
    w(md_table(miss_by_rating.rename_axis("column"), "{:.2f}"))
    w("\nHow the two return columns overlap:\n")
    w(md_table(miss_both.rename_axis("pattern")))

    w("\n## 4. Missing returns per month\n")
    w(f"![missing returns]({fig_m})\n")
    w("Row dates where a return column is 100% missing (the return for the following month "
      "does not exist in the file):\n")
    w(md_table(fully_missing.rename(columns=lambda c: c + " % missing"), "{:.1f}"))
    w("\nAverage % missing per year:\n")
    w(md_table(miss_yearly, "{:.1f}"))

    w("\n## 5. The yield column\n")
    w(f"![yield distribution]({fig_y})\n")
    w("Percentiles:\n")
    w(md_table(y_pct, "{:.6f}"))
    w("\n12 lowest yields:\n")
    w(md_table(worst_low, "{:.4f}"))
    w("\n12 highest yields:\n")
    w(md_table(worst_high, "{:.4f}"))
    w("\n### Filter rules and how many rows each removes\n")
    w("- **Rule A (missing):** yield is NaN. These rows cannot be put in a yield group at all.\n"
      "- **Rule B (non-positive):** yield <= 0. A US corporate bond should not have a zero or "
      "negative yield. This catches the absurd values (-146,963, -36,614, about -2,000) and "
      "about 1,200 small negatives, mostly short IG+ bonds from banks in 2007-2008.\n"
      "- **Rule C (above 100%):** yield > 1.0. These are mostly junk bonds with less than about "
      "one year left, priced deep below face value (2008-09, 2015-16 energy, 2020 COVID). "
      "They look like real distress, not errors.\n")
    w(md_table(rule_counts, "{:.3f}"))
    w("\nShare of each rating group's rows removed by the main rule (A or B): " +
      ", ".join(f"{k}: {v:.3f}%" for k, v in group_share.items()) + ".\n")
    w("Rows flagged per year:\n")
    w(md_table(rule_years))
    w("\nNext-month return (ret_exc_lead) of flagged rows:\n")
    w(md_table(ret_flagged, "{:.4f}"))
    w("\nDuration of flagged rows:\n")
    w(md_table(dur_flagged, "{:.3f}"))
    w("\n**Decision.** Daria's thesis does not mention any yield filter. Her Table 1 reports a "
      "mean yield of -0.0518, which is only possible if the broken values were left in. "
      "For our main sample we apply **A or B** (drop missing and non-positive yields). We keep "
      "rule C rows because they look like genuine distressed bonds, and with a rank-based sort "
      "an extreme value only decides that the bond is in the top group, it does not move any "
      "other bond. Rule C is kept as a flag for a robustness check later. Because yield "
      "groups are formed by rank, the broken values cannot shift the breakpoints much "
      "either way; the main practical effect of rule B is to stop a handful of nonsense rows "
      "from landing in the lowest-yield group.\n")

    w("## 6. Returns: summary statistics\n")
    w("Both columns are LEAD returns: the row dated t holds the return earned during month t+1. "
      "Statistics use every non-missing row (no yield filter).\n")
    for c, t in rstats.items():
        w(f"**{c}**\n")
        w(md_table(t, "{:.4f}"))
        w("")
    w(f"Correlation between the two return columns (rows where both exist): {corr:.3f}. "
      f"Rows with |return| > 50%: ret_exc_lead {big['ret_exc_lead']:,}, "
      f"ret_texc_lead {big['ret_texc_lead']:,}.\n")
    w("### Extreme returns\n")
    for name, t in extremes.items():
        w(f"**{name}**\n")
        w(md_table(t, "{:.4f}"))
        w("")

    w("## 7. Other things worth knowing\n")
    w(md_table(other))
    w("\n- A bond's monthly history often has holes. Any 'previous month' lag must be done by "
      "calendar month, not by shifting rows, or it silently attaches a return from the wrong "
      "month. In practice the damage is small here: when a bond has a hole, its return just "
      "before the hole is almost always missing too, so only 204 rows would get a wrong-month "
      "return. Daria writes `ret_exc_t = lag(ret_exc_lead)` 'within CUSIP' without saying which "
      "kind of lag; we always lag by calendar month.\n"
      "- `ret_exc_lead` stops one month earlier than `ret_texc_lead`: the last return month is "
      "Dec 2023 for ret_exc and Apr 2024 for ret_texc. This matches Daria's out-of-sample "
      "window ending in 2023-12.\n"
      "- The worst returns (about -98%, row date 2008-08-31, i.e. September 2008) are bonds "
      "with cusip prefix 52490 (Lehman Brothers) and 9393 (most likely Washington Mutual), both of "
      "which failed that month. These look like real defaults and should stay. Their ret_texc_lead is missing, so the two return columns treat "
      "the biggest crash of the sample differently.\n"
      "- A few bonds have tiny market values (as low as $150). The biggest return in the file "
      "(+656%, cusip 74526PAE4, Nov 2011) is one of these and also has yield -2,056, so rule B "
      "removes it.\n")
    (RESULTS / "01_data_check.md").write_text("\n".join(L))
    print("wrote results/01_data_check.md")


if __name__ == "__main__":
    main()

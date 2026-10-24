"""M2 Sibling bonds -> results/step3_M2.md

For a bond i of issuer g, the signal at the end of month t is the return earned
in month t by g's OTHER bonds (value-weighted by their market value at the end of
t-1, or only the largest sibling). Bonds are sorted on the signal each month;
long the top group, short the bottom group, +1/-1. Bond-level strategy.
"""
import time

import numpy as np
import pandas as pd

import harness as h
import leadlag as ll
from common import md_table

METHOD = "M2"
CONFIGS = {
    "1": dict(sig="vw", n=10, within_yield=False, leg_w="ew", sib_sg=False),
    "2": dict(sig="largest", n=10, within_yield=False, leg_w="ew", sib_sg=False),
    "3": dict(sig="vw", n=5, within_yield=False, leg_w="ew", sib_sg=False),
    "4": dict(sig="vw", n=10, within_yield=True, leg_w="ew", sib_sg=False),
    "5": dict(sig="gap", n=10, within_yield=False, leg_w="ew", sib_sg=False),
    "6": dict(sig="vw", n=10, within_yield=False, leg_w="vw", sib_sg=False),
    "7": dict(sig="vw", n=10, within_yield=False, leg_w="ew", sib_sg=True),
}
DESC = {
    "1": "VW siblings, deciles (main)",
    "2": "largest sibling only, deciles",
    "3": "VW siblings, quintiles",
    "4": "VW siblings, deciles within 5 yield groups",
    "5": "gap: VW sibling return minus own return, deciles",
    "6": "VW siblings, deciles, value-weighted legs",
    "7": "SG siblings only, deciles",
}
N_YIELD = 5


def signals(df: pd.DataFrame, conf, universe="SG", ret_col="ret_texc_lead") -> pd.DataFrame:
    """One row per tradable bond and formation month t: signal (known at t),
    payoff return (earned in t+1), weights and rating.

    Sibling contributions come from rows dated t-1: their *_lead return is the
    return earned in month t, weighted by market value at the end of t-1.
    """
    base = ret_col.replace("_lead", "")
    c = df[df[ret_col].notna() & df["market_value"].notna() & (df["market_value"] > 0)]
    if conf["sib_sg"]:
        c = c[c["rating_group"] == "SG"]
    c = pd.DataFrame({"date": c["date"] + pd.offsets.MonthEnd(1), "issuer": c["issuer"],
                      "key": c["cusip"].astype(str), "mv": c["market_value"], "r": c[ret_col]})
    c["mvr"] = c["mv"] * c["r"]

    cfg = ll.Config(universe=universe, ret_col=ret_col)
    t = ll.bond_panel(cfg, df)          # tradable bonds at t: universe, yield known
    t = t.merge(df[["date", "cusip", f"{base}_t_cal"]].rename(columns={"cusip": "key", f"{base}_t_cal": "own"}),
                on=["date", "key"], how="left")
    agg = c.groupby(["date", "issuer"]).agg(S=("mvr", "sum"), Wt=("mv", "sum"), cnt=("r", "size")).reset_index()
    t = t.merge(agg, on=["date", "issuer"], how="left")
    t = t.merge(c[["date", "key", "mv", "mvr"]].rename(columns={"mv": "own_mv", "mvr": "own_mvr"}),
                on=["date", "key"], how="left")
    own_in = t["own_mv"].notna()
    S = t["S"] - t["own_mvr"].fillna(0.0)
    Wt = t["Wt"] - t["own_mv"].fillna(0.0)
    n_sib = t["cnt"].fillna(0) - own_in.astype(int)
    t["vw"] = (S / Wt).where((n_sib > 0) & (Wt > 0))
    if conf["sig"] == "largest":
        cc = c.sort_values(["mv", "key"], ascending=[False, True], kind="mergesort")  # ties: by cusip
        top2 = cc.groupby(["date", "issuer"]).head(2)
        top2 = top2.assign(rank=top2.groupby(["date", "issuer"]).cumcount())
        p = top2.pivot_table(index=["date", "issuer"], columns="rank", values=["key", "r"], aggfunc="first")
        p.columns = [f"{a}{b}" for a, b in p.columns]
        p = p.reset_index()
        t = t.merge(p, on=["date", "issuer"], how="left")
        first_is_me = t["key0"] == t["key"]
        t["largest"] = np.where(first_is_me, t.get("r1"), t["r0"]).astype(float)
        t["signal"] = t["largest"].where(n_sib > 0)
    elif conf["sig"] == "gap":
        t["signal"] = t["vw"] - t["own"]
    else:
        t["signal"] = t["vw"]
    t = t[t["signal"].notna()].copy()
    return t[["date", "ret_month", "key", "issuer", "signal", "ret", "w", "yield", "rating_group"]]


def holdings(sig: pd.DataFrame, conf) -> pd.DataFrame:
    """Long top / short bottom group among bonds with a signal at t; weights over
    the bonds with a return in t+1 (benchmark-v1 rule). Returns rows with h."""
    s = sig.copy()
    n = conf["n"]
    by = ["date"]
    if conf["within_yield"]:
        s["yg"] = ll._equal_groups(s.assign(sort=s["yield"]), N_YIELD, ["date"])
        by = ["date", "yg"]
    s["grp"] = ll._equal_groups(s.assign(sort=s["signal"]), n, by)
    s = s[s["grp"].isin([1, n]) & s["ret"].notna()].copy()
    s["side"] = np.where(s["grp"] == n, 1.0, -1.0)
    legs = by + ["side"]
    if conf["leg_w"] == "ew":
        s["h"] = s["side"] / s.groupby(legs)["ret"].transform("size")
    else:
        s["h"] = s["side"] * s["w"] / s.groupby(legs)["w"].transform("sum")
    if conf["within_yield"]:                 # each yield group gets an equal share of +1/-1
        k = s.groupby(["date", "side"])["yg"].transform("nunique")
        s["h"] = s["h"] / k
    return s


def strat(sig, conf) -> h.Strat:
    s = holdings(sig, conf)
    gross = (s["h"] * s["ret"]).groupby(s["ret_month"]).sum()
    gross.index.name = "ret_month"
    H, C = h.holdings_from_rows(s["ret_month"], s["key"], s["h"], s["rating_group"])
    return h.Strat(gross.sort_index(), H, C)


def permute_months(df: pd.DataFrame, seed: int, ret_col="ret_texc_lead") -> pd.DataFrame:
    """Placebo: shuffle the time order of the month x bond return matrix (whole
    months move together). Row characteristics stay; returns come from another month."""
    base = ret_col.replace("_lead", "")
    months = np.sort(df["date"].unique())
    perm = dict(zip(months, np.random.default_rng(seed).permutation(months)))
    wide = df.pivot(index="date", columns="cusip", values=ret_col)
    src = df["date"].map(perm)
    new = wide.stack().reindex(pd.MultiIndex.from_arrays([src, df["cusip"]])).to_numpy()
    out = df.copy()
    out[ret_col] = new
    # own month-t return (for the gap signal) = lead of the calendar-previous row
    prev = out[["cusip", "date", ret_col]].copy()
    prev["date"] = prev["date"] + pd.offsets.MonthEnd(1)
    out = out.drop(columns=[f"{base}_t_cal"]).merge(
        prev.rename(columns={ret_col: f"{base}_t_cal"}), on=["cusip", "date"], how="left")
    return out


def main():
    t0 = time.time()
    df = h.panel("dev")
    fac = h.factors()
    start, end = h.period("dev")
    strats, sigs = {}, {}
    for k, conf in CONFIGS.items():
        sigs[k] = signals(df, conf)
        strats[k] = strat(sigs[k], conf)
        print(k, f"{time.time() - t0:.0f}s")
    rows = h.method_rows(METHOD, strats, DESC, {}, fac=fac)
    tab = h.save_rows(f"{METHOD}_dev", rows)

    s1 = sigs["1"]
    s1d = s1[(s1["ret_month"] >= pd.Timestamp(start))]
    cover = {"bond-months with a signal (SG, dev)": len(s1d),
             "share of SG bond-months with a signal": len(s1d) / len(
                 ll.bond_panel(ll.Config(universe="SG", ret_col="ret_texc_lead"), df).query("ret_month >= @start")),
             "avg bonds per decile": len(s1d) / s1d["date"].nunique() / 10}
    # rank IC: cross-sectional Spearman correlation of signal and next return
    ic = s1d.dropna(subset=["ret"]).groupby("ret_month").apply(
        lambda x: x["signal"].rank().corr(x["ret"].rank()))
    cover["mean rank IC"] = ic.mean()
    cover["rank IC t (NW6)"] = ll.newey_west_t(ic.values, 6)
    h.save_json(f"{METHOD}_coverage", cover)

    keep = df[["date", "cusip", "issuer", "market_value", "rating_group", "yield", "ret_texc_lead",
               "ret_texc_t_cal", "duration", "permno", "ret1", "ret6"]].copy()
    sims = []
    for seed in range(100):
        sp = signals(permute_months(keep, seed), CONFIGS["1"])
        sims.append(ll.sharpe(h.slice_(strat(sp, CONFIGS["1"]).gross, start, end)))
        if seed % 20 == 0:
            print("placebo", seed, f"{time.time() - t0:.0f}s")
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["1"].gross, start, end)), sims)
    h.save_json(f"{METHOD}_placebo", plc)

    meth = tab[(tab["method"] == METHOD) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni, rc in [("all", "ret_texc_lead"), ("IG", "ret_texc_lead"), ("SG", "ret_exc_lead")]:
        s = strat(signals(df, CONFIGS[best], uni, rc), CONFIGS[best])
        rob += h.method_rows(METHOD, {best: s}, DESC, {}, universe=uni, ret_col=rc, fac=fac)
    rob = h.save_rows(f"{METHOD}_robust", rob)

    b = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"M2-{best} (best M2)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(b["MOM"], start, end), "Pi": h.net_series(b["Pi"], start, end)},
        "step3_M2_cumulative.png", "M2 sibling bonds vs benchmarks, dev, net of costs")

    L = []
    w = L.append
    w("# Step 3, M2: sibling bonds\n")
    w("Script: `src/step3/m2_siblings.py`. Tables: `results/tables/step3_M2_*`. Development period "
      "only (2007-09 to 2018-12), SG bonds, `ret_texc`.\n")
    w("**Idea.** Many firms have several bonds. If one bond of a firm moves, the firm's other "
      "bonds should move too, but thinly traded bonds may react late. So last month's return of "
      "a bond's siblings may predict its next return.\n")
    w("**Signal.** For bond i at the end of month t: the value-weighted return earned in month t "
      "by the other bonds of the same issuer (any rating), weights = market value at the end of "
      "t-1. Bond i itself is never in its own signal. Only bonds whose issuer has at least one "
      "other bond with a month-t return get a signal.\n")
    w("**Coverage and information coefficient (main signal).**\n")
    w(md_table(pd.DataFrame([cover]).T.rename(columns={0: "value"}), "{:.3f}"))
    w("\n## All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![M2 cumulative]({f1})\n")
    w("## Placebo (main configuration M2-1: the month order of the bond return matrix shuffled, "
      "100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## Robustness of the best M2 configuration (M2-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "ret", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_M2.md").write_text("\n".join(L))
    print(h.score_table(rows))
    print(cover)
    print(plc)
    print(rob[["config", "universe", "ret", "gross SR", "net SR", "alpha MOM+5f t"]].round(2).to_string())


if __name__ == "__main__":
    main()

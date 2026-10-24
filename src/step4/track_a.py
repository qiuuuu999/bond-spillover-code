"""Track A: sibling bonds. Is the signal real, and can it trade less? -> results/step4_A.md

Signals (SG bonds, known at the end of month t), as in Step 3 M2:
  own     = the bond's own month-t return
  sibling = value-weighted month-t return of the issuer's other bonds (M2-1)
  gap     = sibling - own (M2-5)
Positions formed at t can be held in month t+K (K = 1 is the usual next month).
"""
import time

import numpy as np
import pandas as pd

import common4 as c4
from common4 import h, ll
import m2_siblings as m2
from common import md_table

TRACK = "A"
CONFIGS = {
    "1": dict(sig="rev", K=1),
    "2": dict(sig="rev", K=2),
    "3": dict(sig="sib", K=2),
    "4": dict(sig="gap", K=2),
    "5": dict(sig="gap", K=1, hold=3),
    "6": dict(sig="gap", K=1, issuer=True),
    "7": dict(sig="gap", K=1, band=(8, 3)),
    "8": dict(sig="sib", K=1, hold=3),
    "9": dict(sig="gap", K=1, plus_mom=True),
    "10": dict(sig="sib_mom6", K=1),
}
DESC = {
    "1": "control: reversal (minus own return), K=1",
    "2": "control: reversal, skip a month (K=2)",
    "3": "sibling, skip a month (K=2)",
    "4": "gap, skip a month (K=2) (main)",
    "5": "gap, hold 3 months, overlapping",
    "6": "gap, issuer-level portfolios",
    "7": "gap, no-trade band (in at 10/1, out below 8 / above 3)",
    "8": "sibling, hold 3 months, overlapping",
    "9": "0.5 x gap (M2-5) + 0.5 x MOM, one book",
    "10": "composite rank: sibling + own 6-month return",
}
ELIGIBLE = {"1": False, "2": False}
N_DEC = 10


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def base_signals(df: pd.DataFrame, universe="SG", ret_col="ret_texc_lead", kmax=3) -> pd.DataFrame:
    """One row per tradable bond at t (universe, yield known): own, sib (NaN if no
    sibling with a month-t return), r6 (own past 6 months, t-5..t), w (market value
    at t), and r1..r{kmax}: the return earned in month t+k (NaN if missing).

    Sibling contributions come from rows dated t-1 (their *_lead is earned in t),
    exactly as in src/step3/m2_siblings.py.
    """
    base = ret_col.replace("_lead", "")
    c = df[df[ret_col].notna() & df["market_value"].notna() & (df["market_value"] > 0)]
    c = pd.DataFrame({"date": c["date"] + pd.offsets.MonthEnd(1), "issuer": c["issuer"],
                      "key": c["cusip"].astype(str), "mv": c["market_value"], "r": c[ret_col]})
    c["mvr"] = c["mv"] * c["r"]

    t = ll.bond_panel(ll.Config(universe=universe, ret_col=ret_col), df)
    t = t[["date", "key", "issuer", "w", "yield", "rating_group"]]
    own = df[["date", "cusip", f"{base}_t_cal"]].rename(columns={"cusip": "key", f"{base}_t_cal": "own"})
    own["key"] = own["key"].astype(str)
    t = t.merge(own, on=["date", "key"], how="left")
    agg = c.groupby(["date", "issuer"]).agg(S=("mvr", "sum"), Wt=("mv", "sum"), cnt=("r", "size")).reset_index()
    t = t.merge(agg, on=["date", "issuer"], how="left")
    t = t.merge(c[["date", "key", "mv", "mvr"]].rename(columns={"mv": "own_mv", "mvr": "own_mvr"}),
                on=["date", "key"], how="left")
    own_in = t["own_mv"].notna()
    S = t["S"] - t["own_mvr"].fillna(0.0)
    Wt = t["Wt"] - t["own_mv"].fillna(0.0)
    n_sib = t["cnt"].fillna(0) - own_in.astype(int)
    t["sib"] = (S / Wt).where((n_sib > 0) & (Wt > 0))

    # own past 6-month return, months t-5..t, compounded, all 6 needed
    wide = df.pivot(index="date", columns="cusip", values=f"{base}_t_cal")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="ME"))
    r6 = np.exp(np.log1p(wide.clip(lower=-0.999)).rolling(6, min_periods=6).sum()) - 1
    r6 = r6.stack().rename("r6").reset_index()
    r6.columns = ["date", "key", "r6"]
    r6["key"] = r6["key"].astype(str)
    t = t.merge(r6, on=["date", "key"], how="left")

    # return earned in month t+k = the *_lead of the row dated t+k-1 (calendar)
    lead = df[["date", "cusip", ret_col]].rename(columns={"cusip": "key", ret_col: "x"})
    lead["key"] = lead["key"].astype(str)
    for k in range(1, kmax + 1):
        lk = lead.assign(date=lead["date"] - pd.offsets.MonthEnd(k - 1)) if k > 1 else lead
        t = t.merge(lk.rename(columns={"x": f"r{k}"}), on=["date", "key"], how="left")
    return t.drop(columns=["S", "Wt", "cnt", "own_mv", "own_mvr"]).reset_index(drop=True)


def signal_column(b: pd.DataFrame, sig: str) -> pd.Series:
    if sig == "rev":
        return -b["own"]
    if sig == "sib":
        return b["sib"]
    if sig == "gap":
        return b["sib"] - b["own"]
    if sig == "sib_mom6":
        ok = b["sib"].notna() & b["r6"].notna()
        x = b[ok]
        comp = (x.groupby("date")["sib"].rank(pct=True) + x.groupby("date")["r6"].rank(pct=True)) / 2
        return comp.reindex(b.index)
    raise ValueError(sig)


def deciles(b: pd.DataFrame, sig: str) -> pd.DataFrame:
    s = b.assign(signal=signal_column(b, sig))
    s = s[s["signal"].notna()].copy()
    s["grp"] = ll._equal_groups(s.assign(sort=s["signal"]), N_DEC, ["date"])
    return s


# ---------------------------------------------------------------------------
# Holdings: rows (ret_month, key, h, ret, rating_group)
# ---------------------------------------------------------------------------

def leg_rows(s: pd.DataFrame, side: pd.Series, k: int) -> pd.DataFrame:
    """Equal weight inside each leg over the bonds with a return in month t+k."""
    x = s[side != 0].assign(side=side[side != 0], ret=s[f"r{k}"])
    x = x[x["ret"].notna()].copy()
    x["h"] = x["side"] / x.groupby(["date", "side"])["ret"].transform("size")
    x["ret_month"] = x["date"] + pd.offsets.MonthEnd(k)
    return x[["date", "ret_month", "key", "h", "ret", "rating_group"]]


def decile_side(s):
    return pd.Series(np.select([s["grp"] == N_DEC, s["grp"] == 1], [1.0, -1.0], 0.0), index=s.index)


def band_side(s: pd.DataFrame, keep_long: int, keep_short: int) -> pd.Series:
    """No-trade band: enter long in the top decile, stay while grp >= keep_long;
    enter short in decile 1, stay while grp <= keep_short."""
    side = pd.Series(0.0, index=s.index)
    long_set, short_set = set(), set()
    for d, x in s.groupby("date", sort=True):
        g = dict(zip(x["key"], x["grp"]))
        long_set = {k for k in long_set if g.get(k, 0) >= keep_long} | {k for k, v in g.items() if v == N_DEC}
        short_set = {k for k in short_set if 0 < g.get(k, 99) <= keep_short} | {k for k, v in g.items() if v == 1}
        side.loc[x.index[x["key"].isin(long_set)]] = 1.0
        side.loc[x.index[x["key"].isin(short_set)]] = -1.0
    return side


def issuer_rows(s: pd.DataFrame, k: int) -> pd.DataFrame:
    """Issuer-level deciles on the value-weighted issuer signal; bonds value-weighted
    inside the issuer (over bonds with a return), issuers equal-weighted inside legs."""
    s = s.copy()
    s["sw"] = s["signal"] * s["w"]
    iss = s.groupby(["date", "issuer"]).agg(sw=("sw", "sum"), w=("w", "sum")).reset_index()
    iss["sort"] = iss["sw"] / iss["w"]
    iss = iss[iss["sort"].notna()]
    iss["grp"] = ll._equal_groups(iss, N_DEC, ["date"])
    iss = iss[iss["grp"].isin([1, N_DEC])]
    x = s.drop(columns="grp").merge(iss[["date", "issuer", "grp"]], on=["date", "issuer"])
    x["ret"] = x[f"r{k}"]
    x = x[x["ret"].notna()].copy()
    x["side"] = np.where(x["grp"] == N_DEC, 1.0, -1.0)
    x["bw"] = x["w"] / x.groupby(["date", "issuer"])["w"].transform("sum")
    n_iss = x.groupby(["date", "side"])["issuer"].transform("nunique")
    x["h"] = x["side"] * x["bw"] / n_iss
    x["ret_month"] = x["date"] + pd.offsets.MonthEnd(k)
    return x[["date", "ret_month", "key", "h", "ret", "rating_group"]]


def strat_from_rows(rows: pd.DataFrame) -> h.Strat:
    gross = (rows["h"] * rows["ret"]).groupby(rows["ret_month"]).sum().sort_index()
    gross.index.name = "ret_month"
    H, C = h.holdings_from_rows(rows["ret_month"], rows["key"], rows["h"], rows["rating_group"])
    return h.Strat(gross, H, C)


def combine(a: h.Strat, b: h.Strat, wa=0.5, wb=0.5) -> h.Strat:
    """One book holding wa x a's positions plus wb x b's, bond by bond."""
    months = a.gross.dropna().index.intersection(b.gross.dropna().index)
    gross = wa * a.gross.reindex(months) + wb * b.gross.reindex(months)
    Ha, Hb = a.H.reindex(months).fillna(0.0), b.H.reindex(months).fillna(0.0)
    H = (wa * Ha).add(wb * Hb, fill_value=0.0)
    C = a.C.reindex(index=months).combine_first(b.C.reindex(index=months)).reindex(
        index=H.index, columns=H.columns)
    return h.Strat(gross, H, C)


def build(b: pd.DataFrame, conf: dict, mom: h.Strat | None = None) -> h.Strat:
    s = deciles(b, conf["sig"])
    K = conf["K"]
    if conf.get("issuer"):
        return strat_from_rows(issuer_rows(s, K))
    if conf.get("band"):
        return strat_from_rows(leg_rows(s, band_side(s, *conf["band"]), K))
    side = decile_side(s)
    if conf.get("hold"):
        n = conf["hold"]
        rows = pd.concat([leg_rows(s, side, k).assign(h=lambda x: x["h"] / n) for k in range(1, n + 1)])
        return strat_from_rows(rows)
    st = strat_from_rows(leg_rows(s, side, K))
    if conf.get("plus_mom"):
        return combine(st, mom)
    return st


def build_all(df, universe="SG", ret_col="ret_texc_lead", mode="dev", keys=None):
    b = base_signals(df, universe, ret_col)
    mom = h.benchmarks(mode, universe, ret_col)["MOM"]
    return {k: build(b, CONFIGS[k], mom) for k in (keys or CONFIGS)}, b


# ---------------------------------------------------------------------------
# Skip-month test (A1)
# ---------------------------------------------------------------------------

def skip_table(b, start, end):
    rows = []
    for sig, name in [("rev", "own (reversal)"), ("sib", "sibling"), ("gap", "gap")]:
        s = deciles(b, sig)
        for K in [1, 2, 3]:
            g = h.slice_(strat_from_rows(leg_rows(s, decile_side(s), K)).gross, start, end)
            x = s.dropna(subset=[f"r{K}"])
            x = x[(x["date"] + pd.offsets.MonthEnd(K) >= pd.Timestamp(start))
                  & (x["date"] + pd.offsets.MonthEnd(K) <= pd.Timestamp(end))]
            ic = x.groupby("date").apply(lambda z: z["signal"].rank().corr(z[f"r{K}"].rank()))
            t = ll.newey_west_t(g.values, 6)
            if K == 1:
                verdict = "reference"
            elif g.mean() > 0 and t >= 2:
                verdict = "survives -> information spreading"
            elif g.mean() <= 0 or t < 1:
                verdict = "disappears -> price noise / bid-ask bounce"
            else:
                verdict = "weak, inconclusive"
            rows.append({"signal": name, "K": K, "months": len(g), "gross mean %": 100 * g.mean(),
                         "gross SR": ll.sharpe(g), "t NW6": t, "rank IC": ic.mean(),
                         "rank IC t": ll.newey_west_t(ic.values, 6),
                         "verdict (K=2 rule)": verdict if K <= 2 else "extra, information only"})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    df = c4.panel("dev")
    fac = h.factors()
    start, end = h.period("dev")
    strats, b = build_all(df)
    print("built", f"{time.time() - t0:.0f}s")
    rows = h.method_rows(TRACK, strats, DESC, ELIGIBLE, fac=fac)
    # Step 3 references (already counted there), recomputed with this code as a check
    ref = {"M2-1": build(b, dict(sig="sib", K=1)), "M2-5": build(b, dict(sig="gap", K=1))}
    s3 = pd.read_csv(h.TABLES / "step3_M2_dev.csv").set_index("config")
    check = {k: {"gross SR here": ll.sharpe(h.slice_(v.gross, start, end)),
                 "gross SR in Step 3": float(s3.loc[k, "gross SR"])} for k, v in ref.items()}
    mom = h.benchmarks("dev")["MOM"]
    for k, v in ref.items():
        r = h.score(v, mom, fac, start, end)
        rows.append({"method": "Step 3 ref", "config": k, "description": f"Step 3 {k} (counted in Step 3)",
                     "eligible": False, "universe": "SG", "ret": "ret_texc_lead", **r})
    tab = c4.save_rows(f"{TRACK}_dev", rows)
    skip = skip_table(b, start, end)
    skip.to_csv(h.TABLES / "step4_A_skip.csv", index=False)
    c4.save_json("A_check", check)
    print(skip.round(3).to_string())
    print(check)
    print(h.score_table(rows))

    # placebo for the main configuration A-4 (100 month shuffles of the bond return matrix)
    keep = df[["date", "cusip", "issuer", "market_value", "rating_group", "yield", "ret_texc_lead",
               "ret_texc_t_cal", "duration", "permno", "ret1", "ret6"]].copy()
    sims = []
    for seed in range(100):
        bp = base_signals(m2.permute_months(keep, seed))
        sims.append(ll.sharpe(h.slice_(build(bp, CONFIGS["4"]).gross, start, end)))
        if seed % 20 == 0:
            print("placebo", seed, f"{time.time() - t0:.0f}s")
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["4"].gross, start, end)), sims)
    c4.save_json(f"{TRACK}_placebo", plc)

    meth = tab[(tab["method"] == TRACK) & tab["eligible"]]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    rob = []
    for uni in ["all", "IG"]:
        st, _ = build_all(df, uni, keys=[best])
        rob += h.method_rows(TRACK, st, DESC, ELIGIBLE, universe=uni, fac=fac)
    rob = c4.save_rows(f"{TRACK}_robust", rob)

    bm = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"A-{best} (best A)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(bm["MOM"], start, end), "Pi": h.net_series(bm["Pi"], start, end)},
        "step4_A_cumulative.png", "Track A: best sibling configuration vs benchmarks, dev, net of costs")
    f2 = skip_figure(skip)
    write_report(rows, skip, check, plc, rob, best, f1, f2, time.time() - t0)


def skip_figure(skip):
    import matplotlib.pyplot as plt
    from common import AQUA, BLUE, MUTED, ORANGE, save_fig, style_axes
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sigs = list(dict.fromkeys(skip["signal"]))
    x = np.arange(3)
    for j, (sg, col) in enumerate(zip(sigs, [BLUE, ORANGE, AQUA])):
        v = skip[skip["signal"] == sg].sort_values("K")
        ax.bar(x + (j - 1) * 0.26, v["t NW6"], width=0.24, color=col, label=sg)
    ax.axhline(2, color=MUTED, lw=1, ls="--")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, ["K=1 (next month)", "K=2 (skip one month)", "K=3 (skip two)"])
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax, "Skip-month test, SG, dev: t-stat of the decile long-short (gross)", "Newey-West t")
    return save_fig(fig, "step4_A_skip_month.png")


def write_report(rows, skip, check, plc, rob, best, f1, f2, secs):
    L = []
    w = L.append
    w("# Step 4, Track A: sibling bonds - real information, and less trading?\n")
    w("Script: `src/step4/track_a.py`. Tables: `results/tables/step4_A_*`. Development period only "
      "(payoff months 2007-09 to 2018-12), SG bonds, `ret_texc`, rating-based costs.\n")
    w("Signals (end of month t): **own** = the bond's own month-t return; **sibling** = value-weighted "
      "month-t return of the issuer's other bonds; **gap** = sibling minus own. Deciles, long top, "
      "short bottom, equal weight in each leg. K = how many months after formation the return is "
      "earned (K = 1: next month; K = 2: skip one month).\n")
    w("Check: this code rebuilds Step 3's M2-1 and M2-5 exactly: " + ", ".join(
        f"{k} gross SR {v['gross SR here']:.3f} (Step 3: {v['gross SR in Step 3']:.3f})" for k, v in check.items()) + ".\n")
    w("## A1 Skip-month test\n")
    w("Rule fixed in the protocol: at K = 2 the effect **survives** (information spreading) if the "
      "gross mean is positive with NW t >= 2; it **disappears** (price noise / bid-ask bounce) if "
      "t < 1 or the mean is negative; otherwise weak. K = 3 is extra information.\n")
    w(md_table(skip.set_index("signal"), "{:.3f}"))
    w(f"\n![skip month]({f2})\n")
    w("## All configurations (dev, with benchmarks on the same months)\n")
    w(h.score_table(rows))
    w(f"\n![cumulative]({f1})\n")
    w("## Placebo (main configuration A-4: month order of the bond return matrix shuffled, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}"))
    w(f"\n## Robustness of the best eligible configuration (A-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w(f"\nRun time {secs:.0f} s.\n")
    (h.RESULTS / "step4_A.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()

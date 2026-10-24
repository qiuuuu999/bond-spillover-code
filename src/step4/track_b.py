"""Track B: bond-level machine learning (continues Daria's thesis) -> results/step4_B.md

Target: ret_texc_lead (return of month t+1). Features known at the end of month t.
Training on all bonds, rolling 120-month window, refit every 12 months, tuning on the
last 24 months of the window. Evaluation and trading on SG bonds (main).

Usage: python track_b.py fit <k> [mode]   one configuration (parallel-friendly)
       python track_b.py placebo <seed0> <seed1>
       python track_b.py report
"""
from __future__ import annotations

import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor

import common4 as c4
from common4 import h, ll
from common import md_table

TRACK = "B"
RET = "ret_texc_lead"
BASE = "ret_texc"
SIB = ["sib", "n_sib", "iss_ret"]
CONT = ["yield", "duration", "logmv", "r1", "r3", "r6", "r12", "dy"] + SIB + ["pmom"]
DUMMY = ["d_igp", "d_igm"]
ALL_F = CONT + DUMMY
MODELS = ["ols", "ridge", "lasso", "gbm", "nn"]
CONFIGS = {str(i + 1): dict(model=m, sib=True) for i, m in enumerate(MODELS)}
CONFIGS.update({str(i + 6): dict(model=m, sib=False) for i, m in enumerate(MODELS)})
NAMES = {"ols": "OLS", "ridge": "ridge", "lasso": "lasso", "gbm": "gradient boosting", "nn": "neural net"}
DESC = {k: f"{NAMES[v['model']]}, {'all features' if v['sib'] else 'no sibling features'}"
        + (" (main)" if k == "2" else "") for k, v in CONFIGS.items()}
GRIDS = {
    "ols": [{}],
    "ridge": [{"alpha": a} for a in [1, 10, 100, 1e3, 1e4, 1e5]],
    "lasso": [{"alpha": a} for a in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]],
    "gbm": [{"max_leaf_nodes": m, "learning_rate": lr} for m in [7, 31] for lr in [0.03, 0.1]],
    "nn": [{"alpha": a} for a in [1e-4, 1e-2]],
}
FIRST_REFIT = pd.Timestamp("2007-08-31")
WINDOW, VALID = 120, 24
W_BENCH = 240
MOS = pd.offsets.MonthEnd


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def rank_pm1(x: pd.Series, date: pd.Series) -> pd.Series:
    """Cross-sectional rank mapped to [-1, 1] each month; missing -> 0."""
    r = x.groupby(date).rank(method="average")
    n = x.notna().groupby(date).transform("sum")
    out = 2 * (r - 1) / (n - 1).where(n > 1) - 1
    return out.fillna(0.0)


def past_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Own past ret_texc over 1, 3, 6, 12 calendar months ending in t (all months needed)."""
    wide = df.pivot(index="date", columns="cusip", values=f"{BASE}_t_cal")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="ME"))
    lw = np.log1p(wide.clip(lower=-0.999))
    out = []
    for L in [1, 3, 6, 12]:
        x = (np.exp(lw.rolling(L, min_periods=L).sum()) - 1).stack().rename(f"r{L}")
        out.append(x)
    out = pd.concat(out, axis=1).reset_index()
    out.columns = ["date", "cusip"] + [f"r{L}" for L in [1, 3, 6, 12]]
    return out


def portfolio_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Month-t return of the bond's benchmark-v1 yield portfolio (30 dense yield
    portfolios formed within IG or SG); membership by the yield at t."""
    out = []
    for uni in ["IG", "SG"]:
        cfg = h.bench_cfg(uni, RET)
        port = ll.form_portfolios(cfg, df)
        b = ll.bond_panel(cfg, df)
        b["group"] = ll.assign_groups(b, cfg)
        Rl = port.R.stack().rename("pmom").reset_index()
        Rl.columns = ["date", "group", "pmom"]          # return earned in month `date`
        x = b[["date", "key", "group"]].merge(Rl, on=["date", "group"], how="left")
        out.append(x[["date", "key", "pmom"]])
    out = pd.concat(out).rename(columns={"key": "cusip"})
    return out


def features(df: pd.DataFrame) -> pd.DataFrame:
    """One row per bond-month of the panel: raw features, target y, rating group."""
    d = df[["date", "cusip", "issuer", "yield", "duration", "market_value", "rating_group",
            RET, f"{BASE}_t_cal"]].copy()
    d["cusip"] = d["cusip"].astype(str)
    d["logmv"] = np.log(d["market_value"].where(d["market_value"] > 0))
    prev = d[["date", "cusip", "yield"]].assign(date=d["date"] + MOS(1)).rename(columns={"yield": "y_prev"})
    d = d.merge(prev, on=["date", "cusip"], how="left")
    d["dy"] = d["yield"] - d["y_prev"]
    pr = past_returns(df)
    pr["cusip"] = pr["cusip"].astype(str)
    d = d.merge(pr, on=["date", "cusip"], how="left")

    # sibling features: contributions from rows dated t-1 (their lead is earned in t)
    c = df[df[RET].notna() & df["market_value"].notna() & (df["market_value"] > 0)]
    c = pd.DataFrame({"date": c["date"] + MOS(1), "issuer": c["issuer"], "cusip": c["cusip"].astype(str),
                      "mv": c["market_value"], "r": c[RET]})
    c["mvr"] = c["mv"] * c["r"]
    agg = c.groupby(["date", "issuer"]).agg(S=("mvr", "sum"), Wt=("mv", "sum"), cnt=("r", "size")).reset_index()
    d = d.merge(agg, on=["date", "issuer"], how="left")
    d = d.merge(c[["date", "cusip", "mv", "mvr"]].rename(columns={"mv": "own_mv", "mvr": "own_mvr"}),
                on=["date", "cusip"], how="left")
    S = d["S"] - d["own_mvr"].fillna(0.0)
    Wt = d["Wt"] - d["own_mv"].fillna(0.0)
    nret = d["cnt"].fillna(0) - d["own_mv"].notna().astype(int)
    d["sib"] = (S / Wt).where((nret > 0) & (Wt > 0))
    d["iss_ret"] = (d["S"] / d["Wt"]).where(d["Wt"] > 0)
    d["n_sib"] = d.groupby(["date", "issuer"])["cusip"].transform("size") - 1
    pm = portfolio_momentum(df)
    pm["cusip"] = pm["cusip"].astype(str)
    d = d.merge(pm, on=["date", "cusip"], how="left")

    out = d[["date", "cusip", "issuer", "rating_group"]].copy()
    out["rating_group"] = out["rating_group"].astype(str)
    for f in CONT:
        out[f] = rank_pm1(d[f].astype(float), d["date"])
    out["d_igp"] = (out["rating_group"] == "IG+").astype(float)
    out["d_igm"] = (out["rating_group"] == "IG-").astype(float)
    out["y"] = d[RET].astype(float)
    out["raw_sib"] = d["sib"]
    return out.reset_index(drop=True)


def daria_benchmark(df: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
    """Rating-portfolio moving average: mean of the equal-weighted rating-group return
    over the last W = 240 months up to t (at least 12; all available before 240 exist)."""
    d = df[df[RET].notna()]
    pr = d.groupby([d["date"] + MOS(1), d["rating_group"].astype(str)])[RET].mean().unstack()
    pr = pr.reindex(pd.date_range(pr.index.min(), pr.index.max(), freq="ME"))
    ma = pr.rolling(W_BENCH, min_periods=12).mean()          # row t: months t-239..t
    ma = ma.stack().rename("bench").reset_index()
    ma.columns = ["date", "rating_group", "bench"]
    return X[["date", "rating_group"]].merge(ma, on=["date", "rating_group"], how="left")["bench"].values


def cached_features(mode: str, df=None) -> pd.DataFrame:
    c4.CACHE.mkdir(parents=True, exist_ok=True)
    f = c4.CACHE / f"B_features_{mode}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    df = c4.panel(mode) if df is None else df
    X = features(df)
    X["bench"] = daria_benchmark(df, X)
    X.to_parquet(f)
    return X


# ---------------------------------------------------------------------------
# Models and the rolling fit
# ---------------------------------------------------------------------------

def make_model(name: str, p: dict):
    if name == "ols":
        return LinearRegression()
    if name == "ridge":
        return Ridge(alpha=p["alpha"])
    if name == "lasso":
        return Lasso(alpha=p["alpha"], max_iter=5000)
    if name == "gbm":
        return HistGradientBoostingRegressor(max_iter=200, min_samples_leaf=500, early_stopping=False,
                                             random_state=0, **p)
    if name == "nn":
        return ScaledMLP(p["alpha"])
    raise ValueError(name)


class ScaledMLP:
    """MLP fitted on returns in percent (better conditioned); predicts decimals."""

    def __init__(self, alpha):
        self.m = MLPRegressor(hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=alpha,
                              batch_size=2048, learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                              n_iter_no_change=3, random_state=0)

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m.fit(X, 100 * y)
        return self

    def predict(self, X):
        return self.m.predict(X) / 100


def refit_dates(last_formation: pd.Timestamp):
    d, out = FIRST_REFIT, []
    while d <= last_formation:
        out.append(d)
        d = d + MOS(12)
    return out


def training_rows(X: pd.DataFrame, f: pd.Timestamp) -> pd.Series:
    """Rows whose target is earned in the 120 months up to and including month f."""
    tm = X["date"] + MOS(1)
    return (tm <= f) & (tm > f - MOS(WINDOW)) & X["y"].notna()


def fit_one(X: pd.DataFrame, f: pd.Timestamp, name: str, feats: list[str]):
    tr = X[training_rows(X, f)]
    lo, hi = tr["y"].quantile([0.01, 0.99])
    y = tr["y"].clip(lo, hi).values
    A = tr[feats].values
    grid = GRIDS[name]
    best, info = grid[0], {}
    if len(grid) > 1:
        is_val = (tr["date"] + MOS(1) > f - MOS(VALID)).values
        errs = []
        for p in grid:
            m = make_model(name, p).fit(A[~is_val], y[~is_val])
            errs.append(float(np.mean((m.predict(A[is_val]) - y[is_val]) ** 2)))
        best = grid[int(np.argmin(errs))]
        info["val_mse"] = errs
    model = make_model(name, best).fit(A, y)
    info.update({"refit": str(f.date()), "params": best, "n_train": len(tr),
                 "first_target": str((tr["date"].min() + MOS(1)).date()), "winsor": [float(lo), float(hi)]})
    return model, info


def rolling_predictions(X: pd.DataFrame, name: str, feats: list[str], last_formation: pd.Timestamp):
    """Out-of-sample forecasts for formation months FIRST_REFIT .. last_formation."""
    preds, models, infos = [], {}, []
    for f in refit_dates(last_formation):
        model, info = fit_one(X, f, name, feats)
        te = X[(X["date"] >= f) & (X["date"] < f + MOS(12)) & (X["date"] <= last_formation)]
        preds.append(pd.Series(model.predict(te[feats].values), index=te.index))
        models[f] = model
        infos.append(info)
    return pd.concat(preds).sort_index(), models, infos


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum(y ** 2)


def r2_vs(y, yhat, ybench):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - ybench) ** 2)


def eval_frame(X, pred, start, end, universe="SG"):
    e = X.loc[pred.index, ["date", "cusip", "rating_group", "y", "bench"]].assign(pred=pred.values)
    e["ret_month"] = e["date"] + MOS(1)
    e = e[(e["ret_month"] >= pd.Timestamp(start)) & (e["ret_month"] <= pd.Timestamp(end))]
    if universe == "SG":
        e = e[e["rating_group"] == "SG"]
    elif universe == "IG":
        e = e[e["rating_group"].isin(["IG+", "IG-"])]
    return e


def fit_scores(e: pd.DataFrame) -> dict:
    v = e.dropna(subset=["y", "bench"])
    ic = v.groupby("ret_month").apply(lambda z: z["pred"].rank().corr(z["y"].rank()))
    return {"bond-months": len(v), "R2 vs zero %": 100 * r2(v["y"].values, v["pred"].values),
            "R2 vs Daria benchmark %": 100 * r2_vs(v["y"].values, v["pred"].values, v["bench"].values),
            "Daria benchmark R2 vs zero %": 100 * r2(v["y"].values, v["bench"].values),
            "rank IC": ic.mean(), "rank IC t": ll.newey_west_t(ic.values, 6)}


def decile_strat(X, pred, universe="SG") -> h.Strat:
    """Long the top decile of forecasts, short the bottom; equal weight over bonds with a return."""
    e = X.loc[pred.index, ["date", "cusip", "rating_group", "y"]].assign(sort=pred.values)
    if universe == "SG":
        e = e[e["rating_group"] == "SG"]
    elif universe == "IG":
        e = e[e["rating_group"].isin(["IG+", "IG-"])]
    e = e.copy()
    e["grp"] = ll._equal_groups(e, 10, ["date"])
    e = e[e["grp"].isin([1, 10]) & e["y"].notna()].copy()
    e["side"] = np.where(e["grp"] == 10, 1.0, -1.0)
    e["h"] = e["side"] / e.groupby(["date", "side"])["y"].transform("size")
    e["ret_month"] = e["date"] + MOS(1)
    gross = (e["h"] * e["y"]).groupby(e["ret_month"]).sum().sort_index()
    gross.index.name = "ret_month"
    H, C = h.holdings_from_rows(e["ret_month"], e["cusip"], e["h"], e["rating_group"])
    return h.Strat(gross, H, C)


def last_formation(mode):
    return pd.Timestamp(h.DEV_LAST_ROW) if mode == "dev" else pd.Timestamp("2024-03-31")


def run_config(k: str, mode="dev", X=None, keep_models=False):
    X = cached_features(mode) if X is None else X
    conf = CONFIGS[k]
    feats = ALL_F if conf["sib"] else [f for f in ALL_F if f not in SIB]
    pred, models, infos = rolling_predictions(X, conf["model"], feats, last_formation(mode))
    out = {"pred": pred, "infos": infos, "feats": feats}
    if keep_models:
        out["models"] = models
    return out


def pred_file(k, mode):
    return c4.CACHE / f"B_{mode}_{k}.pkl"


def cmd_fit(k, mode="dev"):
    t0 = time.time()
    res = run_config(k, mode, keep_models=True)
    pred_file(k, mode).write_bytes(pickle.dumps(res))
    print(k, mode, f"{time.time() - t0:.0f}s", [i["params"] for i in res["infos"]])


# ---------------------------------------------------------------------------
# Placebo (B-2): month order of the bond return matrix shuffled, features rebuilt
# ---------------------------------------------------------------------------

def cmd_placebo(s0, s1):
    import m2_siblings as m2
    df = c4.panel("dev")
    keep = df[["date", "cusip", "issuer", "market_value", "rating_group", "yield", RET,
               f"{BASE}_t_cal", "duration", "permno", "ret1", "ret6"]].copy()
    start, end = h.period("dev")
    out = {}
    for seed in range(s0, s1):
        t0 = time.time()
        p = m2.permute_months(keep, seed, RET)
        X = features(p)
        X["bench"] = np.nan
        pred = run_config("2", "dev", X)["pred"]
        out[seed] = ll.sharpe(h.slice_(decile_strat(X, pred).gross, start, end))
        print("placebo", seed, round(out[seed], 3), f"{time.time() - t0:.0f}s", flush=True)
    (c4.CACHE / f"B_placebo_{s0}_{s1}.json").write_text(pd.Series(out).to_json())


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def permutation_importance(X, res, start, end, seed=0):
    """Drop in mean SG rank IC (dev) when one feature (or the sibling group) is
    shuffled across bonds within each month; the stored fitted models are reused."""
    feats, models = res["feats"], res["models"]
    idx = res["pred"].index
    base = X.loc[idx]

    def ic_of(Z):
        preds = []
        for f, m in models.items():
            te = Z[(Z["date"] >= f) & (Z["date"] < f + MOS(12))]
            if len(te):
                preds.append(pd.Series(m.predict(te[feats].values), index=te.index))
        return fit_scores(eval_frame(X, pd.concat(preds).sort_index(), start, end))["rank IC"]

    ic0 = ic_of(base)
    rng = np.random.default_rng(seed)
    groups = {f: [f] for f in feats}
    if all(s in feats for s in SIB):
        groups["sibling group (3 features)"] = SIB
    rows = []
    for name, cols in groups.items():
        # both orders group rows by month with equal block sizes, so each month's
        # values are reassigned at random among that month's bonds (same draw for a group)
        Z = base.copy()
        src = Z.assign(u=rng.random(len(Z))).sort_values(["date", "u"]).index
        tgt = Z.sort_values("date", kind="stable").index
        for ccol in cols:
            Z.loc[tgt, ccol] = Z.loc[src, ccol].to_numpy()
        rows.append({"feature": name, "rank IC drop": ic0 - ic_of(Z)})
    return ic0, pd.DataFrame(rows).sort_values("rank IC drop", ascending=False)


def cmd_report():
    t0 = time.time()
    X = cached_features("dev")
    fac = h.factors()
    start, end = h.period("dev")
    res = {k: pickle.loads(pred_file(k, "dev").read_bytes()) for k in CONFIGS}
    strats = {k: decile_strat(X, r["pred"]) for k, r in res.items()}
    rows = h.method_rows(TRACK, strats, DESC, {}, fac=fac)
    tab = c4.save_rows(f"{TRACK}_dev", rows)
    fit_rows = []
    for k, r in res.items():
        for uni in ["SG", "all", "IG"]:
            fit_rows.append({"config": f"B-{k}", "description": DESC[k], "universe": uni,
                             **fit_scores(eval_frame(X, r["pred"], start, end, uni))})
    fits = c4.save_rows(f"{TRACK}_fit", fit_rows)
    params = pd.DataFrame([{"config": f"B-{k}", "refit": i["refit"], "n_train": i["n_train"],
                            "first target month": i["first_target"], "chosen": str(i["params"])}
                           for k, r in res.items() for i in r["infos"]])
    params.to_csv(h.TABLES / "step4_B_tuning.csv", index=False)

    meth = tab[tab["method"] == TRACK]
    best = meth.sort_values("net SR", ascending=False).iloc[0]["config"].split("-")[1]
    ic0, imp = permutation_importance(X, res[best], start, end)
    imp.to_csv(h.TABLES / "step4_B_importance.csv", index=False)

    plc_parts = sorted(c4.CACHE.glob("B_placebo_*.json"))
    sims = pd.concat([pd.read_json(p, typ="series") for p in plc_parts]) if plc_parts else pd.Series(dtype=float)
    plc = h.placebo_summary(ll.sharpe(h.slice_(strats["2"].gross, start, end)), sims.values) if len(sims) else {}
    c4.save_json(f"{TRACK}_placebo", plc)

    rob = []
    for uni in ["all", "IG"]:
        rob += h.method_rows(TRACK, {best: decile_strat(X, res[best]["pred"], uni)}, DESC, {},
                             universe=uni, fac=fac)
    rob = c4.save_rows(f"{TRACK}_robust", rob)

    bm = h.benchmarks("dev")
    f1 = h.cumulative_figure(
        {f"B-{best} (best B)": h.net_series(strats[best], start, end),
         "MOM": h.net_series(bm["MOM"], start, end), "Pi": h.net_series(bm["Pi"], start, end)},
        "step4_B_cumulative.png", "Track B: best ML configuration vs benchmarks, dev, net of costs")
    f2 = importance_figure(imp, best)
    sg = fits[fits["universe"] == "SG"].set_index("config")

    L = []
    w = L.append
    w("# Step 4, Track B: bond-level machine learning\n")
    w("Script: `src/step4/track_b.py`. Tables: `results/tables/step4_B_*`. Development period only "
      "(payoff months 2007-09 to 2018-12). Target `ret_texc_lead`. Trained on all bonds, scored on "
      "SG bonds (main).\n")
    w("Features at the end of month t (each ranked across bonds every month to [-1, 1], missing = 0): "
      "yield, duration, log market value, own past return over 1/3/6/12 months, 1-month change in "
      "yield, **sibling return, number of sibling bonds, issuer average return** (the three sibling "
      "features), portfolio momentum (month-t return of the bond's benchmark-v1 yield portfolio), "
      "and IG+/IG- dummies.\n")
    w("Rolling fit: refit every 12 months from 2007-08 on targets of the last 120 months (the first "
      "window has only 61 months because the data start in 2002-08), tuning on the last 24 months of "
      "the window. Training target winsorised at 1%/99% of the window; evaluation on raw returns.\n")
    w("Daria's benchmark: mean of the equal-weighted rating-group return over the last 240 months "
      "(all available months before 240 exist). R2 vs zero = 1 - SSE(model) / sum(y^2). "
      "R2 vs Daria = 1 - SSE(model) / SSE(benchmark).\n")
    w("## Forecast accuracy (dev, pooled bond-months)\n")
    w(md_table(fits.set_index("config"), "{:.3f}"))
    w("\n## Long-short decile portfolios on the forecast (SG, dev, with benchmarks)\n")
    w(h.score_table(rows))
    w(f"\n![cumulative]({f1})\n")
    w("## What the sibling features add (SG, dev)\n")
    add = []
    for i, m in enumerate(MODELS):
        a, b = f"B-{i + 1}", f"B-{i + 6}"
        ra, rb = tab.set_index("config").loc[a], tab.set_index("config").loc[b]
        add.append({"model": NAMES[m], "rank IC with": sg.loc[a, "rank IC"], "rank IC without": sg.loc[b, "rank IC"],
                    "R2 vs Daria with %": sg.loc[a, "R2 vs Daria benchmark %"],
                    "R2 vs Daria without %": sg.loc[b, "R2 vs Daria benchmark %"],
                    "net SR with": ra["net SR"], "net SR without": rb["net SR"],
                    "gross SR with": ra["gross SR"], "gross SR without": rb["gross SR"]})
    add = pd.DataFrame(add).set_index("model")
    add.to_csv(h.TABLES / "step4_B_sibling_value.csv")
    w(md_table(add, "{:.3f}"))
    w(f"\n## Feature importance of the best configuration (B-{best}, {DESC[best]})\n")
    w(f"Permutation importance: drop in the dev SG mean rank IC (base {ic0:.4f}) when a feature is "
      "shuffled across bonds inside each month.\n")
    w(md_table(imp.set_index("feature"), "{:.4f}"))
    w(f"\n![importance]({f2})\n")
    w("## Placebo (main configuration B-2, ridge: month order of the bond returns shuffled, all "
      "return-based features rebuilt, 100 runs)\n")
    w(md_table(pd.DataFrame([plc]).set_index("runs"), "{:.3f}") if plc else "not run\n")
    w(f"\n## Robustness of the best configuration (B-{best}), dev, never used for choosing\n")
    w(h.score_table(rob.to_dict("records"), ["universe", "description", "gross SR", "t NW6",
                                             "turnover", "net SR", "alpha MOM+5f t"]))
    w("\n## Tuning choices (inside each training window)\n")
    w(md_table(params.groupby("config")["chosen"].agg(lambda s: "; ".join(s)).to_frame(), "{}"))
    w(f"\nReport run time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step4_B.md").write_text("\n".join(L))
    print(md_table(fits[fits["universe"] == "SG"].set_index("config"), "{:.3f}"))
    print(h.score_table(rows))
    print(add.round(3).to_string())
    print(imp.round(4).to_string())
    print(plc)


def importance_figure(imp, best):
    import matplotlib.pyplot as plt
    from common import BLUE, MUTED, ORANGE, save_fig, style_axes
    d = imp.sort_values("rank IC drop")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    col = [ORANGE if (f in SIB or f.startswith("sibling")) else BLUE for f in d["feature"]]
    ax.barh(d["feature"], d["rank IC drop"], color=col, height=0.6)
    ax.axvline(0, color=MUTED, lw=0.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="sibling features"), Patch(color=BLUE, label="other")],
              frameon=False, fontsize=8, loc="lower right")
    style_axes(ax, f"B-{best}: permutation importance (drop in SG rank IC, dev)", None)
    return save_fig(fig, "step4_B_importance.png")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        cmd_fit(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "dev")
    elif cmd == "placebo":
        cmd_placebo(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "report":
        cmd_report()

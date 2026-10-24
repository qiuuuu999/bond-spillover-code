"""The single Step 4 run on 2019+ ("holdout, seen once before") -> results/step4_holdout.md

Runs the committed Step 4 winner (results/step4_winner.json) and both benchmarks on the
full data and scores payoff months 2019-01 .. 2024-04 (alphas to 2023-12), with and
without 2020. For information only: the best dev configuration of each track (Track C to
2023-12, net at the ASSUMED 50 bps). Refuses to run twice.
"""
import json
import time

import pandas as pd

import common4 as c4
from common4 import h
import registry4
import track_c as C
from common import md_table

OUT = h.TABLES / "step4_holdout.csv"


def best_dev(track):
    d = pd.read_csv(h.TABLES / f"step4_{track}_dev.csv")
    d = d[(d["method"] == track) & d["eligible"].astype(bool)]
    return d.sort_values("net SR", ascending=False).iloc[0]["config"]


def main():
    if OUT.exists():
        raise SystemExit("2019+ already run once; see results/step4_holdout.md")
    if not c4.winner4_committed():
        raise SystemExit("commit results/step4_winner.json first")
    t0 = time.time()
    win = json.loads(c4.WINNER4.read_text())
    fac = h.factors()
    b = h.benchmarks("holdout")
    strats = {"MOM": b["MOM"], "Pi": b["Pi"]}
    roles = {"MOM": "benchmark", "Pi": "benchmark"}
    labels = [win["label"]] + [x for x in [best_dev("A"), best_dev("B")] if x != win["label"]]
    for lab in labels:
        tr, k = lab.split("-")
        strats[lab] = registry4.build(tr, k, "holdout")
        roles[lab] = f"winner ({win['status']})" if lab == win["label"] else "best of its track on dev, information only"
    rows = []
    for drop in [False, True]:
        for name, st in strats.items():
            r = h.score(st, None if name == "MOM" else b["MOM"], fac, h.HOLD_START, h.HOLD_END, drop)
            rows.append({"label": c4.HOLD_LABEL, "sample": "2019+ excl. 2020" if drop else "2019+",
                         "strategy": name, "role": roles[name], **r})

    # Track C best dev configuration (information only; factor files end 2023-12)
    cbest = best_dev_c()
    F = C.load_factors("holdout")
    g, to = C.payoff(F, C.weights(F, C.CONFIGS[cbest.split("-")[1]]))
    for drop in [False, True]:
        r = C.score(g, to, b["MOM"].gross, fac, h.HOLD_START, C.HOLD_END_C, drop_2020=drop)
        rows.append({"label": c4.HOLD_LABEL, "sample": "2019+ excl. 2020" if drop else "2019+",
                     "strategy": cbest, "role": "best of Track C on dev, information only, ASSUMED cost (to 2023-12)",
                     **{k: v for k, v in r.items() if not k.startswith("net SR @")}})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT, index=False)

    # consistency: the full-data run must reproduce the dev run on dev months
    tr, k = win["label"].split("-")
    dev = registry4.build(tr, k, "dev")
    g1 = h.slice_(dev.gross, h.DEV_START, h.DEV_END)
    g2 = h.slice_(strats[win["label"]].gross, h.DEV_START, h.DEV_END)
    check = {"dev months": len(g1), "max abs difference in dev gross returns":
             float((g1 - g2.reindex(g1.index)).abs().max())}
    c4.save_json("holdout_check", check)

    nets = {k: h.net_series(v, h.HOLD_START, h.HOLD_END) for k, v in strats.items()}
    cnet = h.slice_(g - C.COST_MAIN * to.reindex(g.index).fillna(0), h.HOLD_START, C.HOLD_END_C)
    f1 = h.cumulative_figure({f"{win['label']} (winner)": nets[win["label"]], "MOM": nets["MOM"], "Pi": nets["Pi"]},
                             "step4_holdout_cumulative.png",
                             "2019-01 to 2024-04 (holdout, seen once before), SG, net of costs")
    yearly = pd.DataFrame({k: v.groupby(v.index.year).sum() * 100 for k, v in {**nets, cbest: cnet}.items()})
    yearly.index.name = "year"

    cols = ["sample", "strategy", "role", "months", "gross mean %", "gross SR", "t NW6", "turnover", "net SR",
            "net t NW6", "break-even bps", "alpha5f t", "alpha MOM+5f %", "alpha MOM+5f t"]
    L = []
    w = L.append
    w("# Step 4: 2019-01 to 2024-04 - holdout, seen once before\n")
    w("These months were already used once in Step 3, so they are **not a clean test**. They are "
      "reported because the protocol says so. Nothing here was used to choose anything.\n")
    w(f"Script: `src/step4/holdout4.py`, run once after the winner was committed: **{win['label']}** "
      f"({win['description']}), status '{win['status']}'. SG, `ret_texc`, rating-based costs. Alphas "
      "use 2019-01 to 2023-12 (the factor file ends there). Track C ends 2023-12 and uses the ASSUMED "
      "cost of 50 bps per unit of factor turnover.\n")
    w(f"Consistency check (full-data run vs dev run of the winner on dev months): {check}.\n")
    w(md_table(tab[cols].set_index("sample"), "{:.2f}"))
    w(f"\n![2019+]({f1})\n")
    w("**Net return by calendar year, % (sum of monthly net returns; Track C at the assumed cost)**\n")
    w(md_table(yearly, "{:.1f}"))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step4_holdout.md").write_text("\n".join(L))
    print(tab[cols].round(2).to_string())
    print(yearly.round(1))
    print(check)


def best_dev_c():
    d = pd.read_csv(h.TABLES / "step4_C_dev.csv")
    d = d[d["method"] == "C"]
    return d.sort_values("net SR", ascending=False).iloc[0]["config"]


if __name__ == "__main__":
    main()

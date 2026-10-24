"""The single holdout run -> results/step3_holdout.md

Runs the committed winner (results/step3_winner.json) and both benchmarks on the
full data and scores payoff months 2019-01 .. 2024-04 (alphas: up to 2023-12,
the end of the factor file). Also without 2020, and for all bonds and IG.
Refuses to run twice (the protocol allows one holdout run).
"""
import json
import time

import pandas as pd

import harness as h
import leadlag as ll
import registry
from common import md_table

OUT = h.TABLES / "step3_holdout.csv"


def main():
    if OUT.exists():
        raise SystemExit("holdout already run once; see results/step3_holdout.md")
    if not h.winner_committed():
        raise SystemExit("commit results/step3_winner.json first")
    t0 = time.time()
    win = json.loads(h.WINNER_FILE.read_text())
    fac = h.factors()
    rows, nets, check = [], {}, {}
    for uni in ["SG", "all", "IG"]:
        b = h.benchmarks("holdout", uni, "ret_texc_lead")
        s = registry.build(win["method"], win["config"], "holdout", uni, "ret_texc_lead")
        strats = {"MOM": b["MOM"], "Pi": b["Pi"], win["label"]: s}
        for drop in [False, True]:
            for name, st in strats.items():
                r = h.score(st, None if name == "MOM" else b["MOM"], fac, h.HOLD_START, h.HOLD_END, drop)
                rows.append({"universe": uni, "sample": "holdout excl. 2020" if drop else "holdout",
                             "strategy": name, **r})
        if uni == "SG":
            nets = {k: h.net_series(v, h.HOLD_START, h.HOLD_END) for k, v in strats.items()}
            # consistency: the full-data run must reproduce the dev-run numbers on dev months
            dev = registry.build(win["method"], win["config"], "dev")
            g1 = h.slice_(dev.gross, h.DEV_START, h.DEV_END)
            g2 = h.slice_(s.gross, h.DEV_START, h.DEV_END)
            check = {"dev months": len(g1), "max abs difference in dev gross returns":
                     float((g1 - g2.reindex(g1.index)).abs().max())}
        print(uni, f"{time.time() - t0:.0f}s")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT, index=False)
    h.save_json("holdout_check", check)

    f1 = h.cumulative_figure({f"{win['label']} (winner)": nets[win["label"]], "MOM": nets["MOM"],
                              "Pi": nets["Pi"]},
                             "step3_holdout_cumulative.png",
                             "Holdout 2019-01 to 2024-04, SG, net of costs")
    yearly = pd.DataFrame({k: v.groupby(v.index.year).sum() * 100 for k, v in nets.items()})
    yearly.index.name = "year"

    L = []
    w = L.append
    w("# Step 3: the holdout (run once)\n")
    w("Script: `src/step3/holdout.py`. Table: `results/tables/step3_holdout.csv`. The winner was "
      f"fixed on the development period and committed first: **{win['label']}** "
      f"({win['description']}), status '{win['status']}'.\n")
    w("Holdout payoff months: 2019-01 to 2024-04 (`ret_texc`). Alphas use 2019-01 to 2023-12 "
      "because the factor file ends in 2023-12.\n")
    w(f"Consistency check (full-data run vs dev run on dev months): {check}.\n")
    cols = ["universe", "sample", "strategy", "months", "gross mean %", "gross SR", "t NW6", "turnover",
            "net SR", "net t NW6", "break-even bps", "alpha5f t", "alpha MOM+5f %", "alpha MOM+5f t"]
    w(md_table(tab[cols].set_index("universe"), "{:.2f}"))
    w(f"\n![holdout]({f1})\n")
    w("**Net return by calendar year, SG, % (sum of monthly net returns)**\n")
    w(md_table(yearly, "{:.1f}"))
    w(f"\nRun time {time.time() - t0:.0f} s.\n")
    (h.RESULTS / "step3_holdout.md").write_text("\n".join(L))
    print(tab[cols].round(2).to_string())
    print(yearly.round(1))
    print(check)


if __name__ == "__main__":
    main()

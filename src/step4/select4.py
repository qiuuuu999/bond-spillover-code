"""Apply the pre-registered Step 4 winner rule to the dev results -> results/step4_winner.json

Rule: among eligible Track A and B configurations
with dev alpha t vs MOM + 5 factors > 1.5, the highest dev net Sharpe (SG, ret_texc).
Also: all 66 configurations of Steps 3 and 4 in one table, Deflated Sharpe and
Bonferroni with N = 66. Reads only dev tables (and rebuilds the winner on dev).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

import common4 as c4
from common4 import h
import registry4

sys.path.insert(0, str(c4.ROOT / "src"))
from phase5_stats import deflated_sharpe  # noqa: E402

COLS = ["config", "track", "description", "eligible", "gross SR", "t NW6", "turnover", "net SR",
        "net t NW6", "break-even bps", "alpha MOM+5f t", "corr MOM"]


def all_configs():
    s3 = pd.read_csv(h.TABLES / "step3_all_configs_dev.csv").assign(track="Step 3 " + "")
    s3["track"] = "Step 3 " + s3["method"]
    s3["eligible"] = False                         # Step 3 is closed; listed for the trial count
    parts = [s3]
    for t in ["A", "B", "C"]:
        d = pd.read_csv(h.TABLES / f"step4_{t}_dev.csv")
        d = d[d["method"] == t].assign(track=f"Step 4 {t}")
        if t == "C":
            d["description"] = d["description"] + " [net at ASSUMED 50 bps]"
        parts.append(d)
    allc = pd.concat(parts, ignore_index=True)[COLS]
    bench = pd.read_csv(h.TABLES / "step4_A_dev.csv").query("method == 'benchmark'").set_index("config")
    return allc, bench


def main():
    allc, bench = all_configs()
    assert len(allc) == c4.N_TRIALS, len(allc)
    allc.to_csv(h.TABLES / "step4_all66_dev.csv", index=False)
    mom_net, pi_net = float(bench.loc["MOM", "net SR"]), float(bench.loc["Pi", "net SR"])
    elig = allc[allc["eligible"].astype(bool)]
    assert len(elig) == 18, len(elig)
    qual = elig[elig["alpha MOM+5f t"] > c4.ALPHA_BAR]
    if len(qual):
        row, status = qual.sort_values("net SR", ascending=False).iloc[0], "qualified"
    else:
        row, status = elig.sort_values("net SR", ascending=False).iloc[0], "not qualified, for information only"
    track, k = row["config"].split("-")

    s = registry4.build(track, k, "dev")
    net = h.net_series(s, h.DEV_START, h.DEV_END)
    sr_var = float(np.var(allc["net SR"] / np.sqrt(12), ddof=1))
    dsr, sr0 = deflated_sharpe(net.values, c4.N_TRIALS, sr_var)
    p_alpha = 1 - norm.cdf(row["alpha MOM+5f t"])
    p_net = 1 - norm.cdf(row["net t NW6"])
    out = {
        "status": status, "track": track, "config": k, "label": row["config"], "description": row["description"],
        "dev net SR": float(row["net SR"]), "dev gross SR": float(row["gross SR"]),
        "dev alpha MOM+5f t": float(row["alpha MOM+5f t"]), "dev net t NW6": float(row["net t NW6"]),
        "dev MOM net SR": mom_net, "dev Pi net SR": pi_net,
        "beats both benchmarks on dev net SR": bool(status == "qualified" and row["net SR"] > max(mom_net, pi_net)),
        "qualifying configurations": qual["config"].tolist(),
        "n trials (Step 3 + Step 4)": c4.N_TRIALS,
        "DSR (N=66)": float(dsr), "SR0 annualised (best of 66 by luck)": float(sr0),
        "Bonferroni p alpha t (x66)": float(min(1.0, p_alpha * c4.N_TRIALS)),
        "Bonferroni p net t (x66)": float(min(1.0, p_net * c4.N_TRIALS)),
        "Bonferroni t bar (one-sided 5%, N=66)": float(norm.ppf(1 - 0.05 / c4.N_TRIALS)),
        "rule": "highest dev net SR among eligible Track A/B configs with dev alpha t vs MOM+5f > 1.5",
    }
    c4.WINNER4.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

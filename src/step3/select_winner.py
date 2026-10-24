"""Apply the pre-registered winner rule to the dev results -> results/step3_winner.json

Rule: among eligible configurations with
dev alpha t vs MOM + 5-factor > 1.5, the highest dev net Sharpe (SG, ret_texc).
Reads only the dev tables written by the method scripts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import harness as h
import registry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase5_stats import deflated_sharpe  # noqa: E402

N_TRIALS = 36
ALPHA_BAR = 1.5


def all_dev():
    frames = [pd.read_csv(h.TABLES / f"step3_{m}_dev.csv") for m in ["M1", "M2", "M3", "M4", "M5"]]
    d = pd.concat(frames, ignore_index=True)
    bench = d[d["method"] == "benchmark"].drop_duplicates("config")
    conf = d[d["method"] != "benchmark"].reset_index(drop=True)
    return conf, bench


def main():
    conf, bench = all_dev()
    assert len(conf) == N_TRIALS, len(conf)
    conf.to_csv(h.TABLES / "step3_all_configs_dev.csv", index=False)
    qual = conf[conf["eligible"] & (conf["alpha MOM+5f t"] > ALPHA_BAR)]
    mom_net = float(bench.set_index("config").loc["MOM", "net SR"])
    pi_net = float(bench.set_index("config").loc["Pi", "net SR"])
    if len(qual):
        row = qual.sort_values("net SR", ascending=False).iloc[0]
        status = "qualified"
    else:
        row = conf[conf["eligible"]].sort_values("net SR", ascending=False).iloc[0]
        status = "not qualified, for information only"
    method, k = row["config"].split("-")

    # Deflated Sharpe of the chosen configuration's dev net returns, N = 36 trials,
    # variance of the monthly net Sharpe across all 36 configurations (DSR (a) of Phase 5)
    s = registry.build(method, k, "dev")
    net = h.net_series(s, h.DEV_START, h.DEV_END)
    sr_var = float(np.var(conf["net SR"] / np.sqrt(12), ddof=1))
    dsr, sr0 = deflated_sharpe(net.values, N_TRIALS, sr_var)

    out = {
        "status": status,
        "method": method, "config": k, "label": row["config"], "description": row["description"],
        "dev net SR": float(row["net SR"]), "dev gross SR": float(row["gross SR"]),
        "dev alpha MOM+5f t": float(row["alpha MOM+5f t"]),
        "dev MOM net SR": mom_net, "dev Pi net SR": pi_net,
        "beats both benchmarks on dev net SR": bool(status == "qualified" and row["net SR"] > max(mom_net, pi_net)),
        "qualifying configurations": qual["config"].tolist(),
        "n trials": N_TRIALS, "DSR (N=36)": float(dsr), "SR0 annualised (best of 36 by luck)": float(sr0),
        "rule": "highest dev net SR among eligible configs with dev alpha t vs MOM+5f > 1.5",
    }
    h.WINNER_FILE.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

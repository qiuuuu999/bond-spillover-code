"""One entry point to build any Step 3 configuration in any mode (dev / holdout)."""
import harness as h
import m1_liquidity as m1
import m2_siblings as m2
import m3_residual as m3
import m4_clusters as m4
import m5_clean as m5

MODULES = {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5}


def build(method: str, k: str, mode: str, universe="SG", ret_col="ret_texc_lead") -> h.Strat:
    mod = MODULES[method]
    conf = mod.CONFIGS[k]
    if method == "M1":
        return m1.run_config(h.panel(mode), conf, universe, ret_col)[0]
    if method == "M2":
        return m2.strat(m2.signals(h.panel(mode), conf, universe, ret_col), conf)
    if method == "M3":
        return m3.run_config(h.benchmarks(mode, universe, ret_col)["port"], h.factors(), conf)
    if method == "M4":
        return m4.run_config(h.panel(mode), conf, universe, ret_col)[0]
    if method == "M5":
        return m5.run_config(m5.portfolios(mode, conf, universe, ret_col), conf)
    raise ValueError(method)


def description(method, k):
    return MODULES[method].DESC[k]

"""One entry point to build any Step 4 bond-level configuration (Tracks A, B) in any mode."""
import __main__
import pickle

import common4 as c4
from common4 import h
import track_a as A
import track_b as B


def build(track: str, k: str, mode: str, universe="SG") -> h.Strat:
    if track == "A":
        st, _ = A.build_all(c4.panel(mode), universe, mode=mode, keys=[k])
        return st[k]
    if track == "B":
        X = B.cached_features(mode)
        f = B.pred_file(k, mode)
        if not f.exists():
            B.cmd_fit(k, mode)
        __main__.ScaledMLP = B.ScaledMLP          # models pickled when track_b.py ran as a script
        return B.decile_strat(X, pickle.loads(f.read_bytes())["pred"], universe)
    raise ValueError(track)

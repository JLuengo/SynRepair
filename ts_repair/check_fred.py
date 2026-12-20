"""Print false positives and their contribution to squared error on FRED from cached inputs and logits.
Usage: python check_fred.py"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rcommon as rc  # noqa: E402

RES = os.path.join(HERE, "results")
for var in ("orig", "trunc"):
    data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}_s10.pkl"), "rb"))
    cache = pickle.load(open(os.path.join(RES, "cache", f"{var}_s10_{os.environ.get('TSR_MAIN_TAG', 'run2b')}.pkl"), "rb"))
    for rate in (0.05, 0.1, 0.15, 0.2, 0.25):
        keys = [k for k in data if k[0] == "FRED" and k[2] == rate]
        fp, share, sets, n = [], [], [], None
        for k in keys:
            d, lg = data[k], cache[k]["lg"]
            t, X, T = d["t"], d["X"], d["T"]
            fl = lg[:, 0] > 0
            cor = np.abs(X[:, 0] - T[:, 0]) > 0
            Y = rc.interp_flagged(t, X[:, 0], fl)
            e = (Y - T[:, 0]) ** 2
            fp.append(int((fl & ~cor).sum()))
            share.append(float(e[fl & ~cor].sum() / e.sum()))
            sets.append(set(np.where(fl & ~cor)[0]))
            n = len(T)
        always = set.intersection(*sets)
        print(f"{var} FRED rate {rate}: L {n}; clean steps flagged per run {np.mean(fp):.1f} (min {min(fp)}, max {max(fp)}); "
              f"flagged in all {len(keys)} runs {len(always)}; share of the squared error on them {np.mean(share):.2f}",
              flush=True)

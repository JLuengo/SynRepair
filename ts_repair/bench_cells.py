"""Write per-cell RMSE to results/dev_v2d from cached inputs and logits, or print input digests.
With TSR_BENCH_SUF (default _s10) the data cache is results/cache/data_<variant><suffix>.pkl, as in dev_bench.py.
Usage: python bench_cells.py <tag> [tag ...] | digest"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "results")
SUF = os.environ.get("TSR_BENCH_SUF", "_s10")
OSUF = "" if SUF == "_s10" else SUF


def digest():
    for var in ("orig", "trunc"):
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}{SUF}.pkl"), "rb"))
        h = hashlib.sha256()
        for k in sorted(data, key=repr):
            h.update(repr(k).encode())
            for f in ("t", "X", "T"):
                a = np.ascontiguousarray(np.asarray(data[k][f], float))
                h.update(str(a.shape).encode() + a.tobytes())
        print(var, len(data), h.hexdigest(), flush=True)


def main():
    import dev_compare as DC
    for var in ("orig", "trunc"):
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}{SUF}.pkl"), "rb"))
        for tag in sys.argv[1:]:
            p = os.path.join(RES, "dev_v2d", f"bench_{var}{OSUF}_{tag}.pkl")
            c = DC.cells(data, pickle.load(open(p, "rb")))
            json.dump(c, open(os.path.join(RES, "dev_v2d", f"cells_{var}{OSUF}_{tag}.json"), "w"))
            print(var, tag, len(c), "cells", flush=True)


if __name__ == "__main__":
    digest() if sys.argv[1] == "digest" else main()

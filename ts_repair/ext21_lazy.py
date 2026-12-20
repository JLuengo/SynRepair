"""Apply the fixed spike rule to external inputs, check shared scores against cached results and write
results/ext21u/lazy.pkl.
Usage: python ext21_lazy.py [n_jobs]"""
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import rcommon as rc  # noqa: E402

SET = (2.0, 0.75, 101, "diff")
OUT = os.path.join(U.RES, "ext21u", "lazy.pkl")


def rep(t, X):
    return rc.repair_spike(t, X, *SET[:3], mode="row" if X.shape[1] > 1 else "or", stat=SET[3])


def chunk(name, keys):
    data = U.load(name)
    items = {k: (T, t) for k, T, t in U.inputs(name, data) + U.low_inputs(name, data)}
    out = {}
    for key in keys:
        T, t = items[key]
        X, M = U.make_input(name, key[1], key[2], T, key[3], key[4], key[5], data["levels"])
        out[key] = ec.metrics(rep(t, X), X, T, M)
    return out


def main():
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    t0 = time.time()
    keys = {n: [k for k, _, _ in U.inputs(n, d) + U.low_inputs(n, d)] for n, d in ((n, U.load(n)) for n in U.NAMES)}
    tasks = [(n, keys[n][i::nj * 2]) for n in U.NAMES for i in range(nj * 2)]
    res = {}
    for p in Parallel(n_jobs=nj)(delayed(chunk)(*tk) for tk in tasks):
        res.update(p)
    U.need(len(res) == sum(len(v) for v in keys.values()), "inputs missing")
    old = {}
    for part in ("ext1", "ext9"):
        old.update(pickle.load(open(os.path.join(U.RES, "paper", f"lazysyn2_{part}.pkl"), "rb"))["results"])
    common = [k for k in res if k in old]
    bad = [k for k in common if any(res[k][f] != old[k][f] for f in ("sse", "sse_cor", "sse_ok", "dirty_sse", "n_cor",
                                                                    "n_chg", "n_tp", "L"))]
    print(f"check: {len(common)} inputs in common with the earlier runs, {len(bad)} different", flush=True)
    U.need(not bad, "the fixed rule differs from the earlier runs")
    with open(OUT, "wb") as fh:
        pickle.dump({"setting": SET, "check": {"common": len(common), "different": 0}, "results": res}, fh)
    print(f"{len(res)} inputs in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

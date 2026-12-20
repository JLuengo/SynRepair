"""Evaluate identity, Hampel and spike rules on prepared inputs. Write ext/simple_<collection>_t<tier>.pkl.
Usage: python ext_simple.py <ext_data_dir> <results_dir> [collections] [n_jobs]"""
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import rcommon as rc  # noqa: E402

ROOT, RES = sys.argv[1:3]
COLLS = sys.argv[3].split(",") if len(sys.argv) > 3 else ec.COLLS
NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 8
SYN = (3.0, 0.9, 101, "interp")
GRID = [(k, q, W, st, md) for k in (2.0, 3.0, 4.0, 6.0) for q in (0.5, 0.75, 0.9) for W in (21, 101)
        for st in ("diff", "res", "extrap") for md in ("or", "row")]


def hampel_local(X):
    Y = X.copy()
    for d in range(X.shape[1]):
        med = median_filter(X[:, d], size=7, mode="nearest")
        mad = median_filter(np.abs(X[:, d] - med), size=7, mode="nearest")
        fl = np.abs(X[:, d] - med) > 3 * 1.4826 * mad
        Y[fl, d] = med[fl]
    return Y


def selftuned(t, X, seed):
    n, D = X.shape
    rng = np.random.default_rng(5000 + seed)
    m = np.zeros(n, bool)
    m[rng.choice(np.arange(min(100, n - 1), n), max(1, int(0.05 * n)), replace=False)] = True
    sd = np.percentile(X, 90, axis=0) - np.percentile(X, 10, axis=0) + 1e-12
    X2 = X.copy()
    X2[m] = np.clip(X[m] + rng.normal(0, 1, (m.sum(), D)) * sd, X.min(0), X.max(0))
    best, bk = np.inf, None
    for s in GRID:
        if D == 1 and s[4] == "row":
            continue
        Y = rc.repair_spike(t, X2, s[0], s[1], s[2], mode=s[4], stat=s[3])
        e = float(np.sqrt(np.mean((Y[m] - X[m]) ** 2)))
        if e < best:
            best, bk = e, s
    return rc.repair_spike(t, X, bk[0], bk[1], bk[2], mode=bk[4], stat=bk[3])


def task(name, items):
    out = {}
    for key, T, t in items:
        X, M = ec.make_input(name, key[1], key[2], T, key[3], key[4], key[5])
        D = X.shape[1]
        r = {"identity": ec.metrics(X, X, T, M), "hampel": ec.metrics(hampel_local(X), X, T, M)}
        r["lazy_syn"] = ec.metrics(rc.repair_spike(t, X, *SYN[:3], mode="row" if D > 1 else "or", stat=SYN[3]), X, T, M)
        r["selftuned"] = ec.metrics(selftuned(t, X, key[5]), X, T, M)
        out[key] = r
    return out


def main():
    os.makedirs(os.path.join(RES, "ext"), exist_ok=True)
    for name in COLLS:
        data = ec.load(ROOT, name)
        for tier in (1, 2):
            t0 = time.time()
            items = ec.inputs(name, data, tier)
            chunks = [items[i::NJ * 4] for i in range(NJ * 4)]
            res = {}
            for r in Parallel(n_jobs=NJ)(delayed(task)(name, c) for c in chunks if c):
                res.update(r)
            pickle.dump(res, open(os.path.join(RES, "ext", f"simple_{name}_t{tier}.pkl"), "wb"))
            print(f"{name} tier {tier}: {len(res)} inputs in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

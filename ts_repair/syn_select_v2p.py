"""Rank spike detector settings on synthetic training batches. Print the ranking and write
results/syn_select_v2p.json.
Usage: python syn_select_v2p.py [n_per_length] [n_jobs]"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icl_net2 as N2  # noqa: E402
import rcommon as rc  # noqa: E402

NPL = int(sys.argv[1]) if len(sys.argv) > 1 else 48
NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 16
GRID = [(k, q, W, st) for k in (2.0, 3.0, 4.0, 5.0, 6.0, 8.0) for q in (0.5, 0.75, 0.9) for W in (21, 101)
        for st in ("diff", "interp", "res", "extrap")]


def score(setting, series):
    k, q, W, st = setting
    out = []
    for x, y in series:
        t = np.arange(len(y), dtype=float)
        rep = rc.repair_spike(t, y[:, None], k, q, W, mode="or", stat=st)[:, 0]
        e, e0 = np.sqrt(np.mean((rep - x) ** 2)), np.sqrt(np.mean((y - x) ** 2))
        if e0 > 0:
            out.append(np.log(max(e, 1e-12) / e0))
    return float(np.mean(out))


def main():
    t0 = time.time()
    torch.manual_seed(777)
    random.seed(777)
    series = []
    for L in (593, 2048, 8192):
        _, _, y, x, _ = N2.batch2(NPL, L, "cpu")
        series += [(x[i].numpy().astype(float), y[i].numpy().astype(float)) for i in range(NPL)]
    scores = Parallel(n_jobs=NJ)(delayed(score)(s, series) for s in GRID)
    order = np.argsort(scores)
    rank = [("_".join(map(str, GRID[i])), float(np.exp(scores[i]))) for i in order]
    print("series", len(series), "| top settings:", [(a, round(b, 4)) for a, b in rank[:8]], flush=True)
    old = "3.0_0.9_101_interp"
    print("previous setting", old, "rank", [a for a, _ in rank].index(old) + 1, "score", round(dict(rank)[old], 4))
    json.dump({"chosen": rank[0][0], "ranking": rank, "n_series": len(series), "seconds": time.time() - t0},
              open(os.path.join(HERE, "results", "syn_select_v2p.json"), "x"), indent=1)
    print(f"chosen {rank[0][0]} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

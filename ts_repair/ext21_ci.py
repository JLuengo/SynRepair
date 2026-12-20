"""Uncertainty of the main external effect: percentile bootstrap over the 21 collections (10,000 resamples, seed 0) of
the geometric mean of the ratio of the mean NRMSE of SynRepair to that of each comparator, for errors affecting whole
rows (from <TSR_V2_RES or results>/ext21/tables.json). Writes ext21/ci.json in the same folder.
Usage: python ext21_ci.py"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TSR_V2_RES") or os.path.join(HERE, "results")


def main():
    W = json.load(open(os.path.join(RES, "ext21", "tables.json")))["groups"]["whole"]["effects"]
    names = sorted(W)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(names), size=(10000, len(names)))
    out = {}
    for comp in ("calSHoT", "calBest", "lazy_syn"):
        lr = np.array([np.log(W[n]["v2"] / W[n][comp]) for n in names])
        boot = np.exp(lr[idx].mean(1))
        out[comp] = {"geo": float(np.exp(lr.mean())), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "n": len(names)}
        print(comp, round(out[comp]["geo"], 3), [round(x, 3) for x in out[comp]["ci95"]])
    json.dump(out, open(os.path.join(RES, "ext21", "ci.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

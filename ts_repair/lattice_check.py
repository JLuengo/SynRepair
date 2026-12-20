"""Check injected values against each channel's clean lattice using cached benchmark inputs and prepared
episodes. Write results/ext21/lattice_check.json.
Usage: python lattice_check.py"""
import json
import os
import pickle
import sys
from functools import reduce
from math import gcd

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402
from icl_eval_loaders import grid_decimals  # noqa: E402

RES = os.path.join(HERE, "results")
EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")


def lattice(clean):
    """clean (n,) -> p, k, u0 (None if the values are not on their decimal grid)"""
    p = grid_decimals(clean)
    u = np.round(clean * 10.0 ** p)
    if np.abs(u - clean * 10.0 ** p).max() > 1e-6 * max(1.0, np.abs(u).max()):
        return p, None, None
    d = np.unique(u - u.min()).astype(np.int64)
    k = int(reduce(gcd, d[d > 0].tolist(), 0)) if (d > 0).any() else 0
    return p, k, float(u.min())


def channel_report(cleans, X, T):
    """cleans: list of clean arrays (n_i, D) defining the lattice; X, T: one dirty input and its truth"""
    out = []
    for d in range(T.shape[1]):
        p, k, u0 = lattice(np.concatenate([c[:, d] for c in cleans]))
        r = {"channel": d, "decimals": p, "k": k}
        if k and k > 1:
            cor = X[:, d] != T[:, d]
            ux = np.round(X[cor, d] * 10.0 ** p)
            r["corrupted"] = int(cor.sum())
            r["off_lattice"] = float(np.mean(np.mod(ux - u0, k) != 0)) if cor.any() else None
        out.append(r)
    return out


def summary(rep):
    ks = [r["k"] for r in rep]
    coarse = [r for r in rep if r["k"] and r["k"] > 1]
    return {"D": len(rep), "channels_coarse": len(coarse), "k": sorted(set(k for k in ks if k and k > 1)),
            "off_lattice_mean": float(np.mean([r["off_lattice"] for r in coarse if r.get("off_lattice") is not None]))
            if coarse else None, "not_on_decimal_grid": sum(k is None for k in ks)}


def main():
    res = {"benchmark": {}, "external": {}}
    for var in ("orig", "trunc"):
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}_s10.pkl"), "rb"))
        for key, d in data.items():
            if key[2] == 0.25 and key[3] == 1 and f"{key[0]}|{var}" not in res["benchmark"]:
                rep = channel_report([d["T"]], d["X"], d["T"])
                res["benchmark"][f"{key[0]}|{var}"] = {"summary": summary(rep), "channels": rep}
    for name in ["saugeen", "silso", "births", "pedestrian", "metro"] + e9.collections(EXT9):
        data = e9.load(name, EXT1, EXT9)
        T = data["test"][0]
        X, M = e9.make_input(name, "test", 0, T, "range", 0.25, 6, data.get("levels"))
        rep = channel_report(data["test"], X, T)
        res["external"][name] = {"summary": summary(rep), "channels": rep}
    for name in e10.collections():
        data = e10.load(name)
        T = data["test"][0]
        X, M = e10.make_input(name, "test", 0, T, "range", 0.25, 1)
        rep = channel_report(data["test"], X, T)
        res["external"][name] = {"summary": summary(rep), "channels": rep}
    for part in ("benchmark", "external"):
        print(part)
        for k, v in res[part].items():
            print(f"  {k:18s} {v['summary']}", flush=True)
    with open(os.path.join(RES, "ext21", "lattice_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()

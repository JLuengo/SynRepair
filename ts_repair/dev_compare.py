"""Compare benchmark cells and external errors by tag. Write dev_v2d/compare.json under TSR_V2_RES or
results.
Usage: python dev_compare.py <tag> [tag ...]"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_sets as bs  # noqa: E402
import rcommon as rc  # noqa: E402

RES = os.path.join(HERE, "results")
DEV = os.path.join(RES, "dev_v2d")
RATES = [0.05, 0.1, 0.15, 0.2, 0.25]


def model_rmse(d, lg):
    X, T, t = d["X"], d["T"], d["t"]
    D = X.shape[1]
    fl = np.repeat(lg.mean(1, keepdims=True), D, 1) > 0 if D > 1 else lg > 0
    return rc.rms(np.column_stack([rc.interp_flagged(t, X[:, j], fl[:, j]) for j in range(D)]), T)


def cells(data, cache):
    out = {}
    present = {k[0] for k in data}
    for ds in [d for d in bs.DATASETS if d in present]:
        for rt in RATES:
            per_seed = {}
            for k in data:
                if k[0] == ds and k[2] == rt:
                    per_seed.setdefault(k[3], []).append(model_rmse(data[k], cache[k]["lg"]))
            out[f"{ds}_{rt}"] = float(np.mean([np.mean(v) for v in per_seed.values()]))
    return out


def geo(r):
    r = np.asarray(list(r), float)
    return float(np.exp(np.mean(np.log(r)))), int((r < 1).sum()), len(r)


def main():
    tags = sys.argv[1:]
    res = {"bench": {}, "e9": {}}
    for var in ("orig", "trunc"):
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}_s10.pkl"), "rb"))
        rpath = os.path.join(RES, "cache", f"{var}_s10_run2b.pkl")
        ref = {}
        if os.path.exists(rpath):                     # reference printed with each model, on the runs it covers
            rcache = pickle.load(open(rpath, "rb"))
            ref = cells({k: v for k, v in data.items() if k in rcache}, rcache)
        res["bench"][var] = {"v2_official": ref}
        for tag in tags:
            p = os.path.join(DEV, f"bench_{var}_{tag}.pkl")
            pc = os.path.join(DEV, f"cells_{var}_{tag}.json")          # cells computed where the logits are (bench_cells.py)
            if os.path.exists(pc):
                c = json.load(open(pc))
            elif os.path.exists(p):
                c = cells(data, pickle.load(open(p, "rb")))
            else:
                continue
            g, nb, n = geo(c[k] / ref[k] for k in ref) if ref else (float("nan"), 0, 0)
            res["bench"][var][tag] = {"cells": c, "geo_ratio": g, "better": nb, "n": n}
            print(f"bench {var:5s} {tag:12s} geo ratio vs v2 {g:.4f}  better {nb}/{n}", flush=True)
    sys.path.insert(0, HERE)
    import ext21_common as U
    u21dir = os.path.join(os.environ.get("TSR_V2_RES") or RES, "dev_v2d", "u21")
    res["u21"] = {}
    for tag in tags:
        files = {n: os.path.join(u21dir, tag, f"{n}.json") for n in U.NAMES}
        if not all(os.path.exists(f) for f in files.values()):
            print(f"u21 {tag}: collections missing", flush=True)
            continue
        J = {n: json.load(open(f)) for n, f in files.items()}
        res["u21"][tag] = {g: {n: J[n]["groups"][g]["err"] for n in U.NAMES if g in J[n]["groups"]} for g in U.GROUPS}
        res["u21"][tag]["dirty"] = {g: {n: J[n]["groups"][g]["dirty"] for n in U.NAMES if g in J[n]["groups"]}
                                    for g in U.GROUPS}
        res["u21"][tag]["nonfinite"] = int(sum(J[n]["nonfinite"] for n in U.NAMES))
        res["u21"][tag]["mean_clean"] = float(np.mean(list(res["u21"][tag]["clean"].values())))
        print(f"u21 {tag:12s} mean whole {np.mean(list(res['u21'][tag]['whole'].values())):.4f}  mean clean "
              f"{res['u21'][tag]['mean_clean']:.5f}", flush=True)
    e9 = {t: json.load(open(os.path.join(DEV, f"e9_{t}.json"))) for t in ["v2"] + tags
          if os.path.exists(os.path.join(DEV, f"e9_{t}.json"))}
    if "v2" in e9:
        ref = e9["v2"]["collections"]
        for tag, r in e9.items():
            col = r["collections"]
            g, nb, n = geo(col[k]["whole"] / ref[k]["whole"] for k in ref)
            clean = float(np.mean([col[k]["clean"] for k in ref]))
            res["e9"][tag] = {"geo_ratio_whole": g, "better": nb, "n": n, "mean_clean": clean,
                              "whole": {k: col[k]["whole"] for k in ref}, "clean": {k: col[k]["clean"] for k in ref}}
            print(f"e9 {tag:12s} whole-row geo ratio vs v2 {g:.4f}  better {nb}/{n}  mean clean {clean:.5f}", flush=True)
    if all(t in res["bench"]["orig"] and t in res["bench"]["trunc"] and t in res["e9"] for t in ("v2d", "re_s1")):
        b, e = res["bench"], res["e9"]
        c1 = all(b[v]["v2d"]["geo_ratio"] <= max(1.0, b[v]["re_s1"]["geo_ratio"]) for v in ("orig", "trunc"))
        c2 = e["v2d"]["geo_ratio_whole"] <= max(1.0, e["re_s1"]["geo_ratio_whole"])
        c3 = e["v2d"]["mean_clean"] <= max(e["v2"]["mean_clean"], e["re_s1"]["mean_clean"])
        res["adoption"] = {"bench": c1, "e9_whole": c2, "e9_clean": c3, "adopt_v2d": bool(c1 and c2 and c3)}
        print("adoption criterion:", res["adoption"], flush=True)
    out = os.path.join(os.environ["TSR_V2_RES"], "dev_v2d") if os.environ.get("TSR_V2_RES") else DEV
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "compare.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()

"""Update SynRepair scores from cached benchmark logits, input series and published scores. Write
final_orig.json and final_trunc.json to the output directory.
Usage: python final_swap.py <tag> <out_dir>"""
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
TAG, OUT = sys.argv[1], sys.argv[2]


def model_rmse(d, c):
    X, T, t = d["X"], d["T"], d["t"]
    D = X.shape[1]
    lg = c["lg"]
    fl = np.repeat(lg.mean(1, keepdims=True), D, 1) > 0 if D > 1 else lg > 0
    return rc.rms(np.column_stack([rc.interp_flagged(t, X[:, j], fl[:, j]) for j in range(D)]), T)


def main():
    os.makedirs(OUT, exist_ok=True)
    for var in ("orig", "trunc"):
        old = json.load(open(os.path.join(RES, f"final_{var}.json")))
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}_s10.pkl"), "rb"))
        cache = pickle.load(open(os.path.join(RES, "cache", f"{var}_s10_{TAG}.pkl"), "rb"))
        pub_runs = {}
        for r in bs.published_runs(RES, var):
            pub_runs.setdefault((r["ds"], r["rate"]), {}).setdefault(r["seed"], []).append(r["rms"])
        new = []
        for o in old:
            ds, rt = o["ds"], o["rate"]
            per_seed = {}
            for k in data:
                if k[0] == ds and k[2] == rt:
                    per_seed.setdefault(k[3], []).append(model_rmse(data[k], cache[k]))
            seeds = sorted(per_seed)
            mod = np.array([np.mean(per_seed[s]) for s in seeds])
            o = dict(o)
            o["v2"], o["v2_per_seed"] = float(mod.mean()), mod.tolist()
            if (ds, rt) in pub_runs and o["paired"] != "-":
                pr = pub_runs[(ds, rt)]
                pseed = np.array([np.mean([x[o["method"]] for x in pr[s]]) for s in seeds])
                o["paired"] = f"{int((mod < pseed).sum())}/{len(seeds)}"
            new.append(o)
        json.dump(new, open(os.path.join(OUT, f"final_{var}.json"), "w"))
        diff = max(abs(a["v2"] / b["v2"] - 1) for a, b in zip(new, old))
        print(f"{var}: written; largest relative change of the v2 cell error against the official file {diff:.3g}")


if __name__ == "__main__":
    main()

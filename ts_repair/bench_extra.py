"""Evaluate the leak rule and alternative repair decisions from cached inputs and logits. Write
paper/bench_extra.json under the results directory.
Usage: python bench_extra.py"""
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rcommon as rc  # noqa: E402

RES = os.path.join(HERE, "results")
# TSR_MAIN_TAG selects the benchmark cache for the main model.
V2RES = os.environ.get("TSR_V2_RES", RES)
MAIN = os.environ.get("TSR_MAIN_TAG", "run2b")
OUT = os.path.join(V2RES, "paper", "bench_extra.json")
MODELS = {"v2": os.path.join(RES, "cache", "{var}_s10_" + MAIN + ".pkl"),
          "fx_s1": os.path.join(RES, "dev_v2d", "bench_{var}_fx_s1.pkl"),
          "fx_s2": os.path.join(RES, "dev_v2d", "bench_{var}_fx_s2.pkl")}


def on_grid(x, p):
    v = x * 10.0 ** p
    return np.abs(v - np.round(v)) < 1e-8 + 1e-12 * np.abs(v)


def rule(x):
    """as artefact.rule"""
    for p in range(0, 9):
        g = on_grid(x, p)
        if g.mean() >= 0.6:
            break
    b = (x == x.max()) | (x == x.min())
    n = len(x)
    left, right = b[np.clip(np.arange(n) - 1, 0, n - 1)], b[np.clip(np.arange(n) + 1, 0, n - 1)]
    return ~g, b & ~(left & right)


def fix(t, X, F):
    return np.column_stack([rc.interp_flagged(t, X[:, d], F[:, d]) for d in range(X.shape[1])])


def leak_one(t, X, T):
    n, D = X.shape
    G, B = np.zeros((n, D), bool), np.zeros((n, D), bool)
    for d in range(D):
        G[:, d], B[:, d] = rule(X[:, d])
    pos = np.abs(X - T) > 0
    F = G | B
    if D > 1:
        F = np.repeat(F.any(1)[:, None], D, 1)
        B = np.repeat(B.any(1)[:, None], D, 1)
    ext_clean = (X == T.max(0)) | (X == T.min(0))
    ext_obs = (X == X.max(0)) | (X == X.min(0))
    npos = max(1, int(pos.sum()))
    return {"dirty": rc.rms(X, T), "rule": rc.rms(fix(t, X, F), T), "bound": rc.rms(fix(t, X, B), T),
            "n_dirty": int(pos.sum()), "n_flag": int(F.sum()), "n_flag_clean": int((F & ~pos).sum()),
            "off_grid": float((G & pos).sum() / npos), "tie_clean_ext": int((ext_clean & pos).sum()),
            "tie_obs_ext": int((ext_obs & pos).sum()), "D": D}


def decisions(lg, lg1):
    D = lg.shape[1]
    if D == 1:
        return {"row": lg > 0, "cell": lg > 0, "any": lg > 0, "pass1": lg1 > 0}
    rep = lambda r: np.repeat(r[:, None], D, 1)
    return {"row": rep(lg.mean(1) > 0), "cell": lg > 0, "any": rep(lg.max(1) > 0), "pass1": rep(lg1.mean(1) > 0)}


def main():
    t0 = time.time()
    out = {"leak": {}, "abl": {}, "det": {}}
    for var in ("orig", "trunc"):
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}_s10.pkl"), "rb"))
        out["leak"][var] = {"|".join(map(str, k)): leak_one(d["t"], d["X"], d["T"]) for k, d in data.items()}
        print(f"leak {var}: {len(data)} inputs, {time.time() - t0:.0f} s", flush=True)
        out["abl"][var], out["det"][var] = {}, {}
        for tag, path in MODELS.items():
            if not os.path.exists(path.format(var=var)):
                continue
            cache = pickle.load(open(path.format(var=var), "rb"))
            res, det = {}, {}
            for k, d in data.items():
                t, X, T = d["t"], d["X"], d["T"]
                dec = decisions(cache[k]["lg"], cache[k]["lg1"])
                r = {m: rc.rms(fix(t, X, F), T) for m, F in dec.items()}
                if "v" in cache[k]:
                    F = dec["row"]
                    r["value"] = rc.rms(np.where(F, cache[k]["v"], X), T)
                res["|".join(map(str, k))] = r
                cor = (np.abs(X - T) > 0).any(1)
                fl = dec["row"][:, 0]
                det["|".join(map(str, k))] = [int((fl & cor).sum()), int(fl.sum()), int(cor.sum())]
            out["abl"][var][tag], out["det"][var][tag] = res, det
            print(f"abl {var} {tag}: {time.time() - t0:.0f} s", flush=True)
            del cache
        del data
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"))
    print(f"written {OUT} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

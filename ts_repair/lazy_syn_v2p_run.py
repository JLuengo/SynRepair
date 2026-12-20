"""Apply the fixed spike rule to benchmark or external inputs. Save scores in
results/paper/lazysyn2_<part>.pkl.
Usage: python lazy_syn_v2p_run.py <part: bench|ext1|ext9|ext10> [n_jobs]"""
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_sets as bs  # noqa: E402
import rcommon as rc  # noqa: E402

SET = (2.0, 0.75, 101, "diff")
PART = sys.argv[1]
NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 16
OUT = os.path.join(HERE, "results", "paper")
SHOT = os.path.join(HERE, "ext_shotclean")
EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")


def rep(t, X):
    return rc.repair_spike(t, X, *SET[:3], mode="row" if X.shape[1] > 1 else "or", stat=SET[3])


def bench_one(ds, fname, rate, seed, var):
    import icl_eval_loaders as ld
    t, X, T = ld.load_variant(SHOT, var, bs.CFG[ds][0], fname, rate, seed)
    X, T = np.asarray(X, float), np.asarray(T, float)
    X, T = (X[:, None], T[:, None]) if X.ndim == 1 else (X, T)
    return {"var": var, "ds": ds, "file": fname, "rate": rate, "seed": seed, "rms": rc.rms(rep(np.asarray(t, float), X), T)}


def ext_chunk(kind, name, keys):
    import ext_common as ec
    out = {}
    if kind == "ext1":
        data = ec.load(EXT1, name)
        for key in keys:
            T = data[key[1]][key[2]]
            t = data[f"t_{key[1]}"][key[2]]
            X, M = ec.make_input(name, key[1], key[2], T, key[3], key[4], key[5])
            out[key] = ec.metrics(rep(t, X), X, T, M)
    elif kind == "ext9":
        import ext9_common as e9
        data = e9.load(name, EXT1, EXT9)
        for key in keys:
            T, t = data[key[1]][key[2]], data[f"t_{key[1]}"][key[2]]
            X, M = e9.make_input(name, key[1], key[2], T, key[3], key[4], key[5], data["levels"])
            out[key] = ec.metrics(rep(t, X), X, T, M)
    else:
        import ext10_common as e10
        data = e10.load(name)
        for key in keys:
            T, t = data[key[1]][key[2]], data[f"t_{key[1]}"][key[2]]
            X, M = e10.make_input(name, key[1], key[2], T, key[3], key[4], key[5])
            out[key] = ec.metrics(rep(t, X), X, T, M)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    if PART == "bench":
        jobs = [(ds, f, r, s, v) for v in ("orig", "trunc") for ds in bs.DATASETS for f in bs.CFG[ds][1]
                for r in (0.05, 0.1, 0.15, 0.2, 0.25) for s in range(1, 11)]
        res = Parallel(n_jobs=NJ)(delayed(bench_one)(*j) for j in jobs)
    else:
        import ext_common as ec
        if PART == "ext1":
            names = ec.COLLS
            keys = {n: [k for tier in (1, 2) for k, _, _ in ec.inputs(n, ec.load(EXT1, n), tier)] for n in names}
        elif PART == "ext9":
            import ext9_common as e9
            names = e9.collections(EXT9)
            keys = {n: [k for k, _, _ in e9.inputs(n, e9.load(n, EXT1, EXT9))] for n in names}
        else:
            import ext10_common as e10
            names = e10.collections()
            keys = {n: [k for k, _, _ in e10.inputs(n, e10.load(n))] for n in names}
        tasks = [(PART, n, keys[n][i::NJ * 2]) for n in names for i in range(NJ * 2)]
        parts = Parallel(n_jobs=NJ)(delayed(ext_chunk)(*tk) for tk in tasks)
        res = {}
        for p in parts:
            res.update(p)
        exp = sum(len(v) for v in keys.values())
        assert len(res) == exp, (len(res), exp)
    with open(os.path.join(OUT, f"lazysyn2_{PART}.pkl"), "xb") as fh:
        pickle.dump({"setting": SET, "results": res}, fh)
    print(f"{PART}: {len(res)} entries in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

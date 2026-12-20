"""Evaluate the parameter grids on the first test episode of each collection. Write scores to
results/ext21u/oracle.
Usage: python ext21_oracle.py <collections|all> [n_jobs]"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import ext9_pub as P  # noqa: E402

RES = U.RES
OUT = os.path.join(RES, "ext21u", "oracle")
NAMES = list(U.NAMES)
MV = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "P", "B", "S", "C"]


def methods(name):
    return [m for m in MV if m != "C"] if name in U.UNIV else MV


def setup(name):
    """-> items [(key, X, M, T, t_steps, s)], calibration file"""
    import ext21_pub as XP
    data = U.load(name)
    cal = json.load(open(XP.cal_path(name)))
    st = U.pub_step(name, data)
    fams, seed = [f for f in U.families(data) if f in U.WHOLE], U.SEEDS[0]
    T, t = data["test"][0], data["t_test"][0]
    s = U.scales(data)[0]
    items = []
    for fam in fams:
        for r in (0.05, 0.25):
            key = (name, "test", 0, fam, r, seed)
            X, M = U.make_input(name, "test", 0, T, fam, r, seed, data["levels"])
            items.append((key, X, M, T, U.in_steps(t, st), s))
    return items, cal


def grid(name, T, t):
    out = {}
    for m in methods(name):
        if m == "EWMA":
            out[m] = [{"S": [1.0] * T.shape[1], "A": [1.0] * T.shape[1], "W": 10, "alpha": a, "level": None} for a in P.ALPHAS]
        else:
            cl = []
            for lv in P.LEVELS:
                S, A = P.bounds(T, t, lv)
                for W in ([10] if m == "B" else P.WINDOWS):
                    cl.append({"S": S, "A": A, "W": W, "alpha": 0.042, "level": lv})
            out[m] = cl
    return out


def task(name, m, ci):
    items, cal = setup(name)
    if name in U.UNIV:
        import extU_pub
        EP = extU_pub.ext_pub()
        L_ = EP._imports()

        def rep(X, T, t, cfg):
            try:
                Y = EP.run_one(L_, m, X, T, t, cfg, 1)
                return (Y, "ok") if Y.shape == X.shape and np.isfinite(Y).all() else (None, "error: output")
            except Exception as e:
                return None, f"error: {type(e).__name__}"
    else:
        L_ = P._imports()
        fit = np.asarray(cal["fit"], float)

        def rep(X, T, t, cfg):
            return P.repair(L_, m, X, T, t, cfg, fit)
    errs = []
    for key, X, M, T, t, s in items:
        cfg = grid(name, T, t)[m][ci]
        Y, st = rep(X, T, t, cfg)
        errs.append(U.nrmse(((Y - T) ** 2).sum(0), len(T), s) if st == "ok" else float("nan"))
    return name, m, ci, errs


PARTS = os.path.join(OUT, "oracle_parts")


def part(name, m, ci):
    return os.path.join(PARTS, f"{name}_{m}_{ci}.json")


def one(name, m, ci):
    """one (collection, method, configuration) in its own process, written atomically"""
    _, _, _, errs = task(name, m, int(ci))
    tmp = part(name, m, ci) + f".tmp{os.getpid()}"
    json.dump(errs, open(tmp, "w"))
    os.replace(tmp, part(name, m, ci))


def main():
    """every task in its own process (a crash in the authors' compiled code loses only that configuration, recorded as
    failed); finished tasks are kept in oracle_parts/ and skipped when the script is run again"""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    names = NAMES if sys.argv[1] == "all" else sys.argv[1].split(",")
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    os.makedirs(PARTS, exist_ok=True)
    t0 = time.time()
    meta = {}
    for n in names:
        items, _ = setup(n)
        g = grid(n, items[0][3], items[0][4])
        meta[n] = {"keys": [list(k) for k, *_ in items], "methods": methods(n),
                   "identity": [U.nrmse(((X - T) ** 2).sum(0), len(T), s) for _, X, _, T, _, s in items],
                   "configs": {m: [{"W": c["W"], "alpha": c["alpha"], "level": c["level"]} for c in g[m]] for m in methods(n)}}
    order = {"SpeedAcc": 0, "P": 1, "MTCSC": 2, "SCREEN": 2, "S": 3, "C": 3, "B": 4, "EWMA": 5}
    tasks = sorted([(n, m, ci) for n in names for m in methods(n) for ci in range(len(meta[n]["configs"][m]))],
                   key=lambda z: order[z[1]])
    todo = [z for z in tasks if not os.path.exists(part(*z)) and not os.path.exists(part(*z) + ".crash")]
    print(f"{len(tasks)} tasks, {len(todo)} to run", flush=True)

    def run(z):
        try:
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "one", z[0], z[1], str(z[2])], capture_output=True,
                               text=True, timeout=4 * 3600, cwd=HERE,
                               env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            msg = f"return code {r.returncode}\n{r.stderr[-3000:]}"
        except subprocess.TimeoutExpired:
            msg = "timeout after 4 h"
        if not os.path.exists(part(*z)):
            open(part(*z) + ".crash", "w").write(msg)
        return z
    done = 0
    with ThreadPoolExecutor(nj) as ex:
        for z in ex.map(run, todo):
            done += 1
            if done % 25 == 0 or done == len(todo):
                print(f"{done}/{len(todo)} in {time.time() - t0:.0f} s", flush=True)
    crashed = []
    for n in names:
        meta[n]["nrmse"] = {m: [] for m in methods(n)}
        for m in methods(n):
            for ci in range(len(meta[n]["configs"][m])):
                if os.path.exists(part(n, m, ci)):
                    meta[n]["nrmse"][m].append(json.load(open(part(n, m, ci))))
                else:
                    crashed.append([n, m, ci])
                    meta[n]["nrmse"][m].append([float("nan")] * len(meta[n]["keys"]))
        meta[n]["crashed"] = [c for c in crashed if c[0] == n]
        json.dump(meta[n], open(os.path.join(OUT, f"oracle_{n}.json"), "w"))
    print(f"done in {time.time() - t0:.0f} s; crashed configurations: {crashed}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(*sys.argv[2:5])
    else:
        main()

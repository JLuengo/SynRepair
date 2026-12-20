"""Select settings for the published methods on multivariate calibration inputs. Write
results/ext21u/cal/cal_<name>.json.
Usage: python ext21_cal.py calib <names> [n_jobs] | check [n_jobs] | one <dir> <name> <method> <ci>"""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import ext9_pub as P  # noqa: E402

RES = U.RES
OUT = os.path.join(RES, "ext21u", "cal")
CHECK = os.path.join(RES, "ext21u", "cal_check")
FIT_LEN = 5000
need = U.need


def grid_of(name, data):
    Tc = data["calib"][0]
    tc = U.in_steps(data["t_calib"][0], U.pub_step(name, data))
    D = Tc.shape[1]
    need(D > 1, "multivariate collections only")
    grid = {}
    for m in P.MULTI:
        if m == "LsGreedy":
            grid[m] = [{"S": [1.0] * D, "A": [1.0] * D, "W": 10, "alpha": 0.042}]
        elif m == "EWMA":
            grid[m] = [{"S": [1.0] * D, "A": [1.0] * D, "W": 10, "alpha": a} for a in P.ALPHAS]
        else:
            cl = []
            for lv in P.LEVELS:
                S, A = P.bounds(Tc, tc, lv)
                for W in ([10] if m == "B" else P.WINDOWS):
                    cl.append({"S": S, "A": A, "W": W, "alpha": 0.042, "level": lv})
            grid[m] = cl
    return grid, Tc[:FIT_LEN], ec.spread(Tc)


def part(d, name, m, ci):
    return os.path.join(d, "parts", f"{name}_{m}_{ci}.json")


def one(d, name, m, ci):
    ci = int(ci)
    f = part(d, name, m, ci)
    if os.path.exists(f):
        return
    data = U.load(name)
    grid, fit, s = grid_of(name, data)
    items = U.calib_items(name, data)
    L_ = P._imports()
    sc = []
    for _, _, X, T, t in items:
        Y, st = P.repair(L_, m, X, T, t, grid[m][ci], fit)
        sc.append(np.log(P.scaled_rmse(Y, T, s) + 1e-12) if st == "ok" else np.inf)
    tmp = f"{f}.tmp{os.getpid()}"
    json.dump([name, m, ci, float(np.mean(sc)), len(items)], open(tmp, "w"))
    os.replace(tmp, f)


def _sub(args, timeout):
    cmd = [sys.executable, os.path.abspath(__file__)] + [str(a) for a in args]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, cwd=HERE, env=env)
        return r.returncode, r.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        return -999, "timeout"


def calibrate(d, names, nj):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    D = {n: U.load(n) for n in names}
    G = {n: grid_of(n, D[n]) for n in names}
    size = {n: D[n]["calib"][0][:U.CAL_LEN].size for n in names}
    tasks = [(n, m, ci) for n in names for m, cl in G[n][0].items() for ci in range(len(cl))]
    tasks.sort(key=lambda z: -size[z[0]] * (5 if z[1] in ("SpeedAcc", "LsGreedy", "P", "S", "C") else 1))
    todo = [z for z in tasks if not os.path.exists(part(d, *z))]
    t0 = time.time()

    def work(z):
        rc, err = _sub(["one", d, *z], 6 * 3600)
        if not os.path.exists(part(d, *z)):
            open(part(d, *z).replace(".json", ".crash"), "w").write(f"return code {rc}\n{err}")
    with ThreadPoolExecutor(nj) as ex:
        list(ex.map(work, todo))
    for name in names:
        grid, fit, s = G[name]
        n_items = len(U.calib_items(name, D[name]))
        best, scores, crashed = {}, {}, []
        for m in P.MULTI:
            lst = []
            for ci in range(len(grid[m])):
                p = part(d, name, m, ci)
                v = json.load(open(p))[3] if os.path.exists(p) else float("inf")
                if not os.path.exists(p):
                    crashed.append([m, ci])
                lst.append((ci, v))
            ci, v = min(lst, key=lambda z: z[1])
            if not np.isfinite(v):
                ci = 0
            best[m], scores[m] = grid[m][ci], {"all": lst, "best": v}
        need(any(np.isfinite(scores[m]["best"]) for m in P.SHOT_VARIANTS), f"{name}: no SHoTClean variant runs")
        primary = min(P.SHOT_VARIANTS, key=lambda m: scores[m]["best"])
        best_method = min(P.MULTI, key=lambda m: scores[m]["best"])
        raw = open(U.e10.data_path(name) if name in U.E10 else U.e9.data_path(name, U.EXT1, U.EXT9), "rb").read()
        with open(os.path.join(d, f"cal_{name}.json"), "w") as fh:
            json.dump({"cfg": best, "scores": scores, "primary_shotclean": primary, "best_method": best_method,
                       "fit": fit.tolist(), "families": U.calib_families(D[name]), "n_items": n_items,
                       "spread": s.tolist(), "calib_len": U.CAL_LEN, "time_step": U.pub_step(name, D[name]),
                       "crashed_configs": crashed, "data": hashlib.sha256(raw).hexdigest()}, fh)
        print(f"{name}: calibrated SHoTClean {primary}, best method {best_method}; "
              + ", ".join(f"{m} {scores[m]['best']:.3f}" for m in P.MULTI), flush=True)
    print(f"calibration: {len(todo)} tasks in {time.time() - t0:.0f} s", flush=True)


def check(nj):
    calibrate(CHECK, ["geolife"], nj)
    new = json.load(open(os.path.join(CHECK, "cal_geolife.json")))
    old = json.load(open(os.path.join(RES, "ext9_pub", "cal_geolife.json")))
    lsg = json.load(open(os.path.join(RES, "ext21", "lsg_cal.json")))["geolife"]
    worst = 0.0
    for m in P.MULTI:
        ref = old["scores"][m]["all"] if m != "LsGreedy" else [[0, lsg["LsGreedy"]]]
        for (c1, v1), (c2, v2) in zip(new["scores"][m]["all"], ref):
            need(c1 == c2, "configurations in another order")
            worst = max(worst, abs(v1 - v2))
        if m != "LsGreedy":
            need(new["cfg"][m] == old["cfg"][m], f"{m}: another configuration selected")
    need(new["primary_shotclean"] == old["primary_shotclean"] and new["best_method"] == lsg["best_method"],
         "another calibrated SHoTClean or best method")
    print(f"check geolife: largest score difference {worst:.3g}; same configurations, calibrated SHoTClean "
          f"{new['primary_shotclean']}, best method {new['best_method']}", flush=True)
    need(worst < 1e-9, "scores differ")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(*sys.argv[2:6])
    elif sys.argv[1] == "calib":
        calibrate(OUT, sys.argv[2].split(","), int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif sys.argv[1] == "check":
        check(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    else:
        raise SystemExit(__doc__)

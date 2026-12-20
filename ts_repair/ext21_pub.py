"""Evaluate calibrated published methods on external inputs and merge the scores with cached runs in
results/ext21u/pub.
Usage: python ext21_pub.py verify [names] [n_jobs] | test [names] [n_jobs] | test_low [names] [n_jobs] | collect [names]"""
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import ext9_pub as P9  # noqa: E402

RES = U.RES
OUT = os.path.join(RES, "ext21u", "pub")
PARTS = os.path.join(OUT, "parts")
UNI = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "B", "S", "P"]
MULTI = list(P9.MULTI)
KEEP = ("jena", "ett", "pamap2", "hydraulic")
BLOCK, INFRA = 25, 86
need = U.need
_DATA = {}


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def methods(name):
    return UNI if name in U.UNIV else MULTI


def cal_path(name):
    if name in U.UNIV or name in KEEP:
        return os.path.join(RES, "ext", f"cal_{name}.json")
    if name in U.E10:
        return os.path.join(RES, "ext21u", "cal", f"cal_{name}.json")
    return os.path.join(RES, "ext9_pub", f"cal_{name}.json")


def best_method(name):
    if name in U.E10:
        return json.load(open(cal_path(name)))["best_method"]
    return json.load(open(os.path.join(RES, "ext21", "lsg_cal.json")))[name]["best_method"]


def reuse_path(name):
    if name in U.E10:
        return None
    return os.path.join(RES, "extU", "pub", f"{name}.pkl") if name in U.UNIV else os.path.join(RES, "ext9_pub", f"{name}.pkl")


def reused(name):
    """Return cached method scores for matching inputs and calibration files."""
    p = reuse_path(name)
    if p is None:
        return {}
    obj = pickle.load(open(p, "rb"))
    dig = sha_file(cal_path(name))
    if name in U.UNIV:
        need(obj["manifest"]["cal"] == dig, f"{name}: calibration changed since the earlier run")
    else:
        fr = json.load(open(os.path.join(RES, "ext9_pub", "freeze.json")))
        need(fr["cal"][name] == dig, f"{name}: calibration changed since the earlier run")
    keys = U.expected_keys(name, data_of(name))
    res = {k: v for k, v in obj["results"].items() if k in keys}
    need(all(set(v) == set(methods(name)) for v in res.values()), f"{name}: methods missing in the earlier run")
    return res


def data_of(name):
    if name not in _DATA:
        _DATA[name] = U.load(name)
    return _DATA[name]


def todo(name, kind=""):
    """the inputs of the collection that run here, in the order of ext21_common.inputs (kind "low":
    ext21_common.low_inputs); the list of their keys is written once (parts/<name>[_low]_todo.pkl), so that the block
    numbers of a resumed run are the same"""
    data = data_of(name)
    f = os.path.join(PARTS, f"{name}{'_low' if kind else ''}_todo.pkl")
    lst = U.low_inputs(name, data) if kind else U.inputs(name, data)
    if os.path.exists(f):
        keys = pickle.load(open(f, "rb"))
    else:
        have = set() if kind else set(reused(name))
        keys = [k for k, _, _ in lst if k not in have]
        write_atomic(f, keys)
    items = {k: (T, t) for k, T, t in lst}
    need(all(k in items for k in keys), f"{name}: the list of inputs to run is not that of the protocol")
    return [(k, *items[k]) for k in keys]


class Runner:
    def __init__(self, name):
        self.name, self.data = name, data_of(name)
        cal = json.load(open(cal_path(name)))
        self.cfg = cal["cfg"]
        self.fit = None if cal.get("fit") is None else np.asarray(cal["fit"], float)
        self.st = U.pub_step(name, self.data)
        if name in U.UNIV:
            import extU_pub
            self.P = extU_pub.ext_pub()
            self.L_ = self.P._imports()
        else:
            self.L_ = P9._imports()

    def run(self, key, T, t, only=None):
        X, M = U.make_input(self.name, key[1], key[2], T, key[3], key[4], key[5], self.data["levels"])
        ts = U.in_steps(t, self.st)
        out = {}
        for m in methods(self.name):
            if only is not None and m not in only:
                continue
            t0 = time.time()
            if self.name in U.UNIV:
                try:
                    Y = self.P.run_one(self.L_, m, X, T, ts, self.cfg[m], 1)
                    if Y.shape != X.shape or not np.isfinite(Y).all():
                        raise ValueError(f"output of shape {Y.shape}, finite {bool(np.isfinite(Y).all())}")
                    st = "ok"
                except Exception as e:                 # recorded, never silently dropped
                    Y, st = None, f"error: {type(e).__name__}: {e}"[:300]
            else:
                Y, st = P9.repair(self.L_, m, X, T, ts, self.cfg[m], self.fit)
            r = ec.metrics(Y, X, T, M) if st == "ok" else {}
            r["status"], r["sec"] = st, time.time() - t0
            out[m] = r
        return out


def block_file(name, b, kind=""):
    return os.path.join(PARTS, f"{name}{'_low' if kind else ''}_{b:04d}.pkl")


def cell_file(name, b, i, m, kind=""):
    return os.path.join(PARTS, "cells", f"{name}{'_low' if kind else ''}_{b:04d}_{i:03d}_{m}.pkl")


def write_atomic(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def child(mode, args):
    try:
        name, b = args[0], int(args[1])
        kind = args[2] if mode == "block" and len(args) > 2 else (args[4] if mode == "cell" and len(args) > 4 else "")
        R = Runner(name)
        blk = todo(name, kind)[b * BLOCK:(b + 1) * BLOCK] if mode in ("block", "cell") else None
        if mode == "block":
            write_atomic(block_file(name, b, kind), {k: R.run(k, T, t) for k, T, t in blk})
        elif mode == "cell":
            i, m = int(args[2]), args[3]
            k, T, t = blk[i]
            write_atomic(cell_file(name, b, i, m, kind), R.run(k, T, t, only=[m])[m])
        else:
            keys = sorted(reused(name))
            pick = [keys[len(keys) * j // 4] for j in (1, 2, 3)]
            old = reused(name)
            items = {k: (T, t) for k, T, t in U.inputs(name, data_of(name))}
            bad, n = [], 0
            for k in pick:
                new = R.run(k, *items[k])
                for m in methods(name):
                    a, o = new[m], old[k][m]
                    n += 1
                    same = a["status"] == o["status"] and all(a.get(f) == o.get(f) for f in
                                                              ("sse", "sse_cor", "sse_ok", "dirty_sse", "n_cor", "n_chg", "n_tp", "L"))
                    if not same:
                        bad.append([list(k), m])
            json.dump({"collection": name, "compared": n, "different": bad, "keys": [list(k) for k in pick]},
                      open(os.path.join(OUT, f"verify_{name}.json"), "w"))
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(INFRA)


def _sub(args, timeout):
    cmd = [sys.executable, os.path.abspath(__file__)] + [str(a) for a in args]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, cwd=HERE, env=env)
        return r.returncode, r.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        return -999, "timeout"


COST = {"gaitpdb": 9, "smd": 8, "incart": 7, "electricity": 6, "eeg": 6, "gas": 6, "bidmc": 5, "srrl": 5, "metropt": 5,
        "hydraulic": 5, "jena": 4, "ims": 3}


def part_test(names, nj, kind=""):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(PARTS, "cells"), exist_ok=True)
    work = []
    for n in names:
        nb = (len(todo(n, kind)) + BLOCK - 1) // BLOCK
        work += [(n, b) for b in range(nb) if not os.path.exists(block_file(n, b, kind))]
    work.sort(key=lambda z: -COST.get(z[0], 1))
    t0 = time.time()
    print(f"test{' ' + kind if kind else ''} {','.join(names)}: {len(work)} blocks to run", flush=True)
    done = [0]
    extra = [kind] if kind else []

    def one(z):
        name, b = z
        rc, err = _sub(["block", name, b] + extra, 12 * 3600)
        need(rc != INFRA, f"block {name} {b} failed outside the methods: {err}")
        if not os.path.exists(block_file(name, b, kind)):          # native crash or timeout: one process per cell
            blk = todo(name, kind)[b * BLOCK:(b + 1) * BLOCK]
            res = {}
            for i, (key, T, t) in enumerate(blk):
                out = {}
                for m in methods(name):
                    f = cell_file(name, b, i, m, kind)
                    rc2, err2 = (0, "") if os.path.exists(f) else _sub(["cell", name, b, i, m] + extra, 6 * 3600)
                    need(rc2 != INFRA, f"cell {name} {b} {i} {m} failed outside the method: {err2}")
                    out[m] = pickle.load(open(f, "rb")) if os.path.exists(f) else {"status": f"crash: rc {rc2}: {err2[-200:]}"}
                res[key] = out
            write_atomic(block_file(name, b, kind), res)
            print(f"block {name} {kind} {b}: per-cell fallback", flush=True)
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"{done[0]}/{len(work)} blocks in {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(nj) as ex:
        list(ex.map(one, work))
    print(f"test{' ' + kind if kind else ''} done: {len(work)} blocks in {time.time() - t0:.0f} s", flush=True)


def part_verify(names, nj):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(OUT, exist_ok=True)
    names = [n for n in names if n not in U.E10]
    with ThreadPoolExecutor(nj) as ex:
        rcs = list(ex.map(lambda n: _sub(["verify1", n, 0], 6 * 3600), names))
    for n, (rc, err) in zip(names, rcs):
        f = os.path.join(OUT, f"verify_{n}.json")
        need(os.path.exists(f), f"verify {n} failed: {err}")
        v = json.load(open(f))
        print(f"verify {n}: {v['compared']} method results compared, {len(v['different'])} different", flush=True)
        need(not v["different"], f"{n}: reused results differ")


def part_collect(names):
    for name in names:
        data = data_of(name)
        old = reused(name)
        res = dict(old)
        nb = (len(todo(name)) + BLOCK - 1) // BLOCK
        for b in range(nb):
            need(os.path.exists(block_file(name, b)), f"{name}: block {b} missing")
            res.update(pickle.load(open(block_file(name, b), "rb")))
        need(set(res) == U.expected_keys(name, data), f"{name}: inputs missing or extra")
        need(all(set(v) == set(methods(name)) for v in res.values()), f"{name}: methods missing")
        fails = {m: sum(v[m]["status"] != "ok" for v in res.values()) for m in methods(name)}
        cal = json.load(open(cal_path(name)))
        ver = os.path.join(OUT, f"verify_{name}.json")
        man = {"collection": name, "methods": methods(name), "cal": cal_path(name), "cal_sha": sha_file(cal_path(name)),
               "primary_shotclean": cal["primary_shotclean"], "best_method": best_method(name),
               "n_inputs": len(res), "n_reused": len(old), "reused_from": reuse_path(name),
               "verify": json.load(open(ver)) if os.path.exists(ver) else None, "failures": fails}
        write_atomic(os.path.join(OUT, f"{name}.pkl"), {"manifest": man, "results": res})
        print(f"{name}: {len(res)} inputs ({len(old)} reused); calibrated SHoTClean {man['primary_shotclean']}, "
              f"best {man['best_method']}; failures {fails}", flush=True)
        low = {}
        nb = (len(todo(name, "low")) + BLOCK - 1) // BLOCK
        for b in range(nb):
            need(os.path.exists(block_file(name, b, "low")), f"{name}: low-rate block {b} missing")
            low.update(pickle.load(open(block_file(name, b, "low"), "rb")))
        need(set(low) == {k for k, _, _ in U.low_inputs(name, data)}, f"{name}: low-rate inputs missing or extra")
        need(all(set(v) == set(methods(name)) for v in low.values()), f"{name}: methods missing (low rates)")
        write_atomic(os.path.join(OUT, f"low_{name}.pkl"), {"manifest": {**man, "n_inputs": len(low), "n_reused": 0,
                                                                         "reused_from": None, "verify": None,
                                                                         "failures": {m: sum(v[m]["status"] != "ok" for v in low.values()) for m in methods(name)}},
                                                            "results": low})


def main():
    mode = sys.argv[1]
    if mode in ("block", "cell", "verify1"):
        child(mode, sys.argv[2:])
        return
    names = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else U.NAMES
    nj = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    if mode == "verify":
        part_verify(names, nj)
    elif mode == "test":
        part_test(names, nj)
    elif mode == "test_low":
        part_test(names, nj, "low")
    elif mode == "collect":
        part_collect(names)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

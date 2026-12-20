"""Evaluate calibrated methods on univariate inputs and collect scores in results/extU/pub.
Usage: python extU_pub.py test [names] [n_jobs] | collect"""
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
import ext9_common as e9  # noqa: E402

EXT1, EXT9, RES = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data"), os.path.join(HERE, "results")
SHOT = os.path.join(HERE, "ext_shotclean")
OUT = os.path.join(RES, "extU", "pub")
PARTS = os.path.join(OUT, "parts")
NAMES = ["saugeen", "silso", "births", "pedestrian", "metro"]
UNI = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "B", "S", "P"]
BLOCK = 50
INFRA = 86
SRC = ("extU_pub.py", "ext_pub.py", "ext_common.py", "ext9_common.py", "icl_eval_loaders.py")


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def ext_pub():
    """ext_pub.py imported for its functions (it reads its settings from the command line at import)"""
    argv = sys.argv
    sys.argv = [os.path.join(HERE, "ext_pub.py"), EXT1, RES, SHOT, "import", "cal"]
    try:
        import ext_pub as P
    finally:
        sys.argv = argv
    need(P.UNI == UNI, "ext_pub.UNI changed")
    return P


def cal_path(name):
    return os.path.join(RES, "ext", f"cal_{name}.json")


def blocks_of(name, data):
    items = e9.inputs(name, data)
    return [items[i:i + BLOCK] for i in range(0, len(items), BLOCK)]


def block_file(name, b):
    return os.path.join(PARTS, f"{name}_{b:04d}.pkl")


def cell_file(name, b, i, m):
    return os.path.join(PARTS, "cells", f"{name}_{b:04d}_{i:03d}_{m}.pkl")


def write_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def run_input(P, L_, name, key, T, t, cfg, only=None):
    X, M = e9.make_input(name, key[1], key[2], T, key[3], key[4], key[5], None)
    need(X.shape[1] == 1, f"{name}: not univariate")
    out = {}
    for m in UNI:
        if only is not None and m not in only:
            continue
        t0 = time.time()
        try:
            Y = P.run_one(L_, m, X, T, t, cfg[m], 1)
            if Y.shape != X.shape or not np.isfinite(Y).all():
                raise ValueError(f"output of shape {Y.shape}, finite {bool(np.isfinite(Y).all())}")
            r = ec.metrics(Y, X, T, M)
            r["status"] = "ok"
        except Exception as e:                 # recorded, never silently dropped
            r = {"status": f"error: {type(e).__name__}: {e}"[:300]}
        r["sec"] = time.time() - t0
        out[m] = r
    return out


def child(mode, args):
    try:
        name, b = args[0], int(args[1])
        data = e9.load(name, EXT1, EXT9)
        blk = blocks_of(name, data)[b]
        cfg = json.load(open(cal_path(name)))["cfg"]
        P = ext_pub()
        L_ = P._imports()
        if mode == "block":
            write_atomic(block_file(name, b), {key: run_input(P, L_, name, key, T, t, cfg) for key, T, t in blk})
        else:
            i, m = int(args[2]), args[3]
            key, T, t = blk[i]
            write_atomic(cell_file(name, b, i, m), run_input(P, L_, name, key, T, t, cfg, only=[m])[m])
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(INFRA)


def _sub(args, timeout):
    cmd = [sys.executable, os.path.abspath(__file__)] + [str(a) for a in args]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, cwd=HERE)
        return r.returncode, r.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        return -999, "timeout"


def part_test(names, nj):
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(PARTS, "cells"), exist_ok=True)
    work = [(n, b) for n in names for b in range(len(blocks_of(n, e9.load(n, EXT1, EXT9))))
            if not os.path.exists(block_file(n, b))]
    t0 = time.time()

    def one(z):
        name, b = z
        rc, err = _sub(["block", name, b], 8 * 3600)
        need(rc != INFRA, f"block {name} {b} failed outside the methods: {err}")
        if os.path.exists(block_file(name, b)):
            return 0
        blk = blocks_of(name, e9.load(name, EXT1, EXT9))[b]     # native crash or timeout: one process per cell
        res = {}
        for i, (key, T, t) in enumerate(blk):
            out = {}
            for m in UNI:
                f = cell_file(name, b, i, m)
                rc2, err2 = (0, "") if os.path.exists(f) else _sub(["cell", name, b, i, m], 4 * 3600)
                need(rc2 != INFRA, f"cell {name} {b} {i} {m} failed outside the method: {err2}")
                out[m] = pickle.load(open(f, "rb")) if os.path.exists(f) else {"status": f"crash: rc {rc2}: {err2[-200:]}"}
            res[key] = out
        write_atomic(block_file(name, b), res)
        return 1
    with ThreadPoolExecutor(nj) as ex:
        nfb = sum(ex.map(one, sorted(work, key=lambda z: z[0] != "pedestrian")))
    print(f"test {names}: {len(work)} blocks, {nfb} with the per-cell fallback, {time.time() - t0:.0f} s", flush=True)


def part_collect():
    src = {f: sha_file(os.path.join(HERE, f)) for f in SRC}
    for name in NAMES:
        digs, data = e9.load_raw(name, EXT1, EXT9)
        res = {}
        for b in range(len(blocks_of(name, data))):
            need(os.path.exists(block_file(name, b)), f"{name}: block {b} missing")
            res.update(pickle.load(open(block_file(name, b), "rb")))
        need(set(res) == e9.expected_keys(name, data), f"{name}: inputs missing or extra")
        need(all(set(v) == set(UNI) for v in res.values()), f"{name}: methods missing")
        fails = {m: sum(v[m]["status"] != "ok" for v in res.values()) for m in UNI}
        cal = json.load(open(cal_path(name)))
        man = {"collection": name, "src": src, "data": digs, "cal": sha_file(cal_path(name)),
               "primary_shotclean": cal["primary_shotclean"], "n_inputs": len(res), "failures": fails}
        path = os.path.join(OUT, f"{name}.pkl")
        need(not os.path.exists(path), f"{path} exists")
        write_atomic(path, {"manifest": man, "results": res})
        print(f"{name}: {len(res)} inputs collected; failures {fails}", flush=True)


def main():
    mode = sys.argv[1]
    if mode in ("block", "cell"):
        child(mode, sys.argv[2:])
    elif mode == "test":
        names = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "all" else NAMES
        part_test(names, int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif mode == "collect":
        part_collect()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

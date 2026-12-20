"""Calibrate and evaluate published methods on multivariate episodes. Write settings, a manifest and scores
under results/ext9_pub.
Usage: python ext9_pub.py calib [names] [n_jobs] | freeze | test [names] [n_jobs] | collect | smoke <name>"""
import glob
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

OLD, NEW, RES = (os.path.join(HERE, d) for d in ("ext_data", "ext9_data", "results"))
SHOT = os.path.join(HERE, "ext_shotclean")
OUT = os.path.join(RES, "ext9_pub")
PARTS, CALP = os.path.join(OUT, "parts"), os.path.join(OUT, "cal_parts")
DECISION, E9FREEZE = os.path.join(RES, "ext9", "decision.json"), os.path.join(RES, "ext9", "freeze.json")
KEEP_CAL = ("jena", "ett", "pamap2", "hydraulic")
RECAL = ("geolife", "eeg", "gas", "electricity", "metropt")
MULTI = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "P", "B", "S", "C"]
SHOT_VARIANTS = ("B", "S", "P", "C")
LEVELS, WINDOWS, ALPHAS = [0.95, 0.99, 1.0], [5, 10, 20], [0.042, 0.1, 0.2, 0.4]
CAL_LEN, FIT_LEN, BLOCK = 2000, 5000, 50
SRC = ("ext9_pub.py", "ext9_pub_tests.py", "ext9_common.py", "ext_common.py", "icl_eval_loaders.py", "rcommon.py")
need = e9.need


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(p):
    return sha(open(p, "rb").read())


def shot_files():
    """the authors' Python files (root, baselines, tools), relative to ext_shotclean"""
    fs = []
    for sub in ("", "baselines", "tools"):
        fs += [os.path.relpath(p, SHOT).replace(os.sep, "/") for p in glob.glob(os.path.join(SHOT, sub, "*.py"))]
    return sorted(fs)


def src_digests():
    d = {f: sha_file(os.path.join(HERE, f)) for f in SRC}
    d.update({f"shot/{f}": sha_file(os.path.join(SHOT, f)) for f in shot_files()})
    return d


def cal_path(name):
    return os.path.join(RES, "ext", f"cal_{name}.json") if name in KEEP_CAL else os.path.join(OUT, f"cal_{name}.json")


def write_atomic(path, obj, exclusive=False):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    if exclusive:
        need(not os.path.exists(path), f"{path} exists")
    os.replace(tmp, path)


# ---- the authors' methods, as ext_pub.py ------------------------------------------------------------------------
def _imports():
    os.chdir(SHOT)
    if SHOT not in sys.path:
        sys.path.insert(0, SHOT)
    import warnings
    warnings.filterwarnings("ignore")
    from tools.entity import TimePoint, TimeSeries
    from baselines.SCREEN import SCREEN
    from baselines.SpeedAcc import SpeedAcc
    from baselines.MTCSC import MTCSC
    from baselines.LsGreedy import LsGreedy
    from baselines.EWMA import EWMA
    from SHoTClean_P1 import SHoTClean_P1
    from SHoTClean_B import SHoTClean_B
    from SHoTClean_S import SHoTClean_S
    from SHoTClean_C import SHoTClean_C
    return locals()


def series(L_, X, T, t, ch=None):
    ts = L_["TimeSeries"]()
    TP = L_["TimePoint"]
    for i in range(len(X)):
        if ch is None:
            ts.add_point(TP(float(t[i]), X[i].copy(), T[i].copy()))
        else:
            ts.add_point(TP(float(t[i]), float(X[i, ch]), float(T[i, ch])))
    return ts


def values(ts, D):
    return np.array([np.atleast_1d(np.asarray(p.get_value(), float))[:D] for p in ts.get_timeseries()])


_CFIT = {}


def cal_C(cls, fit, cache=True):
    """SHoTClean-C whose causal graph and regressions are fitted with the authors' procedure (PCMCI / ParCorr, tau_max
    p_max = 2, pc_alpha 0.05, BH q < 0.1, lag-0 parents, linear regressions) on clean calibration values (ext_pub.cal_C);
    the fit is computed once per process and fit array (cache=False: every time, as ext_pub.py)"""
    g = cls._fit_causal_models.__globals__
    vals = np.asarray(fit, float)
    key = sha(vals.tobytes() + str(vals.shape).encode())

    class Cal(cls):
        def _fit_causal_models(self):
            if not cache or (key, self.p_max) not in _CFIT:
                k = vals.shape[1]
                pcmci = g["PCMCI"](dataframe=g["TgmDataFrame"](data=vals), cond_ind_test=g["ParCorr"](), verbosity=0)
                res = pcmci.run_pcmci(tau_max=self.p_max, pc_alpha=0.05)
                signif = pcmci.get_corrected_pvalues(p_matrix=res["p_matrix"], fdr_method="fdr_bh") < 0.1
                models = {}
                for target in range(k):
                    parents = [src for src in range(k) if signif[src, target, 0]]
                    if parents:
                        models[target] = (parents, g["LinearRegression"]().fit(vals[1:, parents], vals[1:, target]))
                W, b = np.zeros((k, k)), np.zeros(k)
                for dim, (parents, reg) in models.items():
                    W[dim, parents] = reg.coef_
                    b[dim] = reg.intercept_
                if not cache:
                    self.causal_models, self.W, self.b = models, W, b
                    return
                _CFIT[(key, self.p_max)] = (models, W, b)
            models, W, b = _CFIT[(key, self.p_max)]
            self.causal_models, self.W, self.b = models, W.copy(), b.copy()
    return Cal


def run_one(L_, m, X, T, t, cfg, D, fit=None, cache=True):
    """-> repaired array (L x D); as ext_pub.run_one for D > 1"""
    S, A, W, al = np.asarray(cfg["S"], float), np.asarray(cfg["A"], float), int(cfg["W"]), float(cfg["alpha"])
    if m in ("MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "P"):
        cols = []
        for c in range(D):
            ts = series(L_, X, T, t, c)
            s = float(S[c])
            if m == "MTCSC":
                r = L_["MTCSC"](ts, s, -s, W).mainScreen()
            elif m == "SCREEN":
                r = L_["SCREEN"](ts, s, -s, W).main_screen()
            elif m == "SpeedAcc":
                r = L_["SpeedAcc"](ts, W, s, -s, float(A[c]), -float(A[c])).main_sli_up()
            elif m == "EWMA":
                r = L_["EWMA"](ts, al).main_exp()
            elif m == "LsGreedy":
                r = L_["LsGreedy"](ts).repair()
            else:
                r = L_["SHoTClean_P1"](ts, s, -s, W, is_soft=True).mainScreen()
            cols.append(values(r, 1)[:, 0])
        return np.column_stack(cols)
    ts = series(L_, X, T, t)
    if m == "B":
        r = L_["SHoTClean_B"](ts, S, -S, is_soft=True).clean()
    elif m == "S":
        r = L_["SHoTClean_S"](ts, S, -S, W, is_soft=True).mainScreen()
    else:
        need(fit is not None, "C-Soft needs its calibration fit")
        r = cal_C(L_["SHoTClean_C"], fit, cache)(ts, S, -S, W, is_soft=True).mainScreen()
    return values(r, D)


def bounds(Xref, t, level):
    dt = np.diff(t)
    dt = np.where(dt > 0, dt, 1.0)
    v = np.abs(np.diff(Xref, axis=0)) / dt[:, None]
    a = np.abs(np.diff(Xref, 2, axis=0)) / (dt[1:, None] ** 2)
    S = np.quantile(v, level, axis=0)
    A = np.quantile(a, level, axis=0)
    S = np.where(S > 0, S, np.where(v.max(0) > 0, v.max(0), 1e-9))
    A = np.where(A > 0, A, np.where(a.max(0) > 0, a.max(0), 1e-9))
    return S.tolist(), A.tolist()


def repair(L_, m, X, T, t, cfg, fit):
    """-> (repaired array, status); a failure or an output that is not a finite L x D array has no repair"""
    try:
        Y = run_one(L_, m, X, T, t, cfg, X.shape[1], fit if m == "C" else None)
    except Exception as e:                     # recorded, never silently dropped
        return None, f"error: {type(e).__name__}: {e}"[:300]
    if Y.shape != X.shape or not np.isfinite(Y).all():
        return None, f"error: output of shape {Y.shape}, finite {bool(np.isfinite(Y).all())}"
    return Y, "ok"


# ---- subprocesses ------------------------------------------------------------------------------------------------
def _sub(args, timeout):
    """one task of this script in its own process (a crash in compiled code loses only that task)"""
    cmd = [sys.executable, os.path.abspath(__file__)] + [str(a) for a in args]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, cwd=HERE)
        return r.returncode, r.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        return -999, "timeout"


def _pool(fn, items, nj):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(nj) as ex:
        return list(ex.map(fn, items))


# ---- calibration -------------------------------------------------------------------------------------------------
def scaled_rmse(Y, T, s):
    return float(np.sqrt(np.mean(((Y - T) / s) ** 2)))


def time_step(name, data):
    """Return the median calibration interval or None for timestamps already in steps."""
    st = float(np.median(np.diff(data["t_calib"][0])))
    need(st > 0, f"{name}: non-increasing time stamps")
    if name in e9.OLD_MV:
        need(abs(st - 1.0) < 1e-4, f"{name}: time not in steps")
        return None
    return st


def in_steps(t, st):
    """time stamps in steps of the collection, from 0, rounded to 1e-6 (exact integers for regular sampling)"""
    t = np.asarray(t, float)
    return t if st is None else np.round((t - t[0]) / st, 6)


def calib_grid(name, data):
    Tc, tc = data["calib"][0], in_steps(data["t_calib"][0], time_step(name, data))
    D = Tc.shape[1]
    need(D > 1, "multivariate collections only")
    grid = {}
    for m in MULTI:
        if m == "LsGreedy":
            grid[m] = [{"S": [1.0] * D, "A": [1.0] * D, "W": 10, "alpha": 0.042}]
        elif m == "EWMA":
            grid[m] = [{"S": [1.0] * D, "A": [1.0] * D, "W": 10, "alpha": a} for a in ALPHAS]
        else:
            cl = []
            for lv in LEVELS:
                S, A = bounds(Tc, tc, lv)
                for W in ([10] if m == "B" else WINDOWS):
                    cl.append({"S": S, "A": A, "W": W, "alpha": 0.042, "level": lv})
            grid[m] = cl
    return grid, Tc[:FIT_LEN], ec.spread(Tc), ec.families(data["test"])


def calib_items(name, data):
    Tc, tc = data["calib"][0][:CAL_LEN], in_steps(data["t_calib"][0], time_step(name, data))[:CAL_LEN]
    items = []
    for fam in ec.families(data["test"]):
        for r in (0.05, 0.25):
            X, _ = e9.make_input(name, "calib", 0, Tc, fam, r, 1, data["levels"])
            items.append((X, Tc, tc))
    return items


def cal_part(name, m, ci):
    return os.path.join(CALP, f"{name}_{m}_{ci}.json")


def task_calib(name, m, ci):
    """one (collection, method, configuration): mean log channel-scaled RMSE over the calibration items"""
    f = cal_part(name, m, ci)
    if os.path.exists(f):
        return
    data = e9.load(name, OLD, NEW)
    grid, fit, s, _ = calib_grid(name, data)
    L_ = _imports()
    sc = []
    for X, T, t in calib_items(name, data):
        Y, st = repair(L_, m, X, T, t, grid[m][ci], fit)
        sc.append(np.log(scaled_rmse(Y, T, s) + 1e-12) if st == "ok" else np.inf)
    tmp = f"{f}.tmp{os.getpid()}"
    json.dump([name, m, ci, float(np.mean(sc))], open(tmp, "w"))
    os.replace(tmp, f)


def calib_all(names, nj):
    for n in names:
        need(n in RECAL, f"{n}: keeps the calibration of the first external run")
        need(not os.path.exists(cal_path(n)), f"cal_{n}.json exists")
    os.makedirs(CALP, exist_ok=True)
    D = {n: e9.load(n, OLD, NEW) for n in names}
    G = {n: calib_grid(n, D[n]) for n in names}
    size = {n: D[n]["calib"][0][:CAL_LEN].size for n in names}
    tasks = [(n, m, ci) for n in names for m, cl in G[n][0].items() if m != "LsGreedy" for ci in range(len(cl))]
    tasks.sort(key=lambda z: -size[z[0]] * (5 if z[1] in ("SpeedAcc", "P", "S", "C") else 1))
    todo = [z for z in tasks if not os.path.exists(cal_part(*z))]
    t0 = time.time()

    def work(z):
        rc, err = _sub(["one", *z], 4 * 3600)
        if not os.path.exists(cal_part(*z)):
            open(cal_part(*z).replace(".json", ".crash"), "w").write(f"return code {rc}\n{err}")
    _pool(work, todo, nj)
    for name in names:
        grid, fit, s, fams = G[name]
        res = {}
        for m in grid:
            if m == "LsGreedy":
                continue
            res[m] = []
            for ci in range(len(grid[m])):
                p = cal_part(name, m, ci)
                res[m].append((ci, json.load(open(p))[3] if os.path.exists(p) else float("inf")))
        best, scores = {"LsGreedy": grid["LsGreedy"][0]}, {}
        for m, lst in res.items():
            ci, v = min(lst, key=lambda z: z[1])
            need(np.isfinite(v), f"{name} {m}: no configuration ran on every calibration input")
            best[m], scores[m] = grid[m][ci], {"all": lst, "best": v}
        primary = min(SHOT_VARIANTS, key=lambda m: scores[m]["best"])
        with open(cal_path(name), "x") as fh:
            json.dump({"cfg": best, "scores": scores, "primary_shotclean": primary, "fit": fit.tolist(),
                       "families": fams, "spread": s.tolist(), "calib_len": CAL_LEN,
                       "time_step": time_step(name, D[name]),
                       "crashed_configs": [[m, ci] for m, lst in res.items() for ci, v in lst if not np.isfinite(v)],
                       "data": e9.load_raw(name, OLD, NEW)[0], "source": src_digests()["ext9_pub.py"]}, fh)
        print(f"{name}: calibrated; calibrated SHoTClean {primary}; "
              + ", ".join(f"{m} {scores[m]['best']:.3f}" for m in scores), flush=True)
    print(f"calibration: {len(todo)} tasks in {time.time() - t0:.0f} s", flush=True)


# ---- freeze, test, collect ---------------------------------------------------------------------------------------
def frozen_state(names):
    data = {}
    for n in names:
        for k, p in e9.data_files(n, OLD, NEW).items():
            data[k] = sha_file(p)
    return {"src": src_digests(), "data": data, "cal": {n: sha_file(cal_path(n)) for n in names}}


def check_cal(name, cal, D):
    need(set(cal["cfg"]) == set(MULTI) and cal["primary_shotclean"] in SHOT_VARIANTS, f"{name}: calibration incomplete")
    need(np.asarray(cal["fit"], float).shape[1] == D, f"{name}: C-Soft fit of another width")
    for m, c in cal["cfg"].items():
        need(len(c["S"]) == D and len(c["A"]) == D, f"{name} {m}: bounds of another width")


def part_freeze():
    f = os.path.join(OUT, "freeze.json")
    need(os.path.exists(DECISION), "the decision of the primary is not written yet")
    need(not os.path.exists(f), "the freeze exists")
    e9raw, draw = open(E9FREEZE, "rb").read(), open(DECISION, "rb").read()
    e9f, dec = json.loads(e9raw), json.loads(draw)
    names = e9f["collections"]
    need(dec["freeze_sha256"] == sha(e9raw) and dec["collections"] == names, "the decision is not that of the E9 freeze")
    st = frozen_state(names)
    need(all(e9f["data"][k] == v for k, v in st["data"].items()), "data differ from the E9 freeze")
    for n in names:
        data = e9.load(n, OLD, NEW)
        check_cal(n, json.load(open(cal_path(n))), data["test"][0].shape[1])
        time_step(n, data)
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "collections": names, **st,
           "decision": sha(draw), "e9_freeze": sha(e9raw)}
    with open(f, "x") as fh:
        json.dump(rec, fh, indent=1)
    print("freeze written:", len(rec["src"]), "source files,", len(rec["data"]), "data files,", len(names), "calibrations")


def check_freeze():
    raw = open(os.path.join(OUT, "freeze.json"), "rb").read()
    fr = json.loads(raw)
    need(frozen_state(fr["collections"]) == {k: fr[k] for k in ("src", "data", "cal")}, "changed since the freeze")
    need(sha_file(DECISION) == fr["decision"] and sha_file(E9FREEZE) == fr["e9_freeze"], "decision or E9 freeze changed")
    return fr, sha(raw)


INFRA = 86                                     # exit code of a child that failed outside the methods


def load_part(path, fdig):
    """a block or cell file, written under the freeze fdig"""
    obj = pickle.load(open(path, "rb"))
    need(obj.get("freeze") == fdig, f"{path}: written under another freeze")
    return obj["results"]


def blocks_of(name, data):
    items = e9.inputs(name, data)
    return [items[i:i + BLOCK] for i in range(0, len(items), BLOCK)]


def block_file(name, b):
    return os.path.join(PARTS, f"{name}_{b:04d}.pkl")


def cell_file(name, b, i, m):
    return os.path.join(PARTS, "cells", f"{name}_{b:04d}_{i:03d}_{m}.pkl")


def run_input(L_, name, key, T, t, cal, levels, st, only=None):
    X, M = e9.make_input(name, key[1], key[2], T, key[3], key[4], key[5], levels)
    t = in_steps(t, st)
    fit = np.asarray(cal["fit"], float)
    out = {}
    for m in MULTI:
        if only is not None and m not in only:
            continue
        t0 = time.time()
        Y, st = repair(L_, m, X, T, t, cal["cfg"][m], fit)
        r = ec.metrics(Y, X, T, M) if st == "ok" else {}
        r["status"], r["sec"] = st, time.time() - t0
        out[m] = r
    return out


def child(mode, args):
    """a block (or one input and method) in its own process; a method's own exception is recorded by repair(), any
    other Python exception (freeze, data, imports, files) exits with INFRA so that the driver stops"""
    try:
        _, fdig = check_freeze()
        name, b = args[0], int(args[1])
        data = e9.load(name, OLD, NEW)
        blk = blocks_of(name, data)[b]
        cal = json.load(open(cal_path(name)))
        st = time_step(name, data)
        L_ = _imports()
        if mode == "block":
            res = {key: run_input(L_, name, key, T, t, cal, data["levels"], st) for key, T, t in blk}
            write_atomic(block_file(name, b), {"freeze": fdig, "results": res})
        else:
            i, m = int(args[2]), args[3]
            key, T, t = blk[i]
            res = run_input(L_, name, key, T, t, cal, data["levels"], st, only=[m])[m]
            write_atomic(cell_file(name, b, i, m), {"freeze": fdig, "results": res})
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(INFRA)


def part_test(names, nj):
    fr, fdig = check_freeze()
    names = names or fr["collections"]
    need(set(names) <= set(fr["collections"]), "collections outside the freeze")
    os.makedirs(os.path.join(PARTS, "cells"), exist_ok=True)
    work_items = []
    for n in names:
        nb = len(blocks_of(n, e9.load(n, OLD, NEW)))
        for b in range(nb):
            if os.path.exists(block_file(n, b)):
                load_part(block_file(n, b), fdig)
            else:
                work_items.append((n, b))
    t0 = time.time()

    def work(z):
        name, b = z
        rc, err = _sub(["block", name, b], 8 * 3600)
        need(rc != INFRA, f"block {name} {b} failed outside the methods: {err}")
        if os.path.exists(block_file(name, b)):
            return 0
        blk = blocks_of(name, e9.load(name, OLD, NEW))[b]      # native crash or timeout: one process per input and method
        res = {}
        for i, (key, T, t) in enumerate(blk):
            out = {}
            for m in MULTI:
                f = cell_file(name, b, i, m)
                rc2, err2 = (0, "") if os.path.exists(f) else _sub(["cell", name, b, i, m], 4 * 3600)
                need(rc2 != INFRA, f"cell {name} {b} {i} {m} failed outside the method: {err2}")
                out[m] = load_part(f, fdig) if os.path.exists(f) else {"status": f"crash: rc {rc2}: {err2[-200:]}"}
            res[key] = out
        write_atomic(block_file(name, b), {"freeze": fdig, "results": res})
        return 1
    n_fb = sum(_pool(work, work_items, nj))
    print(f"test {names}: {len(work_items)} blocks run, {n_fb} with the per-cell fallback, {time.time() - t0:.0f} s",
          flush=True)


def part_collect():
    fr, fdig = check_freeze()
    for name in fr["collections"]:
        f = os.path.join(OUT, f"{name}.pkl")
        if os.path.exists(f):
            continue
        data = e9.load(name, OLD, NEW)
        nb = len(blocks_of(name, data))
        res = {}
        for b in range(nb):
            need(os.path.exists(block_file(name, b)), f"{name}: block {b} missing")
            res.update(load_part(block_file(name, b), fdig))
        need(set(res) == e9.expected_keys(name, data), f"{name}: inputs missing or extra")
        need(all(set(v) == set(MULTI) for v in res.values()), f"{name}: methods missing")
        fails = {m: sum(v[m]["status"] != "ok" for v in res.values()) for m in MULTI}
        cal = json.load(open(cal_path(name)))
        write_atomic(f, {"manifest": {"freeze": fdig, "collection": name, "cal": fr["cal"][name],
                                      "primary_shotclean": cal["primary_shotclean"], "src": fr["src"],
                                      "data": {k: fr["data"][k] for k in e9.data_files(name, OLD, NEW)},
                                      "n_inputs": len(res), "failures": fails},
                         "results": res}, exclusive=True)
        print(f"{name}: {len(res)} inputs collected; failures {fails}", flush=True)


def smoke(name):
    data = e9.load(name, OLD, NEW)
    grid, fit, s, fams = calib_grid(name, data)
    X, T, t = calib_items(name, data)[0]
    L_ = _imports()
    for m in MULTI:
        t0 = time.time()
        Y, st = repair(L_, m, X, T, t, grid[m][0], fit)
        print(f"{name} D={X.shape[1]} L={len(X)} {m}: {time.time() - t0:.1f} s {st}", flush=True)
    print(f"{name}: time step {time_step(name, data)}; first time stamps in steps {t[:4].tolist()}", flush=True)
    c = grid["C"][0]
    t0 = time.time()
    a = run_one(L_, "C", X, T, t, c, X.shape[1], fit, cache=False)
    t1 = time.time()
    b = run_one(L_, "C", X, T, t, c, X.shape[1], fit, cache=True)
    t2 = time.time()
    b2 = run_one(L_, "C", X, T, t, c, X.shape[1], fit, cache=True)
    print(f"{name} C-Soft fresh fit {t1 - t0:.1f} s, cached (first) {t2 - t1:.1f} s, cached (again) "
          f"{time.time() - t2:.1f} s; identical outputs: {bool(np.array_equal(a, b) and np.array_equal(a, b2))}", flush=True)


def main():
    mode, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    os.makedirs(OUT, exist_ok=True)
    if mode == "calib":
        calib_all(args[0].split(",") if args else list(RECAL), int(args[1]) if len(args) > 1 else 12)
    elif mode == "one":
        task_calib(args[0], args[1], int(args[2]))
    elif mode == "freeze":
        part_freeze()
    elif mode == "test":
        part_test(args[0].split(",") if args else None, int(args[1]) if len(args) > 1 else 12)
    elif mode in ("block", "cell"):
        child(mode, args)
    elif mode == "collect":
        part_collect()
    elif mode == "smoke":
        smoke(args[0])
    else:
        raise RuntimeError("usage: ext9_pub.py calib [names] [n_jobs] | freeze | test [names] [n_jobs] | collect | "
                           "smoke <name>")


if __name__ == "__main__":
    main()

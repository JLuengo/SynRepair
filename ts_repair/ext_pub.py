"""Profile, calibrate or test the published methods on prepared episodes. Save calibration files and test
blocks under <results_dir>/ext.
Usage: python ext_pub.py <ext_data_dir> <results_dir> <shotclean_root> <profile|calib|test> <rule|cal> [collections] [tiers] [n_jobs]"""
import json
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402

ROOT, RES, SHOT, MODE, SETTING = sys.argv[1:6]
EXTRA = sys.argv[6:]
if MODE in ("calib", "test", "profile"):
    COLLS = EXTRA[0].split(",") if len(EXTRA) > 0 else ec.COLLS
    TIERS = [int(x) for x in EXTRA[1].split(",")] if len(EXTRA) > 1 else [1, 2]
    NJ = int(EXTRA[2]) if len(EXTRA) > 2 else 12
else:                                  # one / block / cell: a single task run in its own process
    COLLS, TIERS, NJ = [], [1, 2], 1
UNI = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "B", "S", "P"]
MULTI = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "P", "B", "S", "C"]
LEVELS = [0.95, 0.99, 1.0]
WINDOWS = [5, 10, 20]
CAL_LEN = 2000                     # calibration inputs use the first 2,000 steps of the calibration part
SEEDS = {("cal", 1): 5, ("cal", 2): 3, ("rule", 1): 5}
ALPHAS = [0.042, 0.1, 0.2, 0.4]
BLOCK = 50
OUT = os.path.join(RES, "ext")
PARTS = os.path.join(OUT, "pub_parts")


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
    from SHoTClean_B1 import SHoTClean_B1
    from SHoTClean_S1 import SHoTClean_S1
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


def cal_C(cls, fit):
    """SHoTClean-C whose causal graph and regressions are fitted, with the authors' own procedure (PCMCI / ParCorr,
    tau_max 2, pc_alpha 0.05, BH q < 0.1, lag-0 parents, linear regressions), on clean calibration values instead of
    the first 1 % of the test series"""
    g = cls._fit_causal_models.__globals__
    values = np.asarray(fit, float)

    class Cal(cls):
        def _fit_causal_models(self):
            k = values.shape[1]
            pcmci = g["PCMCI"](dataframe=g["TgmDataFrame"](data=values), cond_ind_test=g["ParCorr"](), verbosity=0)
            res = pcmci.run_pcmci(tau_max=self.p_max, pc_alpha=0.05)
            signif = pcmci.get_corrected_pvalues(p_matrix=res["p_matrix"], fdr_method="fdr_bh") < 0.1
            models = {}
            for target in range(k):
                parents = [src for src in range(k) if signif[src, target, 0]]
                if parents:
                    models[target] = (parents, g["LinearRegression"]().fit(values[1:, parents], values[1:, target]))
            self.causal_models = models
            self.W = np.zeros((k, k))
            self.b = np.zeros(k)
            for dim, (parents, reg) in models.items():
                self.W[dim, parents] = reg.coef_
                self.b[dim] = reg.intercept_
    return Cal


def run_one(L_, m, X, T, t, cfg, D, fit=None):
    """-> repaired array (L x D)"""
    S, A, W, al = np.asarray(cfg["S"], float), np.asarray(cfg["A"], float), int(cfg["W"]), float(cfg["alpha"])
    per_channel = D == 1 or m in ("MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "P")
    if per_channel:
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
            elif m == "B":
                r = L_["SHoTClean_B1"](ts, s, -s, is_soft=True).clean()
            elif m == "S":
                r = L_["SHoTClean_S1"](ts, s, -s, W, is_soft=True).mainScreen()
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
        cls = L_["SHoTClean_C"]
        if fit is not None:
            r = cal_C(cls, fit)(ts, S, -S, W, is_soft=True).mainScreen()
        else:
            r = cls(ts, S, -S, W, is_soft=True).mainScreen()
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


def methods(D):
    return UNI if D == 1 else MULTI


def rule_cfg(X, t, D, rule):
    S, _ = bounds(X, t, rule["level"])
    cfg = {"S": S, "A": [1e30] * D, "W": rule["window"], "alpha": rule["ewma_alpha"]}
    return {m: cfg for m in methods(D)}


def run_input(L_, name, key, T, t, setting, cal, rule, only=None):
    X, M = ec.make_input(name, key[1], key[2], T, key[3], key[4], key[5])
    D = X.shape[1]
    if setting == "rule":
        cfgs = rule_cfg(X, t, D, rule)
        fit = None
    else:
        cfgs = cal["cfg"]
        fit = np.asarray(cal["fit"]) if D > 1 else None
    out = {}
    for m in methods(D):
        if setting == "rule" and m == "LsGreedy":
            continue                       # parameter-free: run once, in the cal setting
        if only is not None and m not in only:
            continue
        t0 = time.time()
        try:
            Y = run_one(L_, m, X, T, t, cfgs[m], D, fit if m == "C" else None)
            r = ec.metrics(Y, X, T, M)
            r["status"] = "ok"
        except Exception as e:             # recorded, never silently dropped
            r = {"status": f"error: {type(e).__name__}: {e}"[:300]}
        r["sec"] = time.time() - t0
        out[m] = r
    return out


def task_test(name, keys_T_t, setting, cal, rule):
    L_ = _imports()
    return {key: run_input(L_, name, key, T, t, setting, cal, rule) for key, T, t in keys_T_t}


def _sub(args, timeout):
    """run one task of this script in its own process, so that a crash in compiled code (an access violation was
    seen once in the calibration) loses only that task; returns (return code, stderr tail)"""
    import subprocess
    cmd = [sys.executable, os.path.abspath(__file__), ROOT, RES, SHOT] + [str(a) for a in args]
    try:
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, cwd=HERE)
        return r.returncode, r.stderr.decode(errors="replace")[-400:]
    except subprocess.TimeoutExpired:
        return -999, "timeout"


def _pool(fn, items):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(NJ) as ex:
        return list(ex.map(fn, items))


def scaled_rmse(Y, T, s):
    return float(np.sqrt(np.mean(((Y - T) / s) ** 2)))


def task_calib(name, m, ci, cfg, fit, s):
    """one (collection, method, configuration): mean log channel-scaled RMSE over the calibration items; saved at
    once in results/ext/cal_parts so that an interrupted calibration resumes"""
    f = os.path.join(OUT, "cal_parts", f"{name}_{m}_{ci}.json")
    if os.path.exists(f):
        return tuple(json.load(open(f)))
    L_ = _imports()
    sc = []
    for X, T, t in calib_items(name):
        try:
            Y = run_one(L_, m, X, T, t, cfg, X.shape[1], fit if m == "C" else None)
            sc.append(np.log(scaled_rmse(Y, T, s) + 1e-12))
        except Exception:
            sc.append(np.inf)
    r = (name, m, ci, float(np.mean(sc)))
    json.dump(r, open(f, "w"))
    return r


def calib_items(name):
    data = ec.load(ROOT, name)
    Tc, tc = data["calib"][0][:CAL_LEN], data["t_calib"][0][:CAL_LEN]
    items = []
    for fam in ec.families(data["test"]):
        for r in (0.05, 0.25):
            X, _ = ec.make_input(name, "calib", 0, Tc, fam, r, 1)
            items.append((X, Tc, tc))
    return items


def calib_grid(name):
    data = ec.load(ROOT, name)
    Tc, tc = data["calib"][0], data["t_calib"][0]
    D = Tc.shape[1]
    grid = {}
    for m in methods(D):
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
    return grid, (Tc[:5000] if D > 1 else None), ec.spread(Tc), ec.families(data["test"])


def calib_all(names):
    """all (collection, method, configuration) tasks in one pool, the heaviest first"""
    os.makedirs(os.path.join(OUT, "cal_parts"), exist_ok=True)
    G = {n: calib_grid(n) for n in names}
    size = {n: ec.load(ROOT, n)["calib"][0].size for n in names}
    tasks = [(n, m, ci, cfg) for n in names for m, cl in G[n][0].items() if m != "LsGreedy" for ci, cfg in enumerate(cl)]
    tasks.sort(key=lambda z: -size[z[0]] * (5 if z[1] in ("SpeedAcc", "P", "S") else 1))
    part = lambda z: os.path.join(OUT, "cal_parts", f"{z[0]}_{z[1]}_{z[2]}.json")
    todo = [z for z in tasks if not os.path.exists(part(z))]

    def work(z):
        rc, err = _sub(["one", "cal", z[0], z[1], z[2]], 4 * 3600)
        if not os.path.exists(part(z)):
            open(part(z).replace(".json", ".crash"), "w").write(f"return code {rc}\n{err}")
    _pool(work, todo)
    res, crashed = [], []
    for z in tasks:
        if os.path.exists(part(z)):
            res.append(tuple(json.load(open(part(z)))))
        else:
            res.append((z[0], z[1], z[2], float("inf")))
            crashed.append(list(z[:3]))
    for name in names:
        grid, fit, s, fams = G[name]
        scores = {m: {"all": [(ci, v) for n, mm, ci, v in res if n == name and mm == m]} for m in grid if m != "LsGreedy"}
        best = {"LsGreedy": grid["LsGreedy"][0]}
        for m in scores:
            ci, v = min(scores[m]["all"], key=lambda z: z[1])
            best[m] = grid[m][ci]
            scores[m]["best"] = v
        shot = [m for m in ("B", "S", "P", "C") if m in scores]
        primary = min(shot, key=lambda m: scores[m]["best"])
        json.dump({"cfg": best, "scores": scores, "primary_shotclean": primary,
                   "fit": None if fit is None else fit.tolist(), "families": fams,
                   "crashed_configs": [c for c in crashed if c[0] == name]},
                  open(os.path.join(OUT, f"cal_{name}.json"), "w"))
        print(f"{name}: calibrated; primary SHoTClean variant {primary}; "
              + ", ".join(f"{m} {scores[m]['best']:.3f}" for m in scores), flush=True)


def profile(name):
    data = ec.load(ROOT, name)
    T, t = data["test"][0], data["t_test"][0]
    D = T.shape[1]
    X, M = ec.make_input(name, "test", 0, T, "range", 0.15, 1)
    rule = json.load(open(os.path.join(OUT, "rule.json")))
    cfgs = rule_cfg(X, t, D, rule)
    L_ = _imports()
    for m in methods(D):
        t0 = time.time()
        try:
            Y = run_one(L_, m, X, T, t, cfgs[m], D, T[:500] if (m == "C") else None)
            st = "ok" if Y.shape == X.shape and np.isfinite(Y).all() else f"shape {Y.shape}"
        except Exception as e:
            st = f"error {type(e).__name__}: {e}"[:200]
        print(f"{name} L={len(T)} D={D} {m}: {time.time() - t0:.1f} s {st}", flush=True)


def blocks_of(name, tier, setting):
    data = ec.load(ROOT, name)
    items = [it for it in ec.inputs(name, data, tier) if it[0][5] <= SEEDS[(setting, tier)]]
    return [items[i:i + BLOCK] for i in range(0, len(items), BLOCK)]


def _cfgs(name, setting):
    rule = json.load(open(os.path.join(OUT, "rule.json")))
    cal = json.load(open(os.path.join(OUT, f"cal_{name}.json"))) if setting == "cal" else None
    return cal, rule


def block_file(setting, name, tier, b):
    return os.path.join(PARTS, f"{setting}_{name}_t{tier}_{b:04d}.pkl")


def cell_file(setting, name, tier, b, i, m):
    return os.path.join(PARTS, "cells", f"{setting}_{name}_t{tier}_{b:04d}_{i:03d}_{m}.pkl")


def test(name, tier):
    blocks = blocks_of(name, tier, SETTING)
    os.makedirs(os.path.join(PARTS, "cells"), exist_ok=True)
    todo = [b for b in range(len(blocks)) if not os.path.exists(block_file(SETTING, name, tier, b))]
    t0 = time.time()

    def work(b):
        rc, err = _sub(["block", SETTING, name, tier, b], 6 * 3600)
        if os.path.exists(block_file(SETTING, name, tier, b)):
            return 0
        res = {}                              # the block crashed: one process per (input, method)
        for i, (key, T, t) in enumerate(blocks[b]):
            out = {}
            for m in methods(T.shape[1]):
                if SETTING == "rule" and m == "LsGreedy":
                    continue
                f = cell_file(SETTING, name, tier, b, i, m)
                if not os.path.exists(f):
                    rc2, err2 = _sub(["cell", SETTING, name, tier, b, i, m], 3 * 3600)
                out[m] = pickle.load(open(f, "rb")) if os.path.exists(f) else {"status": f"crash: rc {rc2}: {err2[-200:]}"}
            res[key] = out
        pickle.dump(res, open(block_file(SETTING, name, tier, b), "wb"))
        return 1
    n_fb = sum(_pool(work, todo))
    print(f"{SETTING} {name} tier {tier}: {len(todo)} blocks run ({len(blocks) - len(todo)} already done; "
          f"{n_fb} needed the per-cell fallback), {time.time() - t0:.0f} s", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    if MODE == "calib":
        calib_all(COLLS)
        return
    if MODE == "one":                        # one calibration task: <name> <method> <config index>
        name, m, ci = EXTRA[0], EXTRA[1], int(EXTRA[2])
        grid, fit, s, _ = calib_grid(name)
        task_calib(name, m, ci, grid[m][ci], fit, s)
        return
    if MODE in ("block", "cell"):           # <name> <tier> <block> [<input index> <method>]
        name, tier, b = EXTRA[0], int(EXTRA[1]), int(EXTRA[2])
        blk = blocks_of(name, tier, SETTING)[b]
        cal, rule = _cfgs(name, SETTING)
        if MODE == "block":
            r = task_test(name, blk, SETTING, cal, rule)
            pickle.dump(r, open(block_file(SETTING, name, tier, b), "wb"))
        else:
            i, m = int(EXTRA[3]), EXTRA[4]
            key, T, t = blk[i]
            r = run_input(_imports(), name, key, T, t, SETTING, cal, rule, only=[m])[m]
            pickle.dump(r, open(cell_file(SETTING, name, tier, b, i, m), "wb"))
        return
    for name in COLLS:
        if MODE == "profile":
            profile(name)
        else:
            for tier in TIERS:
                if SETTING == "rule" and tier == 2:
                    continue
                test(name, tier)


if __name__ == "__main__":
    main()

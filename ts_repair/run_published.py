"""Run the published methods with the authors' own experiment scripts (ext_shotclean/experiments/experiment_<ds>.py,
unchanged hand-set parameters) on a data variant, one (file, rate, seed) per task:
  orig   their injector (to check that we reproduce their tables);
  trunc  leak-free: same positions as their injector, dirty value from a Gaussian with their std (0.3 x mean)
         truncated to the clean [min, max] and rounded to the clean grid (as icl_eval_loaders.load_variant).
Mechanics: the script source is executed with its rate / seed (/ Porto trip) loops restricted to one value; the
injector (add_noise) is replaced by the variant generator; write_csv is intercepted, so nothing is written into the
authors' results folders.
With TSR_PUB_DATA set, the dirty values are read from the data cache of bench_data.py (split by pub_split.py), so that
every machine runs the methods on the same data; each row then records the largest difference with the values
generated here (data_diff). TSR_PUB_TAG is appended to the name of the output file.
Usage: python run_published.py <shotclean_root> <results_dir> <variant> <datasets,comma> [rates] [seeds] [n_jobs]"""
import json
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT, RES, VAR = sys.argv[1], sys.argv[2], sys.argv[3]
DSETS = sys.argv[4].split(",")
RATES = [float(r) for r in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0.05, 0.1, 0.15, 0.2, 0.25]
SEEDS = [int(s) for s in sys.argv[6].split(",")] if len(sys.argv) > 6 else list(range(1, 11))
NJ = int(sys.argv[7]) if len(sys.argv) > 7 else 28
DATA = os.environ.get("TSR_PUB_DATA")    # optional folder of <ds>_<rate>_<seed>.npz (pub_split.py): the data cache of
TAG = os.environ.get("TSR_PUB_TAG", "")  # bench_data.py, used instead of the values generated on this machine


def grid_decimals(x):
    for p in range(0, 9):
        v = x * 10.0 ** p
        if (np.abs(v - np.round(v)) < 1e-8 + 1e-12 * np.abs(v)).mean() >= 0.6:
            return p
    return 8


def task(ds, trip, rate, seed):
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import tools.utils as U
    from tools.entity import TimePoint, TimeSeries
    if not hasattr(U, "_orig_add"):                      # keep the true originals once per worker process
        U._orig_add = {U.Assist_Single: U.Assist_Single.add_noise, U.Assist: U.Assist.add_noise}
        U._orig_read = {U.Assist_Single: U.Assist_Single.read_data, U.Assist: U.Assist.read_data}
    orig_add, orig_read = U._orig_add, U._orig_read
    captured = {}

    def make_read(cls):
        def read(self, fname, sep=",", *args):
            self._fname = fname
            return orig_read[cls](self, fname, sep, *args)
        return read

    def canonical(cls, reg):
        z = np.load(os.path.join(DATA, f"{ds}_{rate:.2f}_{seed}.npz"))
        X, T, tt = z["X"], z["T"], z["t"]
        pts = reg.get_timeseries()
        tss = [p.get_timestamp() for p in pts]
        val = np.array([np.atleast_1d(np.asarray(p.get_value(), float)) for p in pts])
        tru = np.array([np.atleast_1d(np.asarray(p.get_truth(), float)) for p in pts])
        if X.shape != val.shape or not np.array_equal(tru, T) or \
                not np.array_equal(np.asarray(tss, float), np.asarray(tt, float).ravel()):
            raise ValueError("the cached run does not match the reference series")
        captured["data_diff"] = float(np.max(np.abs(val - X)))
        if captured["data_diff"] == 0.0:
            return reg
        res = TimeSeries()
        for i, t in enumerate(tss):
            if cls is U.Assist_Single:
                res.add_point(TimePoint(t, float(X[i, 0]), float(tru[i, 0])))
            else:
                res.add_point(TimePoint(t, X[i].copy(), tru[i].copy()))
        return res

    def make_add(cls):
        def add(self, ts, drate, sd):
            res = gen(self, ts, drate, sd)
            return canonical(cls, res) if DATA else res

        def gen(self, ts, drate, sd):
            if VAR == "orig":
                return orig_add[cls](self, ts, drate, sd)
            a = cls()
            base = orig_read[cls](a, self._fname, ",")
            a.get_min_max = lambda _ts: (-np.inf, np.inf)
            pts = orig_add[cls](a, base, drate, sd).get_timeseries()
            self.anomaly_indices = getattr(a, "anomaly_indices", None)
            tss = [p.get_timestamp() for p in pts]
            val = np.array([np.atleast_1d(np.asarray(p.get_value(), float)) for p in pts])
            tru = np.array([np.atleast_1d(np.asarray(p.get_truth(), float)) for p in pts])
            pos = val != tru
            lo, hi = tru.min(0), tru.max(0)
            from scipy.stats import truncnorm
            rng = np.random.default_rng(2000 + sd)
            sdv = np.abs(0.3 * tru.mean(0)) + 1e-12
            new = truncnorm.rvs((lo - tru) / sdv, (hi - tru) / sdv, loc=tru, scale=sdv, random_state=rng)
            for d in range(tru.shape[1]):
                new[:, d] = np.round(new[:, d], grid_decimals(tru[:, d]))
            out = np.where(pos, new, tru)
            res = TimeSeries()
            for i, t in enumerate(tss):
                if cls is U.Assist_Single:
                    res.add_point(TimePoint(t, float(out[i, 0]), float(tru[i, 0])))
                else:
                    res.add_point(TimePoint(t, out[i].copy(), tru[i].copy()))
            return res
        return add

    def fake_write(self, fname, name, drate, data):
        captured[os.path.basename(fname).split("_")[0].split(".")[0]] = (list(name[1:]), np.array(data))

    for cls in (U.Assist_Single, U.Assist):
        cls.read_data = make_read(cls)
        cls.add_noise = make_add(cls)
        cls.write_csv = fake_write
    src = open(os.path.join(ROOT, "experiments", f"experiment_{ds}.py"), encoding="utf-8").read()
    i_idx = int(round((rate - 0.05) / 0.025))
    src = src.replace("for i in range(10):", f"for i in [{i_idx}]:", 1)
    src = src.replace("for j in range(exp_time):", f"for j in [{seed - 1}]:", 1)
    if ds == "Porto":
        assert "for id in range(1, 11):" in src
        src = src.replace("for id in range(1, 11):", f"for id in [{trip}]:", 1)
    g = {"__name__": "shot_exp", "__file__": os.path.join(ROOT, "experiments", f"experiment_{ds}.py")}
    import contextlib
    import io
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, g["__file__"], "exec"), g)
        g["main"]()
    names, data = captured["RMS"]
    rms = {n: float(data[i_idx][k] * 10) for k, n in enumerate(names)}      # the scripts divide by exp_time = 10
    row = {"ds": ds, "trip": trip, "rate": rate, "seed": seed, "rms": rms, "sec": time.time() - t0}
    if DATA:
        row["data_diff"] = captured["data_diff"]
    return row


def main():
    t0 = time.time()
    jobs = []
    for ds in DSETS:
        trips = range(1, 11) if ds == "Porto" else [0]
        jobs += [(ds, tr, r, s) for tr in trips for r in RATES for s in SEEDS]
    jobs.sort(key=lambda j: {"UCI": 0, "KPI": 1, "exchange": 2, "CA": 3}.get(j[0], 9))
    rows = Parallel(n_jobs=NJ, verbose=0)(delayed(task)(*j) for j in jobs)
    json.dump(rows, open(os.path.join(RES, f"published_{VAR}_{'-'.join(DSETS)}{TAG}.json"), "w"))
    for ds in DSETS:
        sub = [x for x in rows if x["ds"] == ds]
        meths = list(sub[0]["rms"])
        print(f"== {ds} [{VAR}] mean RMSE over seeds (and trips)")
        print("method | " + " | ".join(f"{r:.3f}" for r in RATES))
        for m in meths:
            print(m + " | " + " | ".join(f"{np.mean([x['rms'][m] for x in sub if x['rate'] == r]):.5g}" for r in RATES))
    print(f"total_s {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()

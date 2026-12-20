"""Score Time-RCD on external inputs with fixed and calibrated thresholds. Write timercd_<name>.pkl under
TSR_EXTRA_OUT or results/ext21/extra.
Usage: python ext21_timercd.py <collections|all>"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402
import ext21_common as U  # noqa: E402
import rcommon as rc  # noqa: E402
from time_rcd import TimeRCDDetector  # noqa: E402

RES = os.path.join(HERE, "results")
OUT = os.environ.get("TSR_EXTRA_OUT", os.path.join(RES, "ext21", "extra"))
EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")
UNIV = ["saugeen", "silso", "births", "pedestrian", "metro"]
E10 = ["incart", "bidmc", "gaitpdb", "srrl", "smd", "ims", "usgs", "ndbc", "omni", "iris", "geomag"]
THR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
DET = {}


def collections():
    return list(U.NAMES)


def scores(X):
    v = "uni" if X.shape[1] == 1 else "multi"
    if v not in DET:
        DET[v] = TimeRCDDetector.from_pretrained(variant=v)
    p = np.asarray(DET[v].predict(X[:, 0] if v == "uni" else X), float).reshape(-1)
    e9.need(p.shape == (len(X),) and np.isfinite(p).all(), "Time-RCD scores malformed")
    return p


def repair(t, X, fl):
    return np.column_stack([rc.interp_flagged(t, X[:, d], fl) for d in range(X.shape[1])])


def nrmse(Y, T, s):
    return float(np.sqrt(np.mean(((Y - T) / s) ** 2)))


def main():
    names = collections() if sys.argv[1] == "all" else sys.argv[1].split(",")
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        t0 = time.time()
        data = U.load(name)
        items = U.inputs(name, data) + U.low_inputs(name, data)
        mk = lambda k, T: U.make_input(name, k[1], k[2], T, k[3], k[4], k[5], data["levels"])
        sc_cal = np.asarray(ec.spread(data["calib"][0]), float)
        cal = {th: [] for th in THR}
        for _, _, X, Tc, tc in U.calib_items(name, data):
            p = scores(X)
            for th in THR:
                cal[th].append(np.log(nrmse(repair(tc, X, p > th), Tc, sc_cal) + 1e-12))
        thr = min(THR, key=lambda th: np.mean(cal[th]))
        sds = U.scales(data)
        res = {}
        for key, T, t in items:
            X, M = mk(key, T)
            p = scores(X)
            s = sds[key[2]]
            r = {"identity": nrmse(X, T, s)}
            for m, th in (("timercd", thr), ("timercd05", 0.5)):
                Y = repair(t, X, p > th)
                ch = Y != X
                r[m] = (nrmse(Y, T, s), int((ch & M).sum()), int(ch.sum()), int(M.sum()))
            res[key] = r
        with open(os.path.join(OUT, f"timercd_{name}.pkl"), "wb") as fh:
            pickle.dump({"collection": name, "threshold": thr, "cal": {str(k): float(np.mean(v)) for k, v in cal.items()},
                         "results": res}, fh)
        print(f"{name}: {len(res)} inputs, threshold {thr}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

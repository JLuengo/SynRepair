"""Compare GPS-Walk and NCLT repairs with reference trajectories. Write ext/real_<dataset>_<mode>.json for
v2, pub, simple or timercd.
Usage: python ext_real.py <ext_data_dir> <results_dir> <mode> <dataset> [shotclean_root] [ckpt]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rcommon as rc  # noqa: E402

ROOT, RES, MODE, DSET = sys.argv[1:5]
if DSET == "gpswalk":
    a = np.loadtxt(os.path.join(ROOT, "raw", "mtcsc_gps_walk_final_xy-e4.data"), delimiter=",")
    SEGS = {"cal": (a[:2000, 0].astype(float), a[:2000, 1:3].copy(), a[:2000, 3:5].copy()),
            "test": (a[2000:, 0].astype(float), a[2000:, 1:3].copy(), a[2000:, 3:5].copy())}
else:
    z = np.load(os.path.join(ROOT, "clean", f"{DSET}.npz"))
    SEGS = {"cal": (z["t_cal"], z["X_cal"], z["T_cal"]), "test": (z["t_test"], z["X_test"], z["T_test"])}


def seg(name):
    return tuple(np.array(v, float) for v in SEGS[name])


def score(Y, X, T):
    d = np.any(X != T, axis=1)
    return {"rmse": float(np.sqrt(np.mean((Y - T) ** 2))), "rmse_dirty_rows": float(np.sqrt(np.mean((Y[d] - T[d]) ** 2))),
            "rmse_clean_rows": float(np.sqrt(np.mean((Y[~d] - T[~d]) ** 2))), "n_dirty_rows": int(d.sum()),
            "n_changed_rows": int(np.any(Y != X, axis=1).sum())}


def main():
    out = {}
    t, X, T = seg("test")
    if MODE == "v2":
        import torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        import icl_net2 as N2
        from icl_eval_loaders import grid_decimals
        saved = sys.argv
        sys.argv = [saved[0], ROOT, RES, saved[6]]
        import ext_v2 as ev
        sys.argv = saved
        dev = torch.device("cuda")
        net = N2.RepairNet2().to(dev).eval()
        net.load_state_dict(torch.load(saved[6], map_location=dev, weights_only=True))
        Xin = np.column_stack([np.round(X[:, d], grid_decimals(X[:, d])) for d in range(2)])
        Y, _ = ev.repair(t, X, ev.run_v2(net, Xin, dev))
        out["v2"] = score(Y, X, T)
    elif MODE == "pub":
        saved = sys.argv
        sys.argv = [saved[0], ROOT, RES, saved[5], "profile", "rule"]
        import ext_pub as ep
        sys.argv = saved
        L_ = ep._imports()
        rule = json.load(open(os.path.join(RES, "ext", "rule.json")))
        cfgs = ep.rule_cfg(X, t, 2, rule)
        for m in ep.methods(2):
            out[f"{m}_rule"] = score(ep.run_one(L_, m, X.copy(), T, t, cfgs[m], 2), X, T)
        tc, Xc, Tc = seg("cal")
        for m in ep.methods(2):
            cl = ([{"S": [1.0] * 2, "A": [1.0] * 2, "W": 10, "alpha": 0.042}] if m == "LsGreedy" else
                  [{"S": [1.0] * 2, "A": [1.0] * 2, "W": 10, "alpha": al} for al in ep.ALPHAS] if m == "EWMA" else
                  [dict(zip(("S", "A"), ep.bounds(Tc, tc, lv)), W=W, alpha=0.042)
                   for lv in ep.LEVELS for W in ([10] if m == "B" else ep.WINDOWS)])
            best, bc = np.inf, None
            for cfg in cl:
                try:
                    e = score(ep.run_one(L_, m, Xc.copy(), Tc, tc, cfg, 2, Tc if m == "C" else None), Xc, Tc)["rmse"]
                except Exception:
                    e = np.inf
                if e < best:
                    best, bc = e, cfg
            out[f"{m}_cal"] = score(ep.run_one(L_, m, X.copy(), T, t, bc, 2, Tc if m == "C" else None), X, T)
            out[f"{m}_cal"]["cal_rmse"] = float(best)
        shot = [m for m in ("B", "S", "P", "C")]
        out["primary_shotclean_cal"] = min(shot, key=lambda m: out[f"{m}_cal"]["cal_rmse"])
    elif MODE == "simple":
        saved = sys.argv
        sys.argv = [saved[0], ROOT, RES]
        import ext_simple as es
        sys.argv = saved
        out["identity"] = score(X, X, T)
        out["hampel"] = score(es.hampel_local(X), X, T)
        out["lazy_syn"] = score(rc.repair_spike(t, X, *es.SYN[:3], mode="row", stat=es.SYN[3]), X, T)
        out["selftuned"] = score(es.selftuned(t, X, 1), X, T)
    else:
        from time_rcd import TimeRCDDetector
        det = TimeRCDDetector.from_pretrained(variant="multi")
        tc, Xc, Tc = seg("cal")
        pc = np.asarray(det.predict(Xc), float)
        thr_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]

        def rep(tt, XX, fl):
            return np.column_stack([rc.interp_flagged(tt, XX[:, d], fl) for d in range(2)])
        thr = min(thr_grid, key=lambda th: score(rep(tc, Xc, pc > th), Xc, Tc)["rmse"])
        p = np.asarray(det.predict(X), float)
        out["timercd"] = score(rep(t, X, p > thr), X, T)
        out["timercd"]["threshold"] = thr
        out["timercd05"] = score(rep(t, X, p > 0.5), X, T)
    os.makedirs(os.path.join(RES, "ext"), exist_ok=True)
    json.dump(out, open(os.path.join(RES, "ext", f"real_{DSET}_{MODE}.json"), "w"), indent=1)
    print(DSET, MODE, "done", list(out))


if __name__ == "__main__":
    main()

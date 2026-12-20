"""Final comparison with the 10 official seeds (rates 0.05-0.25), per dataset and rate:
  v2 (flags + linear interpolation, row-mean logits for multivariate data; cache from icl_dump.py with suffix _s10);
  best published method per cell: orig = the authors' tables; trunc = their code rerun on the leak-free variant
  (run_published.py), with per-seed values, so the comparison is paired;
  truth-free simple detectors: lazy_syn (one setting chosen on synthetic data) and selftuned (setting chosen per run by
  extra injected errors); reference only: lazy_best (setting tuned on the test truth, where lazy2_summary.json has it);
  oracle_lin.
Datasets: bench_sets.DATASETS. A dataset without a table of the authors for these rates (PSM) takes its published
methods, also under the original protocol, from run_published.py, with per-seed values.
Environment: TSR_MAIN_TAG names the cache of the repairer (results/cache/<variant>_s10_<tag>.pkl, default fx_s0);
TSR_V2_RES is the output folder (default <results_dir>); TSR_REUSE_CTRL names a folder with an earlier
final_<variant>.json whose truth-free controls and oracle are taken for the datasets it holds, since they do not depend
on the repairer; TSR_CTRL_CACHE names a pickle where the computed controls are stored or, when it exists, read from;
with TSR_CTRL_ONLY=1 the script stops after computing them.
Usage: python final_table.py <shotclean_root> <results_dir> <variant> [n_jobs]"""
import json
import os
import pickle
import sys

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_sets as bs  # noqa: E402
import rcommon as rc  # noqa: E402

ROOT, RES, VAR = sys.argv[1], sys.argv[2], sys.argv[3]
NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 24
TAG = os.environ.get("TSR_MAIN_TAG", "fx_s0")
OUTD = os.environ.get("TSR_V2_RES", RES)
REUSE = os.environ.get("TSR_REUSE_CTRL")
CTRL = os.environ.get("TSR_CTRL_CACHE")
RATES = [0.05, 0.1, 0.15, 0.2, 0.25]
SYN = (3.0, 0.9, 101, "interp")
GRID = [(k, q, W, st, md) for k in (2.0, 3.0, 4.0, 6.0) for q in (0.5, 0.75, 0.9) for W in (21, 101)
        for st in ("diff", "res", "extrap") for md in ("or", "row")]


def parse(key):
    k, q, W, st, md = key.split("_")
    return float(k), float(q), int(W), st, md


def controls(key, t, X, T, best_key):
    n, D = X.shape
    md = "row" if D > 1 else "or"
    lazy_syn = rc.rms(rc.repair_spike(t, X, *SYN[:3], mode=md, stat=SYN[3]), T)
    lazy_best = None
    if best_key is not None:
        k, q, W, st, mdb = parse(best_key)
        lazy_best = rc.rms(rc.repair_spike(t, X, k, q, W, mode=mdb if D > 1 else "or", stat=st), T)
    seed = key[3]
    rng = np.random.default_rng(5000 + seed)
    m = np.zeros(n, bool)
    m[rng.choice(np.arange(100, n), max(1, int(0.05 * n)), replace=False)] = True
    sd = np.percentile(X, 90, axis=0) - np.percentile(X, 10, axis=0) + 1e-12
    X2 = X.copy()
    X2[m] = np.clip(X[m] + rng.normal(0, 1, (m.sum(), D)) * sd, X.min(0), X.max(0))
    best, bk = np.inf, None
    for s in GRID:
        if D == 1 and s[4] == "row":
            continue
        Y = rc.repair_spike(t, X2, s[0], s[1], s[2], mode=s[4], stat=s[3])
        e = float(np.sqrt(np.mean((Y[m] - X[m]) ** 2)))
        if e < best:
            best, bk = e, s
    selftuned = rc.rms(rc.repair_spike(t, X, bk[0], bk[1], bk[2], mode=bk[4], stat=bk[3]), T)
    return key, {"lazy_syn": lazy_syn, "lazy_best": lazy_best, "selftuned": selftuned,
                 "oracle_lin": rc.rms(rc.oracle_lin(t, X, T)[0], T)}


def model_rmse(d, c):
    X, T, t = d["X"], d["T"], d["t"]
    D = X.shape[1]
    lg = c["lg"]
    fl = np.repeat(lg.mean(1, keepdims=True), D, 1) > 0 if D > 1 else lg > 0
    return rc.rms(np.column_stack([rc.interp_flagged(t, X[:, j], fl[:, j]) for j in range(D)]), T)


def main():
    data = pickle.load(open(os.path.join(RES, "cache", f"data_{VAR}_s10.pkl"), "rb"))
    lz = os.path.join(RES, "lazy2_summary.json")          # settings tuned on the test truth (reference only)
    best_per = json.load(open(lz))["best_per"] if os.path.exists(lz) else {}
    old = {}
    if REUSE:
        old = {(r["ds"], round(r["rate"], 3)): r for r in json.load(open(os.path.join(REUSE, f"final_{VAR}.json")))}
    reused = {c[0] for c in old}
    todo = {k: d for k, d in data.items() if k[0] not in reused}
    if CTRL and os.path.exists(CTRL):
        ctrl = pickle.load(open(CTRL, "rb"))
        assert set(todo) <= set(ctrl), "the stored controls do not cover the runs"
    else:
        ctrl = dict(Parallel(n_jobs=NJ)(delayed(controls)(k, d["t"], d["X"], d["T"], best_per.get(k[0]))
                                        for k, d in todo.items()))
        if CTRL:
            with open(CTRL, "wb") as fh:
                pickle.dump(ctrl, fh)
    if os.environ.get("TSR_CTRL_ONLY") == "1":
        print(f"{VAR}: controls of {len(ctrl)} runs computed", flush=True)
        return
    cache = pickle.load(open(os.path.join(RES, "cache", f"{VAR}_s10_{TAG}.pkl"), "rb"))
    pub_runs = {}
    for r in bs.published_runs(RES, VAR):
        pub_runs.setdefault((r["ds"], r["rate"]), {}).setdefault(r["seed"], []).append(r["rms"])
    out, ratios_pub, ratios_tf, wins_pub, wins_tf = [], [], [], 0, 0
    print(f"variant {VAR}, 10 seeds; model = {TAG} (flags + linear interpolation)")
    print("dataset | rate | v2 | best published (method) | v2 / published | seeds v2 better (paired) | truth-free best | v2 / truth-free | lazy_best (truth-tuned, ref) | oracle_lin")
    for ds in bs.DATASETS:
        pub_tab = rc.read_published(ROOT, bs.CFG[ds][2]) if VAR == "orig" and bs.CFG[ds][2] else None
        for rt in RATES:
            keys = [k for k in data if k[0] == ds and k[2] == rt]
            per_seed = {}
            for k in keys:
                per_seed.setdefault(k[3], []).append(model_rmse(data[k], cache[k]))
            seeds = sorted(per_seed)
            mod = np.array([np.mean(per_seed[s]) for s in seeds])
            if ds in reused:
                o = old[(ds, round(rt, 3))]
                lsyn_m, selft_m, lbest_m, orc_m = o["lazy_syn"], o["selftuned"], o["lazy_best"], o["oracle_lin"]
            else:
                cs = {}
                for k in keys:
                    cs.setdefault(k[3], []).append(ctrl[k])
                cm = lambda f: float(np.mean([np.mean([x[f] for x in cs[s]]) for s in seeds]))
                lsyn_m, selft_m, orc_m = cm("lazy_syn"), cm("selftuned"), cm("oracle_lin")
                lbest_m = cm("lazy_best") if best_per.get(ds) is not None else None
            if pub_tab is not None:
                meth, pbest = min(((mm, v[round(rt, 3)]) for mm, v in pub_tab.items() if round(rt, 3) in v), key=lambda z: z[1])
                paired = "-"
            else:
                pr = pub_runs[(ds, rt)]
                meths = list(pr[seeds[0]][0])
                means = {mm: np.mean([np.mean([x[mm] for x in pr[s]]) for s in seeds]) for mm in meths
                         if np.mean([np.mean([x[mm] for x in pr[s]]) for s in seeds]) > 0}
                meth = min(means, key=means.get)
                pbest = means[meth]
                pseed = np.array([np.mean([x[meth] for x in pr[s]]) for s in seeds])
                paired = f"{int((mod < pseed).sum())}/{len(seeds)}"
            tf = min(lsyn_m, selft_m)
            rp, rt_ = mod.mean() / pbest, mod.mean() / tf
            ratios_pub.append(rp)
            ratios_tf.append(rt_)
            wins_pub += rp < 1
            wins_tf += rt_ < 1
            out.append({"ds": ds, "rate": rt, "v2": float(mod.mean()), "published": float(pbest), "method": meth,
                        "paired": paired, "truth_free": float(tf), "lazy_syn": float(lsyn_m), "selftuned": float(selft_m),
                        "lazy_best": lbest_m, "oracle_lin": float(orc_m), "v2_per_seed": mod.tolist()})
            print(f"{ds} | {rt:.2f} | {mod.mean():.5g} | {pbest:.5g} ({meth}) | {rp:.2f} | {paired} | {tf:.5g} | {rt_:.2f} | "
                  f"{lbest_m if lbest_m is None else f'{lbest_m:.5g}'} | {orc_m:.5g}")
    g = lambda r: float(np.exp(np.mean(np.log(r))))
    n = len(ratios_pub)
    print(f"geo-mean v2 / best published {g(ratios_pub):.3f} ({wins_pub}/{n} cells below 1); "
          f"v2 / best truth-free detector {g(ratios_tf):.3f} ({wins_tf}/{n})")
    os.makedirs(OUTD, exist_ok=True)
    json.dump(out, open(os.path.join(OUTD, f"final_{VAR}.json"), "w"))


if __name__ == "__main__":
    main()

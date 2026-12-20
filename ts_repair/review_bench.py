"""Summarize benchmark cells and bench_extra.json in paper/bench_review.json under TSR_V2_RES or results.
Usage: python review_bench.py"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

import bench_sets as bs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CELLS = os.path.join(HERE, "..", "local", "paper", "tables", "bench_cells.csv")
# Read benchmark cells and write summaries under the same results directory.
V2RES = os.environ.get("TSR_V2_RES", RES)
if V2RES != RES:
    CELLS = os.path.join(V2RES, "tables_csv", "bench_cells.csv")
RES = V2RES
DS = bs.DATASETS
RATES = [0.05, 0.1, 0.15, 0.2, 0.25]
COMPS = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "SHoTClean"]


def gm(r):
    return float(np.exp(np.mean(np.log(r))))


def parse(k):
    ds, f, r, s = k.split("|")
    return ds, f, float(r), int(s)


def cellmean(d, field):
    acc = defaultdict(lambda: defaultdict(list))
    for k, v in d.items():
        ds, _, r, s = parse(k)
        acc[(ds, r)][s].append(v[field])
    return {c: float(np.mean([np.mean(x) for x in a.values()])) for c, a in acc.items()}


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


def main():
    B = json.load(open(os.path.join(RES, "paper", "bench_extra.json")))
    ref = {(c["variant"], c["dataset"], float(c["rate"])): c for c in csv.DictReader(open(CELLS))}
    out = {"leak": {}, "abl": {}, "det": {}, "dataset_level": {}}
    for var in ("orig", "trunc"):
        v2 = cellmean(B["abl"][var]["v2"], "row")
        out["parity_v2_row"] = max(out.get("parity_v2_row", 0.0),
                                   max(abs(v2[c] / float(ref[(var,) + c]["v2"]) - 1) for c in v2))
        Lk = B["leak"][var]
        rule, dirty = cellmean(Lk, "rule"), cellmean(Lk, "dirty")
        rows = {}
        for ds in DS:
            sub = [v for k, v in Lk.items() if parse(k)[0] == ds]
            row = {"off_grid": float(np.mean([v["off_grid"] for v in sub])),
                   "tie_obs": float(np.mean([v["tie_obs_ext"] / max(v["n_dirty"], 1) for v in sub])),
                   "tie_clean": int(sum(v["tie_clean_ext"] for v in sub)), "n_dirty": int(sum(v["n_dirty"] for v in sub))}
            for r in RATES:
                c = ref[(var, ds, r)]
                row[f"best_{r}"] = rule[(ds, r)] / float(c["best_published"])
                row[f"oracle_{r}"] = rule[(ds, r)] / float(c["oracle_lin"])
                row[f"dirty_{r}"] = rule[(ds, r)] / dirty[(ds, r)]
            rows[ds] = row
        out["leak"][var] = {"rows": rows, "wins": int(sum(rows[d][f"best_{r}"] < 1 for d in DS for r in RATES))}
        out["abl"][var], out["det"][var] = {}, {}
        for tag in B["abl"][var]:
            decs = list(next(iter(B["abl"][var][tag].values())))
            cm = {d: cellmean(B["abl"][var][tag], d) for d in decs}
            best = {c: float(ref[(var,) + c]["best_published"]) for c in cm["row"]}
            A = {}
            for d in decs:
                rb = [cm[d][c] / best[c] for c in best]
                rr = [cm[d][c] / cm["row"][c] for c in best]
                A[d] = {"geo_vs_best": gm(rb), "wins_vs_best": int(sum(x < 1 for x in rb)), "n": len(rb), "geo_vs_row": gm(rr),
                        "below_row": int(sum(x < 1 - 1e-12 for x in rr)), "above_row": int(sum(x > 1 + 1e-12 for x in rr))}
            out["abl"][var][tag] = A
            by = defaultdict(lambda: np.zeros(3))
            for k, v in B["det"][var][tag].items():
                by[parse(k)[2]] += np.array(v, float)
            out["det"][var][tag] = {str(r): {"prec": by[r][0] / by[r][1], "rec": by[r][0] / by[r][2]} for r in RATES}
        res = {}
        for m in COMPS:
            lr = [float(np.mean([np.log(float(ref[(var, ds, r)]["v2"]) / float(ref[(var, ds, r)][m])) for r in RATES]))
                  for ds in DS]
            lrc = [np.log(float(ref[(var, ds, r)]["v2"]) / float(ref[(var, ds, r)][m])) for ds in DS for r in RATES]
            dc = [float(ref[(var, ds, r)]["v2"]) - float(ref[(var, ds, r)][m]) for ds in DS for r in RATES]
            res[m] = {"geo": float(np.exp(np.mean(lr))), "datasets_lower": int(sum(x < 0 for x in lr)),
                      "p": float(stats.wilcoxon(lr, method="exact").pvalue),
                      "p_cells_log": float(stats.wilcoxon(lrc).pvalue), "p_cells_diff": float(stats.wilcoxon(dc).pvalue)}
        for m, a in zip(COMPS, holm([res[m]["p"] for m in COMPS])):
            res[m]["p_holm"] = a
        out["dataset_level"][var] = res
    json.dump(out, open(os.path.join(RES, "paper", "bench_review.json"), "w"), indent=1)
    print("parity v2 row", f"{out['parity_v2_row']:.1e}", "leak wins", {v: out["leak"][v]["wins"] for v in out["leak"]})
    for var in out["abl"]:
        for tag, A in out["abl"][var].items():
            print(var, tag, {d: (round(a["geo_vs_best"], 3), a["wins_vs_best"], round(a["geo_vs_row"], 3)) for d, a in A.items()})


if __name__ == "__main__":
    main()

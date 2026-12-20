"""Read benchmark scores, SHoTClean RMS files and fixed-rule results. Write CSV, JSON and LaTeX tables.
Usage: from bench_tables import tables; tables()"""
import json
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ts_repair")
RESULTS = os.path.join(ROOT, "results")
MODEL = os.environ.get("TSR_V2_RES", os.path.join(ROOT, "results_fx0"))
SHOT_RESULTS = os.path.join(ROOT, "ext_shotclean", "results")
TABLES = os.path.join(MODEL, "tables_csv")

DS = ["stock", "FRED", "CA", "KPI", "exchange", "UCI", "PSM", "Porto"]
RATES = [0.05, 0.1, 0.15, 0.2, 0.25]
TAB = {"stock": "One/stock/RMS.csv", "FRED": "One/FRED/RMS.csv", "CA": "One/CA/RMS.csv", "KPI": "One/KPI/RMS.csv",
       "exchange": "Multi/exchange/RMS.csv", "UCI": "Multi/UCI/RMS.csv", "PSM": None, "Porto": "Multi/Porto/RMS_results.csv"}
PUBLISHED = ("stock-FRED-CA-KPI-exchange-UCI-Porto", "PSM")     # files of run_published.py (as bench_sets.py)
BASE = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy"]
gm = lambda r: float(np.exp(np.mean(np.log(r))))


def is_family(name):
    """a SHoTClean variant (B, S, P or C; hard or soft; with or without the SHoTClean- prefix)"""
    return name[:2] in ("B-", "S-", "P-", "C-") or name.startswith("SHoTClean")


def read_tab(path):
    lines = [l.rstrip("\n") for l in open(path) if l.strip()]
    sep = "\t" if "\t" in lines[0] else ","
    head = [round(float(v), 3) for v in lines[0].split(sep)[1:]]
    return {l.split(sep)[0]: dict(zip(head, map(float, l.split(sep)[1:]))) for l in lines[1:]}


def orig_methods(shot, ds, rate):
    t = read_tab(os.path.join(shot, TAB[ds]))
    out = {}
    for m in BASE:
        k = [n for n in t if n == m or n.startswith(m + "_")]
        out[m] = t[k[0]][round(rate, 3)]
    fam = [n for n in t if is_family(n)]
    out["SHoTClean"] = min(t[n][round(rate, 3)] for n in fam)
    return out


def trunc_methods(rows, ds, rate):
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["ds"] == ds and abs(r["rate"] - rate) < 1e-9:
            for m, v in r["rms"].items():
                per[m][r["seed"]].append(v)
    mean = {m: float(np.mean([np.mean(v) for v in s.values()])) for m, s in per.items()}
    mean = {m: v for m, v in mean.items() if v > 0}
    out = {m: mean[m] for m in BASE}
    out["SHoTClean"] = min(v for m, v in mean.items() if is_family(m))
    return out


def published_rows(U, var):
    rows = []
    for name in PUBLISHED:
        p = os.path.join(U, f"published_{var}_{name}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    return rows


def tables(U=None, SHOT=SHOT_RESULTS, OUT=TABLES):
    model = MODEL if U is None else U
    U = RESULTS if U is None else U
    os.makedirs(OUT, exist_ok=True)
    fin = {v: {(r["ds"], round(r["rate"], 3)): r for r in json.load(open(os.path.join(model, f"final_{v}.json")))}
           for v in ("orig", "trunc")}
    rows_tr = published_rows(U, "trunc")
    rows_or = published_rows(U, "orig")       # datasets without a table of the authors for these rates (PSM)
    ls2 = pickle.load(open(os.path.join(U, "paper", "lazysyn2_bench.pkl"), "rb"))
    l2 = defaultdict(lambda: defaultdict(list))
    for r in ls2["results"]:
        l2[(r["var"], r["ds"], round(r["rate"], 3))][r["seed"]].append(r["rms"])
    long, res = [], {}
    for var in ("orig", "trunc"):
        cells = []
        for ds in DS:
            for rt in RATES:
                f = fin[var][(ds, round(rt, 3))]
                if var == "orig":
                    meth = orig_methods(SHOT, ds, rt) if TAB[ds] else trunc_methods(rows_or, ds, rt)
                else:
                    meth = trunc_methods(rows_tr, ds, rt)
                lsyn2 = float(np.mean([np.mean(v) for v in l2[(var, ds, round(rt, 3))].values()]))
                assert len(l2[(var, ds, round(rt, 3))]) == 10
                c = {"variant": var, "dataset": ds, "rate": rt, "v2": f["v2"], **meth,
                     "best_published": f["published"], "best_method": f["method"], "paired": f["paired"],
                     "lazy_syn_v2prior": lsyn2, "lazy_syn_old": f["lazy_syn"], "selftuned": f["selftuned"],
                     "oracle_lin": f["oracle_lin"]}
                assert abs(min(meth.values()) - f["published"]) <= 1e-9 * max(1.0, f["published"]) or (var == "orig" and TAB[ds]), (ds, rt, meth, f)
                cells.append(c)
        long += cells
        r = np.array([c["v2"] / c["best_published"] for c in cells])
        out = {"geo_v2_over_best": gm(r), "cells_v2_better": int((r < 1).sum()),
               "n_cells": len(r), "wilcoxon_cells_p": float(stats.wilcoxon(np.log(r)).pvalue),
               "sign_cells_p": float(stats.binomtest(int((r < 1).sum()), len(r)).pvalue)}
        per_ds = np.array([gm([c["v2"] / c["best_published"] for c in cells if c["dataset"] == ds]) for ds in DS])
        out["per_dataset"] = dict(zip(DS, per_ds.round(3).tolist()))
        out["wilcoxon_datasets_exact_p"] = float(stats.wilcoxon(np.log(per_ds), method="exact").pvalue)
        comps = BASE + ["SHoTClean", "lazy_syn_v2prior", "selftuned"]
        pv = {}
        for m in comps:
            rr = np.array([c["v2"] / c[m] for c in cells])
            pv[m] = (gm(rr), int((rr < 1).sum()), float(stats.wilcoxon(np.log(rr)).pvalue))
        ps = [pv[m][2] for m in BASE + ["SHoTClean"]]
        order = np.argsort(ps)
        holm, run = np.empty(len(ps)), 0.0
        for i, j in enumerate(order):
            run = max(run, min(1.0, (len(ps) - i) * ps[j]))
            holm[j] = run
        out["vs_method"] = {m: {"geo_ratio": pv[m][0], "cells_v2_better": pv[m][1], "wilcoxon_p": pv[m][2],
                                **({"holm_p": float(holm[(BASE + ['SHoTClean']).index(m)])} if m in BASE + ["SHoTClean"] else {})}
                            for m in comps}
        M = np.array([[c[m] for m in ["v2"] + BASE + ["SHoTClean"]] for c in cells])
        ranks = np.apply_along_axis(stats.rankdata, 1, M)
        out["friedman"] = {"avg_rank": dict(zip(["v2"] + BASE + ["SHoTClean"], ranks.mean(0).round(2).tolist())),
                           "chi2": float(stats.friedmanchisquare(*M.T).statistic),
                           "p": float(stats.friedmanchisquare(*M.T).pvalue)}
        res[var] = out
    keys = list(long[0])
    with open(os.path.join(OUT, "bench_cells.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for c in long:
            fh.write(",".join(f"{c[k]:.6g}" if isinstance(c[k], float) else str(c[k]) for k in keys) + "\n")
    json.dump(res, open(os.path.join(OUT, "bench_tests.json"), "w"), indent=1)
    # compact LaTeX table: v2 / best published per dataset and rate, both variants
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ratio of the RMSE of v2 to that of the best published method in each cell of the SHoTClean benchmark "
         r"(mean of ten seeds). Values below 1 favour v2 and are shown in bold.}", r"\label{tab:benchmark}",
         r"\begin{tabular}{l" + "r" * 10 + "}", r"\toprule",
         r" & \multicolumn{5}{c}{Original protocol} & \multicolumn{5}{c}{Leak-free protocol} \\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
         "Dataset & " + " & ".join(f"{r:.2f}" for r in RATES * 2) + r" \\", r"\midrule"]
    for ds in DS:
        vals = [c["v2"] / c["best_published"] for var in ("orig", "trunc") for c in long if c["variant"] == var and c["dataset"] == ds]
        L.append(ds + " & " + " & ".join((r"\textbf{%.2f}" % v) if round(v, 2) < 1 else "%.2f" % v for v in vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "table_benchmark.tex"), "w").write("\n".join(L) + "\n")
    return res, long


def leak_table(U=RESULTS, SHOT=SHOT_RESULTS, OUT=TABLES):
    art = json.load(open(os.path.join(U, "artefact.json")))
    out = []
    for ds in DS:
        rs = [a for a in art if a["ds"] == ds]
        row = {"dataset": ds, "off_grid": float(np.mean([a["off_grid"] for a in rs])),
               "at_bound": float(np.mean([a["at_bound"] for a in rs]))}
        for rt in RATES:
            sel = [a for a in rs if abs(a["rate"] - rt) < 1e-9]
            per_seed = defaultdict(list)
            for a in sel:
                per_seed[a["seed"]].append(a["rule_row"] if a["D"] > 1 else a["rule"])
            rule = float(np.mean([np.mean(v) for v in per_seed.values()]))
            orc = float(np.mean([a["oracle_lin"] for a in sel]))
            best = min(orig_methods(SHOT, ds, rt).values())
            row[f"rule/best_{rt}"] = rule / best
            row[f"rule/oracle_{rt}"] = rule / orc
        out.append(row)
    keys = list(out[0])
    with open(os.path.join(OUT, "leak_table.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in out:
            fh.write(",".join(f"{r[k]:.4g}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    return out

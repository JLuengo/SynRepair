"""Aggregate external repair scores by error family. Write ext21/tables.json and CSV and Markdown tables.
Usage: python ext21_tables.py"""
import csv
import json
import math
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402
import ext21_common as U  # noqa: E402

RES = os.path.join(HERE, "results")
EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")
TAB = os.path.join(HERE, "..", "local", "paper", "tables")
# Keep the summaries and CSV tables with the model scores.
V2RES = os.environ.get("TSR_V2_RES", RES)
if V2RES != RES:
    TAB = os.path.join(V2RES, "tables_csv")
UNIV = ["saugeen", "silso", "births", "pedestrian", "metro"]
PUB = ["MTCSC", "SCREEN", "SpeedAcc", "EWMA", "LsGreedy", "P", "B", "S", "C"]
GROUPS = dict(U.GROUPS)
need = e9.need


def nrmse(sse, L, s):
    sse = np.asarray(sse, float)
    need(sse.shape == s.shape and np.isfinite(sse).all() and (s > 0).all(), "squared errors or scale malformed")
    return float(np.sqrt(np.sum(sse / s ** 2) / (L * len(s))))


def wilcoxon_exact(d):
    """exact two-sided signed-rank test (mid-ranks for ties, zeros dropped), by the exact null distribution of the
    rank sum -> p, n used; the same p as the enumeration of ext9_tests.wilcoxon_exact"""
    d = np.asarray([x for x in d if x != 0.0], float)
    n = len(d)
    if n == 0:
        return 1.0, 0
    r2 = np.rint(2 * stats.rankdata(np.abs(d))).astype(int)
    tot = int(r2.sum())
    dist = np.zeros(tot + 1)
    dist[0] = 1.0
    for r in r2:
        dist[r:] = dist[r:] + dist[:-r]
    wpos = int(r2[d > 0].sum())
    obs = abs(wpos - tot / 2.0)
    k = np.arange(tot + 1)
    return float(dist[np.abs(k - tot / 2.0) >= obs - 1e-9].sum() / 2.0 ** n), n


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj.tolist()


_LAZY = {}


def sources(name):
    """-> data, protocol keys, v2 results, published results, lazy_syn results, calibrated SHoTClean, best method"""
    data = U.load(name)
    keys = U.expected_keys(name, data)
    v2 = pickle.load(open(os.path.join(V2RES, "ext21u", "v2", f"{name}.pkl"), "rb"))["results"]
    pub = pickle.load(open(os.path.join(RES, "ext21u", "pub", f"{name}.pkl"), "rb"))
    if not _LAZY:
        _LAZY.update(pickle.load(open(os.path.join(RES, "ext21u", "lazy.pkl"), "rb"))["results"])
    return (data, keys, v2, pub["results"], _LAZY, pub["manifest"]["primary_shotclean"], pub["manifest"]["best_method"])


def collection_rows(name):
    data, keys, v2, pub, lz, prim, best = sources(name)
    need(set(keys) == set(v2) and set(keys) == set(pub) and set(keys) <= set(lz), f"{name}: inputs missing or extra")
    sds = U.scales(data)
    rows, fails, secs = [], {}, {}
    for key in sorted(keys):
        r = v2[key]["v2"]
        L, dirty, ncor = r["L"], r["dirty_sse"], r["n_cor"]
        s = sds[key[2]]
        row = {"fam": key[3], "rate": key[4], "err": {"identity": nrmse(dirty, L, s)}, "det": {}}
        meth = {"v2": r, "lazy_syn": lz[key], **{m: pub[key][m] for m in pub[key]}}
        for m, q in meth.items():
            if q.get("status", "ok") == "ok":
                need(q["L"] == L and list(q["n_cor"]) == list(ncor)
                     and np.allclose(q["dirty_sse"], dirty, rtol=1e-9, atol=0), f"{name} {key} {m}: not the same input")
                row["err"][m] = nrmse(q["sse"], L, s)
                row["det"][m] = (int(sum(q["n_tp"])), int(sum(q["n_chg"])), int(sum(ncor)))
                if "sec" in q:
                    secs.setdefault(m, []).append(float(q["sec"]))
            else:
                fails[m] = fails.get(m, 0) + 1
                row["err"][m] = row["err"]["identity"]
                row["det"][m] = (0, 0, int(sum(ncor)))
        row["err"]["calSHoT"], row["err"]["calBest"] = row["err"][prim], row["err"][best]
        rows.append(row)
    return {"D": int(data["test"][0].shape[1]), "primary": prim, "best": best, "fails": fails,
            "n_inputs": len(rows), "rows": rows, "sec": {m: float(np.mean(v)) for m, v in secs.items()},
            "test_lengths": [int(len(T)) for T in data["test"]]}


def group_effects(C, fams):  # noqa: C901
    """{collection: {method: mean error over the inputs of the families}} for the collections that have them"""
    out = {}
    for name, c in C.items():
        rr = [r for r in c["rows"] if r["fam"] in fams]
        if rr:
            out[name] = {m: float(np.mean([r["err"][m] for r in rr])) for m in rr[0]["err"]}
            tp, chg, cor = (sum(r["det"]["v2"][i] for r in rr) for i in range(3))
            out[name]["_v2_prec"], out[name]["_v2_rec"] = tp / max(chg, 1), tp / max(cor, 1)
            det = {m: [sum(r["det"][m][i] for r in rr) for i in range(3)] for m in rr[0]["det"]}
            det["calSHoT"], det["calBest"] = det[C[name]["primary"]], det[C[name]["best"]]
            out[name]["_det"] = det                    # cells repaired that were corrupted, cells changed, corrupted
    return out


def comparisons(E):
    names = sorted(E)
    comps = ["calSHoT", "calBest", "lazy_syn", "identity"] + [m for m in PUB if all(m in E[n] for n in names)]
    out = []
    for m in comps:
        pos = [n for n in names if E[n]["v2"] > 0 and E[n][m] > 0]          # clean inputs: some errors are exactly 0
        diff = [E[n]["v2"] - E[n][m] for n in names]
        p, n_used = wilcoxon_exact(diff)
        lr = {n: np.log(E[n]["v2"] / E[n][m]) for n in pos}
        loo = [float(np.exp(np.mean([lr[x] for x in pos if x != n]))) for n in pos] if len(pos) > 1 else [float("nan")]
        out.append({"comparator": m, "geo_ratio": float(np.exp(np.mean([lr[n] for n in pos])))
                    if pos else float("nan"), "n_ratio": len(pos), "loo_min": min(loo), "loo_max": max(loo), "mean_v2": float(np.mean([E[n]["v2"] for n in names])),
                    "mean_comp": float(np.mean([E[n][m] for n in names])), "v2_lower": int(sum(d < 0 for d in diff)),
                    "v2_higher": int(sum(d > 0 for d in diff)), "n": len(names), "p": p, "n_nonzero": n_used})
    for o, a in zip(out, holm([o["p"] for o in out])):
        o["p_holm"] = a
    return out


def write(group, comp, E, C):
    os.makedirs(TAB, exist_ok=True)
    head = ["Comparador", "Media geométrica v2 / comparador", "Colecciones con v2 mejor / peor", "Error medio v2",
            "Error medio comparador", "p (signed-rank exacto)", "p ajustada (Holm)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    with open(os.path.join(TAB, f"ext21_{group}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["comparator", "geo_ratio", "n_ratio", "v2_lower", "v2_higher", "n", "mean_v2", "mean_comp", "p",
                    "p_holm"])
        for o in comp:
            w.writerow([o["comparator"], f"{o['geo_ratio']:.4f}", o["n_ratio"], o["v2_lower"], o["v2_higher"], o["n"],
                        f"{o['mean_v2']:.5f}", f"{o['mean_comp']:.5f}", f"{o['p']:.5f}", f"{o['p_holm']:.5f}"])
            gr = f"{o['geo_ratio']:.3f}" + (f" ({o['n_ratio']})" if o["n_ratio"] < o["n"] else "")
            fp = lambda x: f"{x:.4f}" if x >= 1e-3 else f"{x:.1e}"
            lines.append(f"| {o['comparator']} | {gr} | {o['v2_lower']} / {o['v2_higher']} de {o['n']} | "
                         f"{o['mean_v2']:.4f} | {o['mean_comp']:.4f} | {fp(o['p'])} | {fp(o['p_holm'])} |")
    with open(os.path.join(TAB, f"ext21_{group}.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    names = list(U.NAMES)
    C = {n: collection_rows(n) for n in names}
    res = {"collections": {n: {k: v for k, v in c.items() if k != "rows"} for n, c in C.items()}, "groups": {}}
    for g, fams in GROUPS.items():
        E = group_effects(C, fams)
        comp = comparisons(E)
        res["groups"][g] = {"effects": E, "comparisons": comp}
        write(g, comp, E, C)
        print(f"\n{g}: {len(E)} collections", flush=True)
        for o in comp:
            print(f"  v2 / {o['comparator']:9s} {o['geo_ratio']:.3f} ({o['n_ratio']})  v2 lower {o['v2_lower']}, higher "
                  f"{o['v2_higher']} of {o['n']}  mean {o['mean_v2']:.4f} vs {o['mean_comp']:.4f}  p {o['p']:.2e}"
                  f"  Holm {o['p_holm']:.2e}", flush=True)
    W = res["groups"]["whole"]["effects"]
    Cl = res["groups"]["clean"]["effects"]
    with open(os.path.join(TAB, "ext21_by_collection.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["collection", "D", "calibrated SHoTClean", "best calibrated", "v2", "calSHoT", "calBest",
                    "lazy_syn", "identity", "v2 precision", "v2 recall", "clean v2", "clean calSHoT", "clean calBest"])
        for n in names:
            c, e = C[n], W[n]
            w.writerow([n, c["D"], c["primary"], c["best"]] + [f"{e[m]:.5f}" for m in
                       ("v2", "calSHoT", "calBest", "lazy_syn", "identity")] + [f"{e['_v2_prec']:.3f}",
                       f"{e['_v2_rec']:.3f}"] + [f"{Cl[n][m]:.5f}" for m in ("v2", "calSHoT", "calBest")])
    rates = {}
    for r_ in ec.RATES1:
        E = {n: {m: float(np.mean([r["err"][m] for r in C[n]["rows"] if r["fam"] in GROUPS["whole"]
                                   and r["rate"] == r_])) for m in ("v2", "calSHoT", "calBest")} for n in names}
        rates[r_] = {m: float(np.exp(np.mean([np.log(E[n]["v2"] / E[n][m]) for n in names]))) for m in
                     ("calSHoT", "calBest")}
    res["whole_by_rate"] = rates
    fams = {}
    for f in GROUPS["whole"]:
        E = {n: {m: float(np.mean([r["err"][m] for r in C[n]["rows"] if r["fam"] == f])) for m in
                 ("v2", "calSHoT", "calBest")} for n in names if any(r["fam"] == f for r in C[n]["rows"])}
        fams[f] = {"n": len(E), **{m: float(np.exp(np.mean([np.log(E[n]["v2"] / E[n][m]) for n in E]))) for m in
                                   ("calSHoT", "calBest")},
                   "v2_lower": int(sum(E[n]["v2"] < E[n]["calSHoT"] for n in E))}
    res["whole_by_family"] = fams
    res["family_effects"] = {f: group_effects(C, [f]) for f in sorted({r["fam"] for n in names for r in C[n]["rows"]})}
    print("whole-row by family:", {k: (v["n"], round(v["calSHoT"], 3), v["v2_lower"]) for k, v in fams.items()}, flush=True)
    res["sec"] = {n: C[n]["sec"] for n in names}
    print("\nwhole-row by rate (geo v2 / calSHoT, v2 / calBest):",
          {k: (round(v["calSHoT"], 3), round(v["calBest"], 3)) for k, v in rates.items()}, flush=True)
    print("failures:", {n: C[n]["fails"] for n in names if C[n]["fails"]}, flush=True)
    os.makedirs(os.path.join(V2RES, "ext21"), exist_ok=True)
    with open(os.path.join(V2RES, "ext21", "tables.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()

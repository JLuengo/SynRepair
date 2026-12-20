"""Compare decisions, training seeds and baselines from external scores and tables.json. Write
ext21/review.json.
Usage: python review_ext21.py"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402
import ext21_common as U  # noqa: E402
import ext21_extra as X21  # noqa: E402
from ext21_tables import holm, nrmse, wilcoxon_exact  # noqa: E402

RES = os.path.join(HERE, "results")
# Published methods and Time-RCD use RES. Model scores and summaries use V2RES.
V2RES = os.environ.get("TSR_V2_RES", RES)
X = os.path.join(V2RES, "ext21u", "extra")
TX = os.path.join(RES, "ext21u", "extra")
OD = os.path.join(RES, "ext21u", "oracle")
GROUPS = {g: set(fs) for g, fs in U.GROUPS.items()}
TAGS = ["v2", "fx_s1", "fx_s2"]
DECS = ["row", "cell", "any", "pass1"]


def load(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None


def compare(E, a, b, names):
    """a against b over the collections: geometric mean of a / b (where both are above zero), means, counts, test"""
    names = [n for n in names if a in E[n] and b in E[n]]
    if not names:
        return None
    pos = [n for n in names if E[n][a] > 0 and E[n][b] > 0]
    d = [E[n][a] - E[n][b] for n in names]
    p, _ = wilcoxon_exact(d)
    lr = {n: np.log(E[n][a] / E[n][b]) for n in pos}
    loo = [float(np.exp(np.mean([lr[x] for x in pos if x != n]))) for n in pos] if len(pos) > 1 else [float("nan")]
    return {"geo": float(np.exp(np.mean(list(lr.values())))) if pos else float("nan"), "loo_min": min(loo),
            "loo_max": max(loo),
            "mean_a": float(np.mean([E[n][a] for n in names])), "mean_b": float(np.mean([E[n][b] for n in names])),
            "lower": int(sum(x < 0 for x in d)), "higher": int(sum(x > 0 for x in d)), "n": len(names), "p": p}


def main():
    T = json.load(open(os.path.join(V2RES, "ext21", "tables.json")))
    names = list(T["collections"])
    tags = [t for t in TAGS if all(os.path.exists(os.path.join(X, f"{t}_{n}.pkl")) for n in names)]
    E = {g: {} for g in GROUPS}
    low = {}
    check = 0.0
    for n in names:
        ext = {t: load(os.path.join(X, f"{t}_{n}.pkl")) for t in tags}
        ham, trc = load(os.path.join(X, f"hampel_{n}.pkl")), load(os.path.join(TX, f"timercd_{n}.pkl"))
        mts = load(os.path.join(X, f"mtsclean_{n}.pkl"))
        keys = set(map(tuple, ext["v2"]["official_keys"]))
        for g, fams in GROUPS.items():
            ks = [k for k in keys if k[3] in fams]
            if not ks:
                continue
            row = {"identity": float(np.mean([ext["v2"]["results"][k]["identity"] for k in ks]))}
            for t in tags:
                for d in DECS:
                    row[f"{t}.{d}"] = float(np.mean([ext[t]["results"][k][d][0] for k in ks]))
            if ham is not None:
                row["hampel"] = float(np.mean([ham["results"][k]["hampel"][0] for k in ks]))
            if trc is not None:
                row["timercd"] = float(np.mean([trc["results"][k]["timercd"][0] for k in ks]))
                row["timercd05"] = float(np.mean([trc["results"][k]["timercd05"][0] for k in ks]))
            if mts is not None:
                row["mtsclean"] = float(np.mean([mts["results"][k]["mtsclean"][0] for k in ks]))
            off = T["groups"][g]["effects"][n]
            for m in ("calSHoT", "calBest", "lazy_syn", "LsGreedy", "B"):
                row[m] = off[m]
            check = max(check, abs(row["v2.row"] / off["v2"] - 1) if off["v2"] > 0 else abs(row["v2.row"]))
            E[g][n] = row
        for k, r in ext["v2"]["results"].items():
            if k[3] in GROUPS["whole"] and (k[4] in (0.002, 0.005, 0.01)):
                x = low.setdefault(n, {}).setdefault(k[4], {"ratio": [], "cnt": np.zeros(3)})
                x["ratio"].append(r["row"][0] / r["identity"])
                x["cnt"] += np.array(r["row"][1:], float)
    out = {"tags": tags, "check_v2_row": check, "models": {}, "decisions": {}, "baselines": {}, "low": {}, "oracle": {}}
    for g in GROUPS:
        nm = sorted(E[g])
        out["models"][g] = {t: {c: compare(E[g], f"{t}.row", c, nm) for c in ("calSHoT", "calBest", "v2.row")} for t in tags}
        out["decisions"][g] = {t: {d: compare(E[g], f"{t}.{d}", f"{t}.row", nm) for d in DECS[1:]} for t in tags}
        out["decisions"][g]["v2_vs_calSHoT"] = {d: compare(E[g], f"v2.{d}", "calSHoT", nm) for d in DECS}
        out["decisions"][g]["v2_vs_lazy"] = {d: compare(E[g], f"v2.{d}", "lazy_syn", nm) for d in DECS}
        bl = {m: compare(E[g], "v2.row", m, nm) for m in ("hampel", "timercd", "timercd05", "mtsclean")}
        ps = [bl[m]["p"] for m in bl if bl[m]]
        for m, a in zip([m for m in bl if bl[m]], holm(ps)):
            bl[m]["p_holm"] = a
        out["baselines"][g] = bl
    for r in (0.002, 0.005, 0.01):
        cols = [low[n][r] for n in low if r in low[n]]
        cnt = sum(c["cnt"] for c in cols)
        out["low"][str(r)] = {"mean_ratio_to_unrepaired": float(np.mean([np.mean(c["ratio"]) for c in cols])),
                              "precision": float(cnt[0] / max(cnt[1], 1)), "recall": float(cnt[0] / max(cnt[2], 1)),
                              "n_collections": len(cols),
                              "by_collection": {n: float(np.mean(low[n][r]["ratio"])) for n in low if r in low[n]}}
    out["effects"] = E
    # every method at the low rates (whole-row families)
    lz = pickle.load(open(os.path.join(RES, "ext21u", "lazy.pkl"), "rb"))["results"]
    LE = {r: {} for r in (0.002, 0.005, 0.01)}
    for n in names:
        sds = U.scales(U.load(n))
        pm = pickle.load(open(os.path.join(RES, "ext21u", "pub", f"{n}.pkl"), "rb"))["results"]
        pl = pickle.load(open(os.path.join(RES, "ext21u", "pub", f"low_{n}.pkl"), "rb"))["results"]
        ext = {t: load(os.path.join(X, f"{t}_{n}.pkl"))["results"] for t in tags}
        ham, trc = load(os.path.join(X, f"hampel_{n}.pkl"))["results"], load(os.path.join(TX, f"timercd_{n}.pkl"))["results"]
        mts = (load(os.path.join(X, f"mtsclean_{n}.pkl")) or {}).get("results", {})
        prim, best = T["collections"][n]["primary"], T["collections"][n]["best"]
        for r in LE:
            ks = [k for k in ext["v2"] if k[3] in GROUPS["whole"] and k[4] == r]
            vals = {}
            for k in ks:
                idn = ext["v2"][k]["identity"]
                L_, s = None, sds[k[2]]
                rowv = {"identity": idn, "hampel": ham[k]["hampel"][0], "timercd": trc[k]["timercd"][0],
                        "timercd05": trc[k]["timercd05"][0], "lazy_syn": nrmse(lz[k]["sse"], lz[k]["L"], s)}
                if k in mts:
                    rowv["mtsclean"] = mts[k]["mtsclean"][0]
                for t in tags:
                    rowv[f"{t}.row"] = ext[t][k]["row"][0]
                q = pl[k] if k in pl else pm[k]
                for m, v in q.items():
                    rowv[m] = nrmse(v["sse"], v["L"], s) if v.get("status", "ok") == "ok" else idn
                rowv["calSHoT"], rowv["calBest"] = rowv[prim], rowv[best]
                for m, v in rowv.items():
                    vals.setdefault(m, []).append(v)
            LE[r][n] = {m: float(np.mean(v)) for m, v in vals.items()}
    out["low_methods"] = {}
    for r, Er in LE.items():
        nm = sorted(Er)
        meths = [m for m in Er[nm[0]] if all(m in Er[x] for x in nm)]
        out["low_methods"][str(r)] = {
            "ratio_to_unrepaired": {m: float(np.mean([Er[x][m] / Er[x]["identity"] for x in nm])) for m in meths},
            "mean": {m: float(np.mean([Er[x][m] for x in nm])) for m in meths},
            "v2_vs": {m: compare(Er, "v2.row", m, nm) for m in meths if m != "v2.row"}, "effects": Er}
    # oracle tuning of the published methods
    for n in names:
        p = os.path.join(OD, f"oracle_{n}.json")
        if not os.path.exists(p):
            continue
        O = json.load(open(p))
        keys = [tuple(k) for k in O["keys"]]
        ident = np.asarray(O["identity"], float)
        v2 = load(os.path.join(X, f"v2_{n}.pkl"))["results"]
        pub = pickle.load(open(os.path.join(RES, "ext21u", "pub", f"{n}.pkl"), "rb"))["results"]
        sds = U.scales(U.load(n))
        U.need(np.allclose(ident, [v2[k]["identity"] for k in keys], rtol=1e-9, atol=0), f"{n}: oracle inputs differ")
        row = {"v2": float(np.mean([v2[k]["row"][0] for k in keys])), "identity": float(np.mean(ident))}

        def off(m):
            """the result of a published method on the same inputs (a failure counts as the unrepaired input)"""
            vals = []
            for k in keys:
                q = pub[k][m]
                vals.append(nrmse(q["sse"], q["L"], sds[k[2]]) if q.get("status", "ok") == "ok" else v2[k]["identity"])
            return float(np.mean(vals))
        prim, best = T["collections"][n]["primary"], T["collections"][n]["best"]
        row["calSHoT"], row["calBest"], row["LsGreedy"] = off(prim), off(best), off("LsGreedy")
        meth = {}
        for m, lst in O["nrmse"].items():
            means = [float(np.mean(np.where(np.isfinite(np.asarray(e, float)), np.asarray(e, float), ident))) for e in lst]
            ci = int(np.argmin(means))
            meth[m] = {"best_cfg": O["configs"][m][ci], "nrmse": means[ci],
                       "failed_inputs": int(sum(int(np.sum(~np.isfinite(np.asarray(e, float)))) for e in lst))}
        row["oracle_by_method"] = meth
        row["crashed"] = O.get("crashed", [])
        row["oracle_best"] = min([v["nrmse"] for v in meth.values()] + [row["LsGreedy"]])
        row["oracle_method"] = min(list(meth) + ["LsGreedy"],
                                   key=lambda m: row["LsGreedy"] if m == "LsGreedy" else meth[m]["nrmse"])
        out["oracle"][n] = row
    if out["oracle"]:
        nm = sorted(out["oracle"])
        out["oracle_summary"] = {c: compare(out["oracle"], "v2", c, nm) for c in ("oracle_best", "calSHoT", "calBest")}
    json.dump(out, open(os.path.join(V2RES, "ext21", "review.json"), "w"), indent=1, default=float)
    print("tags", tags, "check v2 row vs tables.json", f"{check:.1e}")
    for g in GROUPS:
        print(g, {t: (round(x["calSHoT"]["geo"], 3), x["calSHoT"]["lower"], x["calSHoT"]["n"], round(x["calSHoT"]["p"], 4))
                  for t, x in out["models"][g].items() if x["calSHoT"]})
        print(" decisions v2", {d: (round(x["geo"], 3), x["lower"], x["higher"]) for d, x in out["decisions"][g]["v2"].items() if x})
        print(" baselines", {m: (round(x["geo"], 3), x["lower"], x["n"], round(x["p"], 4)) for m, x in out["baselines"][g].items() if x})
    print("low", {r: (round(x["mean_ratio_to_unrepaired"], 3), round(x["precision"], 3), round(x["recall"], 3)) for r, x in out["low"].items()})
    for r, x in out["low_methods"].items():
        print(" low", r, {m: round(v, 3) for m, v in x["ratio_to_unrepaired"].items() if m in ("v2.row", "calSHoT", "lazy_syn", "hampel", "timercd")})
    if out["oracle"]:
        print("oracle", {c: (round(x["geo"], 3), x["lower"], x["n"]) for c, x in out["oracle_summary"].items() if x})


if __name__ == "__main__":
    main()

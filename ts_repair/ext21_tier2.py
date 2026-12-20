"""Summarize burst, held and offset errors from ext21/tables.json in ext21/tier2.json.
Usage: python ext21_tier2.py"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext21_common as U  # noqa: E402
from ext21_tables import V2RES, holm, wilcoxon_exact  # noqa: E402

COMP = ["identity", "lazy_syn", "calSHoT", "calBest"]


def main():
    tab = json.load(open(os.path.join(V2RES, "ext21", "tables.json")))
    summ = {}
    for fam in U.PERSIST:
        f = tab["family_effects"][fam]
        names = sorted(f)
        U.need(len(names) == len(U.NAMES), f"{fam}: {len(names)} collections")
        comp, ps = {}, []
        for m in COMP:
            pos = [n for n in names if f[n]["v2"] > 0 and f[n][m] > 0]
            lr = {n: np.log(f[n]["v2"] / f[n][m]) for n in pos}
            loo = [float(np.exp(np.mean([lr[x] for x in pos if x != n]))) for n in pos]
            p, _ = wilcoxon_exact([f[n]["v2"] - f[n][m] for n in names])
            comp[m] = {"geo_ratio": float(np.exp(np.mean(list(lr.values())))), "loo_min": min(loo), "loo_max": max(loo),
                       "v2_lower": sum(f[n]["v2"] < f[n][m] for n in names), "n": len(names), "p": p,
                       "mean_v2": float(np.mean([f[n]["v2"] for n in names])),
                       "mean_comp": float(np.mean([f[n][m] for n in names]))}
            ps.append(p)
        for m, a in zip(COMP, holm(ps)):
            comp[m]["p_holm"] = a
        summ[fam] = {"collections": names, "comparisons": comp,
                     "v2_prec_mean": float(np.nanmean([f[n]["_v2_prec"] for n in names])),
                     "v2_rec_mean": float(np.nanmean([f[n]["_v2_rec"] for n in names])),
                     "by_collection": {n: {m: f[n][m] for m in ["v2"] + COMP} for n in names}}
        print(fam, {m: (round(c["geo_ratio"], 3), f"{c['v2_lower']}/{c['n']}", round(c["p"], 4)) for m, c in comp.items()},
              "prec/rec", round(summ[fam]["v2_prec_mean"], 3), round(summ[fam]["v2_rec_mean"], 3), flush=True)
    with open(os.path.join(V2RES, "ext21", "tier2.json"), "w") as fh:
        json.dump({"families": summ}, fh, indent=1)


if __name__ == "__main__":
    main()

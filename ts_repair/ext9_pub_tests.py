"""Compare cached multivariate repairs with published methods and write results/ext9_pub/secondary.json.
Usage: python ext9_pub_tests.py"""
import hashlib
import itertools
import json
import os
import pickle
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext9_pub as ep  # noqa: E402

need = e9.need
GROUPS = {"single": list(e9.ONECH), "tier1": list(ec.TIER1) + list(e9.ONECH), "whole": list(ec.TIER1),
          "subset": list(e9.SUBSET), "clean": ["clean"]}
ALPHA = 0.05


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wilcoxon_exact(d):
    """exact two-sided signed-rank test -> p, rank sum of positive effects, rank sum of negative effects, n used
    (as ext9_tests.wilcoxon_exact: zero effects dropped, mid-ranks, enumeration of the 2^n sign patterns)"""
    need(all(np.isfinite(d)), "non-finite effect")
    d = np.asarray([x for x in d if x != 0.0], float)
    n = len(d)
    if n == 0:
        return 1.0, 0.0, 0.0, 0
    ranks = stats.rankdata(np.abs(d))
    wpos, wneg = float(ranks[d > 0].sum()), float(ranks[d < 0].sum())
    centre = ranks.sum() / 2.0
    obs = abs(wpos - centre)
    count = sum(abs(float(np.dot(s, ranks)) - centre) >= obs - 1e-9 for s in itertools.product((0, 1), repeat=n))
    return count / 2 ** n, wpos, wneg, n


def holm(ps):
    """Holm-adjusted p-values, in the order given"""
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        adj[i] = run
    return adj


def ratio(e, ref):
    """effect relative to the mean of the reference method (None if that mean is 0, e.g. clean inputs left unchanged)"""
    d = float(np.mean(ref))
    return e / d if d > 0 else None


def scaled_sse(sse, L, s):
    sse = np.asarray(sse, float)
    need(sse.shape == s.shape and np.isfinite(sse).all(), "squared errors of another width or non-finite")
    return float(np.sqrt(np.sum(sse / s ** 2) / (L * len(s))))


def main():
    out_path = os.path.join(ep.OUT, "secondary.json")
    need(not os.path.exists(out_path), "the secondary result exists")
    fr, fdig = ep.check_freeze()
    names = fr["collections"]
    draw = open(ep.DECISION, "rb").read()
    need(sha(draw) == fr["decision"], "the decision differs from the one recorded in the freeze")
    dec = json.loads(draw)
    need(dec["collections"] == names and dec["freeze_sha256"] == fr["e9_freeze"], "not the decision of the E9 freeze")
    rows, prim, fails = {}, {}, {}
    for name in names:
        raw = open(os.path.join(ep.RES, "ext9", f"{name}.pkl"), "rb").read()
        need(sha(raw) == dec["results_sha256"][name], f"{name}: E9 result differs from the one of the decision")
        e9r = pickle.loads(raw)
        raw = open(os.path.join(ep.OUT, f"{name}.pkl"), "rb").read()
        pub = pickle.loads(raw)
        pm = pub["manifest"]
        need(pm["freeze"] == fdig and pm["collection"] == name and pm["cal"] == fr["cal"][name],
             f"{name}: published result not from this freeze")
        craw = open(ep.cal_path(name), "rb").read()
        need(sha(craw) == fr["cal"][name], f"{name}: calibration differs from the freeze")
        cal = json.loads(craw)
        need(pm["primary_shotclean"] == cal["primary_shotclean"], f"{name}: calibrated SHoTClean differs")
        prim[name] = cal["primary_shotclean"]
        need(set(pub["results"]) == set(e9r["results"]), f"{name}: inputs differ between the two runs")
        s = np.asarray(e9r["manifest"]["spread_calib"], float)
        fails[name] = {m: 0 for m in ep.MULTI}
        rr = []
        for key, r in e9r["results"].items():
            p = pub["results"][key]
            need(set(p) == set(ep.MULTI), f"{name} {key}: methods missing")
            L, dirty = r["v2"]["L"], r["v2"]["dirty_sse"]
            row = {"fam": key[3], "v2": scaled_sse(r["v2"]["sse"], L, s), "SR": scaled_sse(r["SR"]["sse"], L, s)}
            for m in ep.MULTI:
                if p[m]["status"] == "ok":
                    need(p[m]["L"] == L and np.array_equal(p[m]["dirty_sse"], dirty) and p[m]["n_cor"] == r["v2"]["n_cor"],
                         f"{name} {key} {m}: not the input of the E9 run")
                    row[m] = scaled_sse(p[m]["sse"], L, s)
                else:
                    fails[name][m] += 1
                    row[m] = scaled_sse(dirty, L, s)
            row["calSHoT"] = row[prim[name]]
            rr.append(row)
        rows[name] = rr

    def effect(name, a, b, fams):
        v = [r[a] - r[b] for r in rows[name] if r["fam"] in fams]
        need(len(v) > 0, f"{name}: no input of {fams}")
        return float(np.mean(v))

    out = {"collections": names, "freeze_sha256": fdig, "decision_confirmed": dec["confirmed"],
           "calibrated_shotclean": prim, "failures": fails, "rules": {"alpha": ALPHA, "correction": "Holm, two tests"}}
    sec, ps = {}, []
    for g in ("single", "tier1"):
        eff = {n: effect(n, "SR", "calSHoT", GROUPS[g]) for n in names}
        p, wp, wn, k = wilcoxon_exact(list(eff.values()))
        rel = {n: ratio(eff[n], [r["calSHoT"] for r in rows[n] if r["fam"] in GROUPS[g]]) for n in names}
        sec[g] = {"effects": eff, "relative": rel, "p": p, "rank_sum_pos": wp, "rank_sum_neg": wn, "n": k}
        ps.append(p)
    for g, a in zip(("single", "tier1"), holm(ps)):
        sec[g]["p_holm"] = a
        sec[g]["pass"] = bool(a <= ALPHA and sec[g]["rank_sum_neg"] > sec[g]["rank_sum_pos"])
    out["secondary_SR_vs_calibrated_shotclean"] = sec
    desc = {}
    for m in ep.MULTI + ["calSHoT"]:
        for ref in ("SR", "v2"):
            for g in ("single", "whole", "subset", "clean"):
                eff = {n: effect(n, ref, m, GROUPS[g]) for n in names if any(r["fam"] in GROUPS[g] for r in rows[n])}
                if not eff:
                    continue
                p, _, _, k = wilcoxon_exact(list(eff.values()))
                rel = {n: ratio(eff[n], [r[m] for r in rows[n] if r["fam"] in GROUPS[g]]) for n in eff}
                desc[f"{ref}_vs_{m}_{g}"] = {
                    "effects": eff, "relative": rel, "p": p, "n": k, "ref_better": int(sum(v < 0 for v in eff.values())),
                    "old": float(np.mean([eff[n] for n in eff if n in e9.OLD_MV])),
                    "new": float(np.mean([eff[n] for n in eff if n not in e9.OLD_MV]))}
    out["descriptive"] = desc
    with open(out_path, "x") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
    print(json.dumps({"calibrated_shotclean": prim, "failures": fails, "secondary": sec}, indent=1))


if __name__ == "__main__":
    main()

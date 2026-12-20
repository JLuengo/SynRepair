"""Build LaTeX tables in paper/tables from the benchmark, external, trajectory and timing results.
Usage: python make_tables.py"""
import csv
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = HERE
ROOT = os.path.join(HERE, "..", "ts_repair")
R = os.path.join(ROOT, "results")
V2 = os.environ.get("TSR_V2_RES", os.path.join(ROOT, "results_fx0"))
FX = V2 is not None


def rp(*a):
    """Look for model results first, then shared results."""
    if V2 and os.path.exists(os.path.join(V2, *a)):
        return os.path.join(V2, *a)
    return os.path.join(R, *a)


def pt(name):
    """Find a benchmark table in tables_csv or paper/tables."""
    if V2 and os.path.exists(os.path.join(V2, "tables_csv", name)):
        return os.path.join(V2, "tables_csv", name)
    return os.path.join(P, "tables", name)
OUT = os.path.join(HERE, "tables")
DS = {"stock": "Stock", "FRED": "FRED", "CA": "CA", "KPI": "KPI", "exchange": "Exchange", "UCI": "UCI", "PSM": "PSM",
      "Porto": "Porto"}
NAME = {"saugeen": "Saugeen", "silso": "Sunspots", "births": "Births", "pedestrian": "Pedestrian", "metro": "Metro",
        "jena": "Jena", "ett": "ETT", "pamap2": "PAMAP2", "hydraulic": "Hydraulic", "geolife": "GeoLife", "eeg": "EEG",
        "gas": "Gas", "electricity": "Electricity", "metropt": "MetroPT", "incart": "INCART", "bidmc": "BIDMC",
        "gaitpdb": "GaitPDB", "srrl": "SRRL", "smd": "SMD", "ims": "IMS", "geomag": "Geomag"}
RATES = ("0.05", "0.1", "0.15", "0.2", "0.25")
VARIANTS = [("Minimum period (8)", [("pmin4", "4"), ("pmin16", "16")]),
            ("Power ratio of a period (12)", [("ratio6", "6"), ("ratio24", "24")]),
            ("Band of the local median power (8)", [("band4", "4"), ("band16", "16")]),
            ("Winsorization, in $g$ (5)", [("wins2.5", "2.5"), ("wins10", "10")]),
            ("Detrending window ($L/4$)", [("det8", "$L/8$"), ("det2", "$L/2$")]),
            ("Divisor of the scale feature (10)", [("lsg20", "20"), ("lsg5", "5")]),
            ("Floor of $s$, in $g$ ($10^{-3}$)", [("floor5e-4", "$5\\times10^{-4}$"), ("floor2e-3", "$2\\times10^{-3}$")]),
            ("Weight of the auxiliary loss (0.5)", [("val0.25", "0.25"), ("val1", "1")])]


def sci(p):
    if p >= 1e-3:
        return f"{p:.3f}"
    e = math.floor(math.log10(p))
    m = p / 10 ** e
    if round(m, 1) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.1f}\\times10^{{{e}}}$"


def bf(v, fmt, cond):
    return f"\\textbf{{{v:{fmt}}}}" if cond else f"{v:{fmt}}"


def geo(v):
    return float(np.exp(np.mean(np.log(v))))


def best_fmt(vals, prec=3):
    """the values with the smallest one in bold, decided at full precision; values that would print equal without
    being equal get one more decimal, so that the printed values always show the order of the methods"""
    mn = min(vals)
    shown = [f"{v:.{prec}f}" for v in vals]
    out = []
    for i, v in enumerate(vals):
        same = [vals[j] for j in range(len(vals)) if shown[j] == shown[i]]
        txt = f"{v:.{prec + 1}f}" if len(set(same)) > 1 else shown[i]
        out.append(f"\\textbf{{{txt}}}" if v == mn else txt)
    return out


def write(name, lines):
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def leak():
    """Table 3 from ts_repair/results/paper/bench_review.json (review_bench.py, ten seeds): the marks and the leak rule
    under the original protocol, and the leak rule under the truncated protocol (its error over the unrepaired one)"""
    B = json.load(open(rp("paper", "bench_review.json")))["leak"]
    L = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Injected values (\\%)} & \\multicolumn{5}{c}{Leak rule / best published, by error rate}"
         " & Leak rule / & Truncated: \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}",
         "Dataset & Off grid & At an extreme & 0.05 & 0.10 & 0.15 & 0.20 & 0.25 & oracle & rule / input \\\\", "\\midrule"]
    for ds, name in DS.items():
        r, q = B["orig"]["rows"][ds], B["trunc"]["rows"][ds]
        rb = [r[f"best_{float(k)}"] for k in RATES]
        ro = [r[f"oracle_{float(k)}"] for k in RATES]
        rt = [q[f"dirty_{float(k)}"] for k in RATES]
        L.append(f"{name} & {100 * r['off_grid']:.1f} & {100 * r['tie_obs']:.1f} & "
                 + " & ".join(bf(v, ".2f", v < 1) for v in rb)
                 + f" & {min(ro):.2f}--{max(ro):.2f} & {min(rt):.2f}--{max(rt):.2f} \\\\")
    write("tab_leak.tex", L + ["\\bottomrule", "\\end{tabular}"])


def benchmark():
    cells = {(c["variant"], c["dataset"], c["rate"]): c for c in csv.DictReader(open(pt("bench_cells.csv")))}
    L = ["\\begin{tabular}{l" + "r" * 10 + "}", "\\toprule",
         " & \\multicolumn{5}{c}{Original protocol} & \\multicolumn{5}{c}{Truncated protocol} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         "Dataset & " + " & ".join(f"{float(r):.2f}" for r in RATES * 2) + " \\\\", "\\midrule"]
    for ds, name in DS.items():
        vals = [float(cells[(var, ds, r)]["v2"]) / float(cells[(var, ds, r)]["best_published"])
                for var in ("orig", "trunc") for r in RATES]
        # a ratio that rounds to 1.00 is shown with three decimals, so that a loss or a win never looks like a tie
        L.append(f"{name} & " + " & ".join(bf(v, ".3f" if f"{v:.2f}" == "1.00" else ".2f", v < 1) for v in vals) + " \\\\")
    write("tab_benchmark.tex", L + ["\\bottomrule", "\\end{tabular}"])
    bt = json.load(open(pt("bench_tests.json")))
    dl = json.load(open(rp("paper", "bench_review.json")))["dataset_level"]   # exact signed-rank tests over the datasets
    rk = {v: bt[v]["friedman"]["avg_rank"] for v in ("orig", "trunc")}
    L = ["\\begin{tabular}{lrrrrrrrrrr}", "\\toprule",
         " & \\multicolumn{5}{c}{Original protocol} & \\multicolumn{5}{c}{Truncated protocol} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
         "Method & Rank & Ratio & Cells & Datasets & $p_{\\mathrm{Holm}}$ & Rank & Ratio & Cells & Datasets & $p_{\\mathrm{Holm}}$ \\\\",
         "\\midrule", f"\\ours{{}} & {rk['orig']['v2']:.2f} & -- & -- & -- & -- & {rk['trunc']['v2']:.2f} & -- & -- & -- & -- \\\\"]
    for m in sorted([m for m in rk["orig"] if m != "v2"], key=lambda m: rk["orig"][m]):
        c = []
        for var in ("orig", "trunc"):
            v, d = bt[var]["vs_method"][m], dl[var][m]
            c += [f"{rk[var][m]:.2f}", f"{v['geo_ratio']:.3f}", f"{v['cells_v2_better']}", f"{d['datasets_lower']}",
                  sci(d["p_holm"])]
        L.append(f"{m} & " + " & ".join(c) + " \\\\")
    write("tab_benchtests.tex", L + ["\\bottomrule", "\\end{tabular}"])


def external():
    T = json.load(open(rp("ext21", "tables.json")))
    W, C = T["groups"]["whole"]["effects"], T["collections"]
    names = sorted(NAME, key=lambda n: NAME[n].lower())          # one protocol for the 21 collections (no groups)
    L = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         " & & \\multicolumn{3}{c}{NRMSE} & \\multicolumn{2}{c}{\\ours{}} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}",
         "Collection & Unrepaired & Calibrated SHoTClean & Fixed rule & \\ours{} & Precision & Recall \\\\", "\\midrule"]
    for n in names:
        e = W[n]
        fs, ff, fp = best_fmt([e["calSHoT"], e["lazy_syn"], e["v2"]])
        L.append(f"{NAME[n]} & {e['identity']:.3f} & {fs} ({C[n]['primary']}) & {ff} & {fp} & "
                 f"{e['_v2_prec']:.3f} & {e['_v2_rec']:.3f} \\\\")
    write("tab_external.tex", L + ["\\bottomrule", "\\end{tabular}"])
    comp = {o["comparator"]: dict(o) for o in T["groups"]["whole"]["comparisons"]}
    rv = json.load(open(rp("ext21", "review.json")))              # review_ext21.py
    for k in ("hampel", "timercd", "timercd05", "mtsclean"):
        b = rv["baselines"]["whole"][k]
        comp[k] = {"mean_comp": b["mean_b"], "geo_ratio": b["geo"], "v2_lower": b["lower"], "p": b["p"]}
    lab = [("calSHoT", "Calibrated SHoTClean"), ("calBest", "Best calibrated method"), ("B", "SHoTClean-B"),
           ("S", "SHoTClean-S"), ("P", "SHoTClean-P"), ("C", "SHoTClean-C"), ("LsGreedy", "LsGreedy"), ("MTCSC", "MTCSC"),
           ("SCREEN", "SCREEN"), ("SpeedAcc", "SpeedAcc"), ("EWMA", "EWMA"), ("timercd", "Time-RCD (calibrated threshold)"),
           ("timercd05", "Time-RCD (threshold 0.5)"), ("hampel", "Hampel filter"), ("mtsclean", "MTSClean"),
           ("lazy_syn", "Fixed rule"),
           ("identity", "Unrepaired input")]
    # mean NRMSE of every comparator on the other mechanisms (single channel, subset of channels, clean inputs)
    other = {}
    for g in ("single", "subset", "clean"):
        oc = {o["comparator"]: o for o in T["groups"][g]["comparisons"]}
        other[g] = {k: oc[k]["mean_comp"] for k in oc}
        other[g].update({k: rv["baselines"][g][k]["mean_b"] for k in ("hampel", "timercd", "timercd05", "mtsclean")})
        other[g]["v2"] = oc["calSHoT"]["mean_v2"]
    keys = [k for k, _ in lab if k in comp]
    order = sorted(range(len(keys)), key=lambda i: comp[keys[i]]["p"])      # Holm over every comparator of the table
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(keys) - r) * comp[keys[i]]["p"]))
        comp[keys[i]]["p_holm_all"] = run
    oth = lambda k: " & ".join(f"{other[g][k]:.3f}" if k in other[g] else "--" for g in ("single", "subset", "clean"))
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Whole row (21 collections)} & \\multicolumn{3}{c}{Mean NRMSE} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
         "Method & NRMSE & Ratio & Lower & $p_{\\mathrm{Holm}}$ & Single (16) & Subset (14) & Clean (21) \\\\", "\\midrule",
         f"\\ours{{}} & {comp['calSHoT']['mean_v2']:.3f} & -- & -- & -- & {oth('v2')} \\\\", "\\addlinespace"]
    for k, name in lab:
        if k in ("timercd", "lazy_syn"):
            L.append("\\addlinespace")
        if k not in comp:                      # SHoTClean-C needs at least two channels
            L.append(f"{name} & -- & -- & -- & -- & {oth(k)} \\\\")
            continue
        o = comp[k]
        L.append(f"{name} & {o['mean_comp']:.3f} & {o['geo_ratio']:.3f} & {o['v2_lower']} & {sci(o['p_holm_all'])} & {oth(k)} \\\\")
    write("tab_extsummary.tex", L + ["\\bottomrule", "\\end{tabular}"])


def outside():
    T = json.load(open(rp("ext21", "tables.json")))
    G = T["groups"]
    names = list(NAME)

    def cells(kind, n, unrepaired):
        e = G[kind]["effects"].get(n)
        if e is None:
            return ["--"] * (4 if unrepaired else 3)
        return ([f"{e['identity']:.3f}"] if unrepaired else []) + best_fmt([e["calSHoT"], e["lazy_syn"], e["v2"]])

    head = "Unrepaired & SHoTClean & Fixed rule & \\ours{}"
    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Single channel} & \\multicolumn{4}{c}{Subset of channels} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}", f"Collection & {head} & {head} \\\\", "\\midrule"]
    for n in sorted(G["single"]["effects"], key=lambda n: NAME[n].lower()):          # every multivariate collection
        L.append(f"{NAME[n]} & " + " & ".join(cells("single", n, True) + cells("subset", n, True)) + " \\\\")
    write("tab_outside.tex", L + ["\\bottomrule", "\\end{tabular}"])

    head = "Collection & SHoTClean & Fixed rule & \\ours{}"
    line = lambda n: " & ".join([NAME[n]] + cells("clean", n, False))
    alpha = sorted(names, key=lambda n: NAME[n].lower())                  # one protocol for the 21 collections
    half = (len(alpha) + 1) // 2
    left, right = [line(n) for n in alpha[:half]], [line(n) for n in alpha[half:]]
    right += [" &  &  & "] * (len(left) - len(right))
    L = ["\\begin{tabular}{lrrr@{\\hskip 2.5em}lrrr}", "\\toprule", f"{head} & {head} \\\\", "\\midrule"]
    L += [f"{a} & {b} \\\\" for a, b in zip(left, right)]
    write("tab_clean.tex", L + ["\\bottomrule", "\\end{tabular}"])


def prior():
    c = json.load(open(rp("dev_v2d", "compare.json")))
    b, e = c["bench"], c["u21"]
    S1, S0, S2, PRE = "fx_s1", "fx_s0", "fx_s2", "f"
    cells = lambda var, tag: b[var]["v2_official"] if tag == "v2" else b[var][tag]["cells"]
    br = lambda var, tag: geo([cells(var, tag)[k] / cells(var, S1)[k] for k in cells(var, S1)])

    def row(lab, t):
        g, lo, hi = ext_ratio(e, t, S1)
        return (f"{lab} & {br('orig', t):.3f} & {br('trunc', t):.3f} & {g:.3f} & {lo:.3f}--{hi:.3f} & "
                f"{e[t]['mean_clean']:.4f} \\\\")
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Benchmark} & \\multicolumn{3}{c}{External collections} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
         "Generator & Original & Truncated & Whole row & One left out & Clean \\\\", "\\midrule",
         f"Complete, seed 1 & 1 & 1 & 1 & -- & {e[S1]['mean_clean']:.4f} \\\\", "\\addlinespace"]
    for tag, lab in (("p_nopeaks", "Without legitimate peaks"), ("p_nobursts", "Without bursts of errors"),
                     ("p_nouniform", "Without uniform errors"), ("p_noquant", "Without quantization"),
                     ("p_ar1", "Only stationary autoregressive")):
        L.append(row(lab, PRE + tag))
    write("tab_prior.tex", L + ["\\bottomrule", "\\end{tabular}"])


PUBNAME = {"MTCSC": "MTCSC", "SCREEN": "SCREEN", "SpeedAcc": "SpeedAcc", "EWMA": "EWMA", "LsGreedy": "LsGreedy",
           "P": "SHoTClean-P", "B": "SHoTClean-B", "S": "SHoTClean-S", "C": "SHoTClean-C"}


def persistent():
    T = json.load(open(rp("ext21", "tier2.json")))           # the 21 collections, same calibration as every family
    F = T["families"]
    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Mean NRMSE} & \\multicolumn{3}{c}{\\ours{} against SHoTClean} & \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}",
         "Mechanism & Unrepaired & SHoTClean & Fixed rule & \\ours{} & Ratio & Lower & $p_{\\mathrm{Holm}}$ & Recall \\\\", "\\midrule"]
    for fam, lab in (("burst", "Bursts of 2--5 steps"), ("held5", "Held values, 5 steps"), ("held20", "Held values, 20 steps"),
                     ("offset5", "Offsets, 5 steps"), ("offset20", "Offsets, 20 steps")):
        c = F[fam]["comparisons"]
        vals = [c["calSHoT"]["mean_comp"], c["lazy_syn"]["mean_comp"], c["calSHoT"]["mean_v2"]]
        cells = [f"{c['identity']['mean_comp']:.3f}"] + best_fmt(vals)
        k = c["calSHoT"]
        rec = F[fam]["v2_rec_mean"]
        cells += [f"{k['geo_ratio']:.3f}", f"{k['v2_lower']}/{k['n']}", sci(k["p_holm"]),
                  f"{rec:.2f}" if rec >= 0.005 else "$<$0.01"]
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    write("tab_persistent.tex", L + ["\\bottomrule", "\\end{tabular}"])


def real():
    srcs = [("gpswalk", "GPS-Walk")] + [(f"nclt_{s}", f"NCLT {s}") for s in ("2012-01-08", "2012-03-17", "2012-09-28", "2013-04-05")]
    L = ["\\begin{tabular}{lrrrll}", "\\toprule",
         "Source & Erroneous points & Unrepaired & \\ours{} & Calibrated SHoTClean & Best calibrated method \\\\", "\\midrule"]
    for key, lab in srcs:
        ld = lambda m: json.load(open(rp("ext", f"real_{key}_{m}.json")))
        v2, pub, simp = ld("v2")["v2"], ld("pub"), ld("simple")
        cal = {k[:-4]: v for k, v in pub.items() if k.endswith("_cal") and isinstance(v, dict)}
        prim, best = pub["primary_shotclean_cal"], min(cal, key=lambda m: cal[m]["cal_rmse"])
        L.append(f"{lab} & {v2['n_dirty_rows']:,} & {simp['identity']['rmse']:.3f} & {v2['rmse']:.3f} & "
                 f"{cal[prim]['rmse']:.3f} ({PUBNAME[prim]}) & {cal[best]['rmse']:.3f} ({PUBNAME[best]}) \\\\")
    write("tab_real.tex", L + ["\\bottomrule", "\\end{tabular}"])


def cost():
    D = os.path.join(R, "ext21u", "timing")
    pub, t1, t8 = (json.load(open(os.path.join(D, f))) for f in ("pub.json", "v2_t1.json", "v2_t8.json"))
    names = sorted(pub["collections"], key=lambda n: NAME[n].lower())
    lab = [("MTCSC", "MTCSC"), ("SCREEN", "SCREEN"), ("SpeedAcc", "SpeedAcc"), ("EWMA", "EWMA"), ("LsGreedy", "LsGreedy"),
           ("B", "SHoTClean-B"), ("S", "SHoTClean-S"), ("P", "SHoTClean-P"), ("C", "SHoTClean-C")]
    med = lambda v: float(np.median(v)) if isinstance(v, list) else float("nan")
    cols = {m: {n: med(pub["collections"][n]["sec"].get(m)) for n in names} for m, _ in lab}
    cols["cpu1"] = {n: med(t1["collections"][n]["sec"]["cpu"]) for n in names}
    cols["cpu8"] = {n: med(t8["collections"][n]["sec"]["cpu"]) for n in names}
    cols["gpu"] = {n: med(t1["collections"][n]["sec"]["cuda"]) for n in names}
    keys = [m for m, _ in lab] + ["cpu1", "cpu8", "gpu"]
    names_k = dict(lab) | {"cpu1": "\\ours{}, CPU, 1 thread", "cpu8": "\\ours{}, CPU, 8 threads", "gpu": "\\ours{}, GPU"}
    L = ["\\begin{tabular}{lrrrr}", "\\toprule", "Method & Collections & Minimum & Median & Maximum \\\\", "\\midrule"]
    for k in keys:
        v = [cols[k][n] for n in names if np.isfinite(cols[k][n])]
        if k == "cpu1":
            L.append("\\addlinespace")
        L.append(f"{names_k[k]} & {len(v)} & {min(v):.2f} & {float(np.median(v)):.2f} & {max(v):.2f} \\\\")
    write("tab_cost.tex", L + ["\\bottomrule", "\\end{tabular}"])


def ext_ratio(e, tag, ref, group="whole"):
    """geometric mean over the 21 collections of the error of tag divided by that of ref, and its range when each
    collection is left out in turn"""
    lr = {k: math.log(e[tag][group][k] / e[ref][group][k]) for k in e[ref][group]}
    loo = [math.exp(np.mean([v for x, v in lr.items() if x != k])) for k in lr]
    return math.exp(np.mean(list(lr.values()))), min(loo), max(loo)


def sensitivity():
    c = json.load(open(rp("dev_v2d", "compare.json")))
    b, e = c["bench"], c["u21"]
    S1, S0, S2, PRE = "fx_s1", "fx_s0", "fx_s2", "fb_"
    cells = lambda var, tag: b[var]["v2_official"] if tag == "v2" else b[var][tag]["cells"]
    br = lambda var, tag: geo([cells(var, tag)[k] / cells(var, S1)[k] for k in cells(var, S1)])

    def row(lab, val, t):
        g, lo, hi = ext_ratio(e, t, S1)
        return (f"{lab} & {val} & {br('orig', t):.3f} & {br('trunc', t):.3f} & {g:.3f} & {lo:.3f}--{hi:.3f} & "
                f"{e[t]['mean_clean']:.4f} \\\\")
    L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         " & & \\multicolumn{2}{c}{Benchmark} & \\multicolumn{3}{c}{External collections} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
         "Constant (value in \\ours{}) & Variant & Original & Truncated & Whole row & One left out & Clean \\\\",
         "\\midrule",
         f"Unchanged constants & Seed 1 & 1 & 1 & 1 & -- & {e[S1]['mean_clean']:.4f} \\\\",
         row("", "Seed 0", S0), row("", "Seed 2", S2), "\\addlinespace"]
    for lab, vs in VARIANTS:
        for i, (tag, val) in enumerate(vs):
            L.append(row(lab if i == 0 else "", val, PRE + tag))
    write("tab_sensitivity.tex", L + ["\\bottomrule", "\\end{tabular}"])


def decisions():
    """decisions of the detector from the same logits (bench_extra.py / review_bench.py on the benchmark, ext21_extra.py /
    review_ext21.py on the external collections), with two published methods as references"""
    B = json.load(open(rp("paper", "bench_review.json")))["abl"]
    E = json.load(open(rp("ext21", "review.json")))["effects"]
    mean = lambda g, k: float(np.mean([E[g][n][k] for n in E[g]]))
    G = ("whole", "single", "subset", "persistent", "clean")
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Benchmark (ratio)} & \\multicolumn{5}{c}{External collections (mean NRMSE)} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}",
         "Decision & Original & Truncated & Whole row & Single channel & Channel subset & Persistent & Clean \\\\",
         "\\midrule"]
    for d, lab in (("row", "Mean logit of the row (\\ours{})"), ("cell", "Each channel on its own"),
                   ("any", "Any channel of the row"), ("pass1", "First pass only"),
                   ("value", "Value estimate instead of interpolation")):
        b = [f"{B[v]['v2'][d]['geo_vs_row']:.3f}" for v in ("orig", "trunc")]
        e = [f"{mean(g, 'v2.' + d):.3f}" for g in G] if d != "value" else ["--"] * len(G)
        L.append(f"{lab} & " + " & ".join(b + e) + " \\\\")
    L.append("\\addlinespace")
    for k, lab in (("calSHoT", "Calibrated SHoTClean"), ("LsGreedy", "LsGreedy")):
        L.append(f"{lab} & -- & -- & " + " & ".join(f"{mean(g, k):.3f}" for g in G) + " \\\\")
    write("tab_decisions.tex", L + ["\\bottomrule", "\\end{tabular}"])


def seeds():
    """the model of the paper (seed 0) and its retrainings with seeds 1 and 2 on every evaluation"""
    B = json.load(open(rp("paper", "bench_review.json")))["abl"]
    rv = json.load(open(rp("ext21", "review.json")))
    M, E = rv["models"], rv["effects"]["clean"]
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Original protocol} & \\multicolumn{2}{c}{Truncated protocol} & "
         "\\multicolumn{2}{c}{External, whole row} & Clean \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}",
         "Seed & Ratio & Cells & Ratio & Cells & Ratio & Collections & NRMSE \\\\", "\\midrule"]
    for t, lab in (("v2", "0 (\\ours{})"), ("fx_s1", "1"), ("fx_s2", "2")):
        c = []
        for v in ("orig", "trunc"):
            a = B[v][t]["row"]
            c += [f"{a['geo_vs_best']:.3f}", f"{a['wins_vs_best']}/{a['n']}"]
        w = M["whole"][t]["calSHoT"]
        c += [f"{w['geo']:.3f}", f"{w['lower']}/{w['n']}", f"{np.mean([E[n][t + '.row'] for n in E]):.4f}"]
        L.append(" & ".join([lab] + c) + " \\\\")
    write("tab_seeds.tex", L + ["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    leak()
    benchmark()
    external()
    outside()
    persistent()
    real()
    sensitivity()
    prior()
    cost()
    decisions()
    seeds()

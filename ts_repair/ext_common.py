"""Load prepared episodes, inject errors from a specified seed and return repair metrics.
Usage: import ext_common"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from icl_eval_loaders import grid_decimals  # noqa: E402

COLLS = ["saugeen", "silso", "births", "pedestrian", "metro", "jena", "ett", "pamap2", "hydraulic", "geolife"]
TIER1 = ["range", "spread3", "spread1", "donor", "shot"]
ONECH = ["range_1ch", "spread3_1ch", "donor_1ch"]
TIER2 = ["burst", "held5", "held20", "offset5", "offset20"]
RATES1 = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25]
RATES2 = [0.05, 0.15, 0.25]
FAM_ID = {f: i for i, f in enumerate(TIER1 + ONECH + TIER2 + ["clean"])}
MIN_IDX = 100


def load(root, name):
    z = np.load(os.path.join(root, "clean", f"{name}.npz"))
    out = {"calib": [], "test": [], "t_calib": [], "t_test": []}
    for sp in ("calib", "test"):
        i = 0
        while f"{sp}_{i}" in z:
            out[sp].append(z[f"{sp}_{i}"].astype(float))
            out[f"t_{sp}"].append(z[f"t_{sp}_{i}"].astype(float))
            i += 1
    return out


def spread(T):
    s = (np.percentile(T, 75, 0) - np.percentile(T, 25, 0)) / 1.349
    s = np.where(s > 0, s, T.std(0))
    return np.where(s > 0, s, 1.0)


def shot_applicable(T):
    return bool((T.min(0) >= 0).all() and (T.mean(0) <= 5 * spread(T)).all())


def families(eps):
    """Tier-1 families of a collection (eps: its test episodes); the SHoTClean family only if every episode qualifies"""
    D = eps[0].shape[1]
    fam = [f for f in TIER1 if f != "shot" or all(shot_applicable(T) for T in eps)]
    return fam + (ONECH if D > 1 else [])


def quantise(v, dec):
    return np.round(v, dec) if dec < 8 else v


def _positions(rng, L, n):
    return np.sort(rng.choice(np.arange(MIN_IDX, L), size=n, replace=False))


def _runs(rng, L, n, lens):
    """non-overlapping runs (separated by >= 1 clean step) covering about n steps; lens: callable -> run length"""
    taken = np.zeros(L, bool)
    starts, tries = [], 0
    while taken.sum() < n and tries < 100000:
        tries += 1
        ln = int(lens())
        a = int(rng.integers(MIN_IDX, L - ln))
        if taken[max(0, a - 1):a + ln + 1].any():
            continue
        taken[a:a + ln] = True
        starts.append((a, ln))
    return sorted(starts)


def make_input(name, sp, ep, T, fam, rate, seed):
    """-> dirty X (L x D), cell mask M (X != T)"""
    L, D = T.shape
    X = T.copy()
    if fam == "clean" or rate == 0:
        return X, np.zeros_like(X, bool)
    rng = np.random.default_rng([COLLS.index(name), 0 if sp == "test" else 1, ep, FAM_ID[fam], int(round(rate * 1000)),
                                 seed])
    dec = [grid_decimals(T[:, d]) for d in range(D)]
    s = spread(T)
    lo, hi = T.min(0), T.max(0)
    n = max(1, int(round(rate * L)))
    base = fam.replace("_1ch", "")
    if fam in TIER1 or fam in ONECH:
        pos = _positions(rng, L, n)
        if base == "range":
            new = lo + rng.random((n, D)) * (hi - lo)
        elif base == "spread3":
            new = T[pos] + rng.normal(0, 1, (n, D)) * 3 * s
        elif base == "spread1":
            new = T[pos] + rng.normal(0, 1, (n, D)) * s
        elif base == "donor":
            src = rng.integers(0, L - 1, n)
            src = src + (src >= pos)                     # a different time step
            new = T[src]
        elif base == "shot":
            new = np.clip(T[pos] + rng.normal(0, 1, (n, D)) * np.abs(0.3 * T.mean(0)), lo, hi)
        new = np.column_stack([quantise(new[:, d], dec[d]) for d in range(D)])
        if fam.endswith("_1ch"):
            ch = rng.integers(0, D, n)
            X[pos, ch] = new[np.arange(n), ch]
        else:
            X[pos] = new
    else:
        if fam == "burst":
            runs = _runs(rng, L, n, lambda: rng.integers(2, 6))
        else:
            ln = 5 if fam.endswith("5") else 20
            runs = _runs(rng, L, n, lambda: ln)
        for a, ln in runs:
            if fam == "burst":
                new = T[a:a + ln] + rng.normal(0, 1, (ln, D)) * 3 * s
            elif fam.startswith("held"):
                new = np.repeat(T[a - 1:a], ln, 0)
            else:
                new = T[a:a + ln] + (1 if rng.random() < 0.5 else -1) * 3 * s
            X[a:a + ln] = np.column_stack([quantise(new[:, d], dec[d]) for d in range(D)])
    return X, X != T


def inputs(name, data, tier, split="test"):
    """list of (key, T, t) for one collection; key = (name, split, ep, fam, rate, seed)"""
    out = []
    fams = families(data["test"])
    for ep, (T, t) in enumerate(zip(data[split], data[f"t_{split}"])):
        if tier == 1:
            out.append(((name, split, ep, "clean", 0.0, 0), T, t))
            for fam in fams:
                for r in RATES1:
                    for sd in range(1, 11):
                        out.append(((name, split, ep, fam, r, sd), T, t))
        else:
            for fam in TIER2:
                for r in RATES2:
                    for sd in range(1, 6):
                        out.append(((name, split, ep, fam, r, sd), T, t))
    return out


def metrics(Y, X, T, M):
    """per-channel squared-error sums of the repair Y: total, on corrupted cells, on healthy cells; dirty SSE on corrupted
    cells; counts of corrupted, changed and correctly changed cells"""
    E = (Y - T) ** 2
    ch = Y != X
    return {"sse": E.sum(0).tolist(), "sse_cor": (E * M).sum(0).tolist(), "sse_ok": (E * ~M).sum(0).tolist(),
            "dirty_sse": ((X - T) ** 2).sum(0).tolist(), "n_cor": M.sum(0).tolist(), "n_chg": ch.sum(0).tolist(),
            "n_tp": (ch & M).sum(0).tolist(), "L": int(len(T))}

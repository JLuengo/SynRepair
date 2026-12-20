"""Load multivariate episodes and generate whole-row, single-channel and channel-subset errors in memory.
Usage: import ext9_common"""
import hashlib
import io
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_common as ec  # noqa: E402
from icl_eval_loaders import grid_decimals  # noqa: E402

OLD_MV = ["jena", "ett", "pamap2", "hydraulic", "geolife"]
NEW = ["eeg", "gas", "electricity", "metropt"]
SUBSET = ["range_sub", "spread3_sub", "donor_sub"]
ONECH = list(ec.ONECH)
FAM_ID = {**ec.FAM_ID, **{f: len(ec.FAM_ID) + i for i, f in enumerate(SUBSET)}}
SEEDS = list(range(6, 11))
RATES = list(ec.RATES1)


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def counted(man):
    """Return the selected multivariate collections in input-generation order."""
    return OLD_MV + [n for n in NEW if man.get(n, {}).get("counted", False)]


def collections(new_root):
    return counted(json.load(open(os.path.join(new_root, "clean", "manifest.json")))["collections"])


def data_path(name, old_root, new_root):
    return os.path.join(old_root if name in ec.COLLS else new_root, "clean", f"{name}.npz")


def data_files(name, old_root, new_root):
    """{key: path} of the files a collection is read from"""
    f = {f"{'ext' if name in ec.COLLS else 'ext9'}/{name}": data_path(name, old_root, new_root)}
    if name == "geolife":
        f["ext9/geolife_calib"] = os.path.join(new_root, "clean", "geolife_calib.npz")
    return f


def load(name, old_root, new_root):
    return load_raw(name, old_root, new_root)[1]


def _parse(raw):
    z = np.load(io.BytesIO(raw))
    out = {"calib": [], "test": [], "t_calib": [], "t_test": []}
    for sp in ("calib", "test"):
        i = 0
        while f"{sp}_{i}" in z:
            out[sp].append(z[f"{sp}_{i}"].astype(float))
            out[f"t_{sp}"].append(z[f"t_{sp}_{i}"].astype(float))
            i += 1
    d = 0
    lev = []
    while f"levels_{d}" in z:
        lev.append(np.asarray(z[f"levels_{d}"], float))
        d += 1
    out["levels"] = lev or None
    return out


def load_raw(name, old_root, new_root):
    """-> {key: SHA-256 of the bytes read}, and, parsed from those bytes, the structure of ext_common.load plus
    "levels" (per-channel sensor levels or None); geolife's calibration part comes from geolife_calib.npz"""
    files = data_files(name, old_root, new_root)
    raws = {k: open(p, "rb").read() for k, p in files.items()}
    data = _parse(raws[next(iter(files))])
    if name == "geolife":
        cal = _parse(raws["ext9/geolife_calib"])
        data["calib"], data["t_calib"] = cal["calib"], cal["t_calib"]
    return {k: hashlib.sha256(v).hexdigest() for k, v in raws.items()}, data


def snap(v, lv):
    """nearest level of the sorted array lv for every value of v"""
    i = np.clip(np.searchsorted(lv, v), 1, len(lv) - 1)
    lo, hi = lv[i - 1], lv[i]
    return np.where(np.abs(v - lo) <= np.abs(hi - v), lo, hi)


def expected_keys(name, data):
    """the keys of every input of a collection (inputs), as a set"""
    return {k for k, _, _ in inputs(name, data)}


def coll_index(name):
    return ec.COLLS.index(name) if name in ec.COLLS else 100 + NEW.index(name)


def families(eps):
    D = eps[0].shape[1]
    return ec.families(eps) + (SUBSET if D >= 4 else [])


def subset_bounds(D):
    lo = max(2, math.ceil(D / 4))
    return lo, max(lo, D // 2)


def generate(cidx, sp, ep, T, fam, rate, seed, levels=None):
    """ext_common.make_input for the Tier-1 families, with the collection index given, plus the subset families;
    levels: per-channel sorted sensor levels (injected values snapped to them) or None (decimal grid)"""
    L, D = T.shape
    X = T.copy()
    if fam == "clean" or rate == 0:
        return X, np.zeros_like(X, bool)
    rng = np.random.default_rng([cidx, 0 if sp == "test" else 1, ep, FAM_ID[fam], int(round(rate * 1000)), seed])
    dec = [grid_decimals(T[:, d]) for d in range(D)]
    s = ec.spread(T)
    lo, hi = T.min(0), T.max(0)
    n = max(1, int(round(rate * L)))
    base = fam.replace("_1ch", "").replace("_sub", "")
    need(fam in ec.TIER1 or fam in ONECH or fam in SUBSET, f"family {fam} is not generated here")
    pos = ec._positions(rng, L, n)
    if base == "range":
        new = lo + rng.random((n, D)) * (hi - lo)
    elif base == "spread3":
        new = T[pos] + rng.normal(0, 1, (n, D)) * 3 * s
    elif base == "spread1":
        new = T[pos] + rng.normal(0, 1, (n, D)) * s
    elif base == "donor":
        src = rng.integers(0, L - 1, n)
        src = src + (src >= pos)                         # a different time step
        new = T[src]
    else:
        new = np.clip(T[pos] + rng.normal(0, 1, (n, D)) * np.abs(0.3 * T.mean(0)), lo, hi)
    if levels is None:
        new = np.column_stack([ec.quantise(new[:, d], dec[d]) for d in range(D)])
    elif base != "donor":                                # donor values are observed values: kept as they are
        need(len(levels) == D and all(len(lv) > 0 for lv in levels), "one non-empty level set per channel")
        new = np.column_stack([snap(new[:, d], levels[d]) for d in range(D)])
    if fam.endswith("_1ch"):
        ch = rng.integers(0, D, n)
        X[pos, ch] = new[np.arange(n), ch]
    elif fam.endswith("_sub"):
        need(D >= 4, "the subset families need at least four channels")
        klo, khi = subset_bounds(D)
        for i, p in enumerate(pos):
            ch = rng.permutation(D)[:int(rng.integers(klo, khi + 1))]
            X[p, ch] = new[i, ch]
    else:
        X[pos] = new
    return X, X != T


def make_input(name, sp, ep, T, fam, rate, seed, levels=None):
    """-> dirty X (L x D), cell mask M (X != T); levels: data["levels"] of the collection"""
    if name in ec.COLLS and fam in ec.FAM_ID:
        need(levels is None, "the first external set has no sensor levels")
        return ec.make_input(name, sp, ep, T, fam, rate, seed)
    return generate(coll_index(name), sp, ep, T, fam, rate, seed, levels)


def inputs(name, data, split="test"):
    """list of (key, T, t); key = (name, split, ep, fam, rate, seed); the clean input has rate 0 and seed 0"""
    out = []
    fams = families(data["test"])
    for ep, (T, t) in enumerate(zip(data[split], data[f"t_{split}"])):
        out.append(((name, split, ep, "clean", 0.0, 0), T, t))
        for fam in fams:
            for r in RATES:
                for sd in SEEDS:
                    out.append(((name, split, ep, fam, r, sd), T, t))
    return out

"""Load the 21 external collections and generate calibration and test inputs. Provide channel scales and
NRMSE.
Usage: import ext21_common"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402

EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")
RES = os.path.join(HERE, "results")
UNIV = ["saugeen", "silso", "births", "pedestrian", "metro"]
E10 = ["incart", "bidmc", "gaitpdb", "srrl", "smd", "ims", "geomag"]
NAMES = UNIV + list(e9.OLD_MV) + list(e9.NEW) + E10
WHOLE, SINGLE, SUBSET, PERSIST = list(ec.TIER1), list(e9.ONECH), list(e9.SUBSET), list(ec.TIER2)
GROUPS = {"whole": WHOLE, "single": SINGLE, "subset": SUBSET, "persistent": PERSIST, "clean": ["clean"]}
RATES = list(ec.RATES1)
SEEDS = list(range(6, 11))
LOW = [0.002, 0.005]
CAL_RATES, CAL_SEED, CAL_LEN = (0.05, 0.25), 1, 2000
need = e9.need


def group(fam):
    return next(g for g, fs in GROUPS.items() if fam in fs)


def load(name):
    need(name in NAMES, f"{name}: not one of the 21 collections")
    return e10.load(name) if name in E10 else e9.load(name, EXT1, EXT9)


def coll_index(name):
    return 200 + e10.ORDER.index(name) if name in E10 else e9.coll_index(name)


def families(data):
    """the families of a collection (data: its loaded structure); the test episodes decide which apply"""
    return e9.families(data["test"]) + PERSIST


def _persistent(name, sp, ep, T, fam, rate, seed, levels):
    """the persistent families of ext_common.make_input with the collection index of coll_index"""
    if name in ec.COLLS:
        need(levels is None, "the first external set has no sensor levels")
        return ec.make_input(name, sp, ep, T, fam, rate, seed)
    L, D = T.shape
    X = T.copy()
    rng = np.random.default_rng([coll_index(name), 0 if sp == "test" else 1, ep, e9.FAM_ID[fam],
                                 int(round(rate * 1000)), seed])
    dec = [ec.grid_decimals(T[:, d]) for d in range(D)]
    s = ec.spread(T)
    n = max(1, int(round(rate * L)))
    if fam == "burst":
        runs = ec._runs(rng, L, n, lambda: rng.integers(2, 6))
    else:
        ln = 5 if fam.endswith("5") else 20
        runs = ec._runs(rng, L, n, lambda: ln)
    for a, ln in runs:
        if fam == "burst":
            new = T[a:a + ln] + rng.normal(0, 1, (ln, D)) * 3 * s
        elif fam.startswith("held"):
            new = np.repeat(T[a - 1:a], ln, 0)               # observed values: kept as they are
        else:
            new = T[a:a + ln] + (1 if rng.random() < 0.5 else -1) * 3 * s
        if fam.startswith("held"):
            X[a:a + ln] = new
        elif levels is None:
            X[a:a + ln] = np.column_stack([ec.quantise(new[:, d], dec[d]) for d in range(D)])
        else:
            X[a:a + ln] = np.column_stack([e9.snap(new[:, d], levels[d]) for d in range(D)])
    return X, X != T


def make_input(name, sp, ep, T, fam, rate, seed, levels=None):
    """-> dirty X (L x D), cell mask M (X != T); levels: data["levels"] of the collection"""
    if fam == "clean" or rate == 0:
        return T.copy(), np.zeros_like(T, bool)
    if fam in PERSIST:
        return _persistent(name, sp, ep, T, fam, rate, seed, levels)
    if name in E10:
        need(levels is None, f"{name}: no sensor levels")
        return e9.generate(coll_index(name), sp, ep, T, fam, rate, seed, None)
    return e9.make_input(name, sp, ep, T, fam, rate, seed, levels)


def inputs(name, data, split="test"):
    """list of (key, T, t); key = (name, split, ep, fam, rate, seed); the clean input has rate 0 and seed 0"""
    out = []
    fams = families(data)
    for ep, (T, t) in enumerate(zip(data[split], data[f"t_{split}"])):
        out.append(((name, split, ep, "clean", 0.0, 0), T, t))
        for fam in fams:
            for r in RATES:
                for sd in SEEDS:
                    out.append(((name, split, ep, fam, r, sd), T, t))
    return out


def low_inputs(name, data):
    out = []
    fams = [f for f in families(data) if f in WHOLE]
    for ep, (T, t) in enumerate(zip(data["test"], data["t_test"])):
        for fam in fams:
            for r in LOW:
                for sd in SEEDS:
                    out.append(((name, "test", ep, fam, r, sd), T, t))
    return out


def expected_keys(name, data):
    return {k for k, _, _ in inputs(name, data)}


def pub_step(name, data):
    """Return the median calibration interval or None for timestamps already in steps."""
    st = float(np.median(np.diff(data["t_calib"][0])))
    need(st > 0, f"{name}: non-increasing time stamps")
    if name in ec.COLLS:
        need(abs(st - 1.0) < 1e-4, f"{name}: time not in steps")
        return None
    return st


def in_steps(t, st):
    t = np.asarray(t, float)
    return t if st is None else np.round((t - t[0]) / st, 6)


def calib_families(data):
    return ec.families(data["test"])


def calib_items(name, data):
    """-> list of (family, rate, X, T, t) on the first CAL_LEN steps of the calibration part, t in steps"""
    Tc = data["calib"][0][:CAL_LEN]
    tc = in_steps(data["t_calib"][0], pub_step(name, data))[:CAL_LEN]
    out = []
    for fam in calib_families(data):
        for r in CAL_RATES:
            X, _ = make_input(name, "calib", 0, Tc, fam, r, CAL_SEED, data["levels"])
            out.append((fam, r, X, Tc, tc))
    return out


def scales(data):
    s_cal = np.asarray(ec.spread(data["calib"][0]), float)
    out = []
    for T in data["test"]:
        Tf = np.asarray(T, float)
        s, var = Tf.std(0), Tf.max(0) > Tf.min(0)
        out.append(np.where(var & (s > 0), s, s_cal))
    return out


def nrmse(sse, L, s):
    sse = np.asarray(sse, float)
    return float(np.sqrt(np.sum(sse / s ** 2) / (L * len(s))))

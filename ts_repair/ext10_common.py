"""Load prepared episodes from ext10_data and generate clean and corrupted inputs in memory.
Usage: import ext10_common"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402

ORDER = ["incart", "bidmc", "gaitpdb", "srrl", "smd", "ims", "usgs", "ndbc", "omni", "iris", "geomag"]
DATA = os.path.join(HERE, "ext10_data")
SEEDS = [1, 2, 3, 4, 5]
RATES = list(ec.RATES1)
WHOLE = list(ec.TIER1)
MIN_COLLECTIONS = 6
need = e9.need


def collections():
    man = json.load(open(os.path.join(DATA, "clean", "manifest.json")))["collections"]
    return [n for n in ORDER if man.get(n, {}).get("counted", False)]


def data_path(name):
    return os.path.join(DATA, "clean", f"{name}.npz")


def load_raw(name):
    """-> SHA-256 of the bytes read, and the structure of ext9_common._parse parsed from those bytes"""
    raw = open(data_path(name), "rb").read()
    data = e9._parse(raw)
    need(data["levels"] is None and len(data["calib"]) == 1 and len(data["test"]) == 3, f"{name}: unexpected layout")
    return hashlib.sha256(raw).hexdigest(), data


def load(name):
    return load_raw(name)[1]


def families(eps):
    """the whole-row Tier-1 families of a collection (eps: its test episodes)"""
    return [f for f in ec.families(eps) if f in WHOLE]


def make_input(name, sp, ep, T, fam, rate, seed):
    """-> dirty X (L x D), cell mask M (X != T)"""
    need(fam == "clean" or fam in WHOLE, f"family {fam} is outside E10")
    return e9.generate(200 + ORDER.index(name), sp, ep, T, fam, rate, seed, None)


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


def expected_keys(name, data):
    return {k for k, _, _ in inputs(name, data)}

"""MTSClean (mts_wrap.py) on every input of the unified protocol of the 21 external collections
(ext21_common.inputs) and on the low-rate inputs (ext21_common.low_inputs). MTSClean mines its constraints from clean
data: here, the complete calibration part of each collection, the same part from which the bounds of the other
published methods are obtained. It has no setting to calibrate. Per input: NRMSE and the cell counts of
ext_common.metrics, as the Hampel filter of ext21_extra.py.
Writes <TSR_EXTRA_OUT or results/ext21u/extra>/mtsclean_<name>.pkl
({"collection", "official_keys", "constraints", "results": {key: {"identity": nrmse, "mtsclean": (nrmse, changed
corrupted cells, changed cells, corrupted cells)}}}). Resumable: a collection whose file exists is skipped.
Usage: python ext21_mts.py <collections|all> [n_jobs]"""
import os
import pickle
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import mts_wrap as W  # noqa: E402

OUT = os.environ.get("TSR_EXTRA_OUT", os.path.join(U.RES, "ext21u", "extra"))
_DATA = {}


def _data(name):
    if name not in _DATA:
        _DATA.clear()
        _DATA[name] = U.load(name)
    return _DATA[name]


def chunk(name, keys, model):
    data = _data(name)
    sds = U.scales(data)
    out = {}
    for key in keys:
        T = np.asarray(data[key[1]][key[2]], float)
        X, M = U.make_input(name, key[1], key[2], T, key[3], key[4], key[5], data["levels"])
        s = sds[key[2]]
        ident = U.nrmse(((X - T) ** 2).sum(0), len(T), s)
        Y = W.repair(X, model)
        m = ec.metrics(Y, X, T, M)
        out[key] = {"identity": ident, "mtsclean": (U.nrmse(m["sse"], m["L"], s), int(sum(m["n_tp"])),
                                                     int(sum(m["n_chg"])), int(sum(m["n_cor"])))}
    return out


def main():
    names = list(U.NAMES) if sys.argv[1] == "all" else sys.argv[1].split(",")
    nj = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        path = os.path.join(OUT, f"mtsclean_{name}.pkl")
        if os.path.exists(path):
            print(f"{name}: done before", flush=True)
            continue
        t0 = time.time()
        data = U.load(name)
        model = W.fit(data["calib"][0])
        keys = [k for k, _, _ in U.inputs(name, data)]
        allk = keys + [k for k, _, _ in U.low_inputs(name, data)]
        parts = Parallel(n_jobs=nj)(delayed(chunk)(name, allk[i::nj * 4], model) for i in range(nj * 4))
        res = {}
        for p in parts:
            res.update(p)
        U.need(len(res) == len(allk), f"{name}: inputs missing")
        with open(path + ".tmp", "wb") as fh:
            pickle.dump({"collection": name, "official_keys": sorted(keys),
                         "constraints": [c[0] for c in model["rows"]], "results": res}, fh)
        os.replace(path + ".tmp", path)
        print(f"{name}: {len(allk)} inputs, {len(model['rows'])} row constraints, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

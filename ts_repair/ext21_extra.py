"""Evaluate repair decisions and optionally Hampel on external inputs. Save scores under TSR_EXTRA_OUT or
results/ext21/extra and row metrics under <root>/ext21u/v2 with --full.
Usage: python ext21_extra.py <tag=checkpoint>[,<tag=checkpoint>...] <collections|all> [--hampel] [--full <root>]"""
import io
import os
import pickle
import sys
import time

import numpy as np
import torch
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from scipy.ndimage import median_filter

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import ext10_common as e10  # noqa: E402
import ext21_common as U  # noqa: E402
import icl_net2 as N2  # noqa: E402
import mv_head as H  # noqa: E402
import rcommon as rc  # noqa: E402
from icl_eval_loaders import grid_decimals  # noqa: E402

RES = os.path.join(HERE, "results")
OUT = os.environ.get("TSR_EXTRA_OUT", os.path.join(RES, "ext21", "extra"))
EXT1, EXT9 = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")
UNIV = ["saugeen", "silso", "births", "pedestrian", "metro"]
LOW = [0.002, 0.005]


def collections():
    return list(U.NAMES)


def load(name):
    """Return the episodes, inputs, injection function, cached reference scores and protocol keys."""
    data = U.load(name)
    prot = U.inputs(name, data)
    keys = {k for k, _, _ in prot}
    items = list(prot) + U.low_inputs(name, data)
    mk = lambda k, T: U.make_input(name, k[1], k[2], T, k[3], k[4], k[5], data["levels"])
    off = {}  # Optional reference scores for the consistency check.
    p1, p9 = os.path.join(RES, "ext", f"v2_{name}_t1.pkl"), os.path.join(RES, "ext9", f"{name}.pkl")
    if name in UNIV and os.path.exists(p1):
        off = pickle.load(open(p1, "rb"))
    elif name not in U.E10 and os.path.exists(p9):
        off = {k: v["v2"] for k, v in pickle.load(open(p9, "rb"))["results"].items()}
    return data, items, mk, off, keys


def scales(data):
    s_cal = np.asarray(ec.spread(data["calib"][0]), float)
    out = []
    for T in data["test"]:
        Tf = np.asarray(T, float)
        s, var = Tf.std(0), Tf.max(0) > Tf.min(0)
        out.append(np.where(var & (s > 0), s, s_cal))
    return out


def nrmse(sse, L, s):
    return float(np.sqrt(np.sum(np.asarray(sse, float) / s ** 2) / (L * len(s))))


def hampel_local(X):
    Y = X.astype(float).copy()
    for d in range(X.shape[1]):
        med = median_filter(X[:, d], size=7, mode="nearest")
        mad = median_filter(np.abs(X[:, d] - med), size=7, mode="nearest")
        fl = np.abs(X[:, d] - med) > 3 * 1.4826 * mad
        Y[fl, d] = med[fl]
    return Y


def load_net(path, dev):
    raw = open(path, "rb").read()
    net = N2.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(io.BytesIO(raw), map_location=dev, weights_only=True))
    return net


@torch.no_grad()
def masks(net, X, dev):
    L, D = X.shape
    Xin = np.column_stack([np.round(X[:, d], grid_decimals(X[:, d])) for d in range(D)])
    Y = torch.tensor(Xin.T, dtype=torch.float32, device=dev)[None]
    o = H.v2_passes(net, Y)
    if not bool(o["ok"].all()):
        return None
    lg, lg1 = o["lg2"][0].cpu().numpy().T, o["lg1"][0].cpu().numpy().T          # (L, D)
    rep = lambda r: np.repeat(r[:, None], D, 1)
    return {"row": rep(lg.mean(1) > 0), "cell": lg > 0, "any": rep(lg.max(1) > 0), "pass1": rep(lg1.mean(1) > 0)}


def score(Y, X, T, M, s):
    m = ec.metrics(Y, X, T, M)
    return (nrmse(m["sse"], m["L"], s), int(sum(m["n_tp"])), int(sum(m["n_chg"])), int(sum(m["n_cor"]))), m["sse"]


def main():
    specs = [a.split("=", 1) for a in sys.argv[1].split(",")]
    names = collections() if sys.argv[2] == "all" else sys.argv[2].split(",")
    do_hampel = "--hampel" in sys.argv
    full = sys.argv[sys.argv.index("--full") + 1] if "--full" in sys.argv else None
    if full and len(specs) != 1:
        raise RuntimeError("--full needs exactly one checkpoint")
    dev = torch.device("cuda")
    nets = {tag: load_net(path if os.path.isabs(path) else os.path.join(HERE, path), dev) for tag, path in specs}
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        t0 = time.time()
        data, items, mk, off, keys = load(name)
        sds = scales(data)
        res = {tag: {} for tag in nets}
        ham, parity = {}, {"n": 0, "bad": 0, "max_rel": 0.0}
        offi = {}
        for key, T, t in items:
            X, M = mk(key, T)
            s = sds[key[2]]
            ident = nrmse(((X - T) ** 2).sum(0), len(T), s)
            for tag, net in nets.items():
                mm = masks(net, X, dev)
                r = {"identity": ident, "ok": mm is not None}
                if mm is None:
                    for d in ("row", "cell", "any", "pass1"):
                        r[d] = score(X.astype(float), X, T, M, s)[0]
                    if full and key in keys:
                        mt = ec.metrics(X.astype(float), X, T, M)
                        mt["status"], mt["n_rows"] = "error: non-finite logit", 0
                        offi[key] = mt
                else:
                    for d, F in mm.items():
                        Y = H.repair_values(t, X, F)
                        r[d], sse = score(Y, X, T, M, s)
                        if full and d == "row" and key in keys:
                            mt = ec.metrics(Y, X, T, M)
                            mt["status"], mt["n_rows"] = "ok", int(F[:, 0].sum())
                            offi[key] = mt
                        if (tag == "v2" and d == "row" and key in keys and key in off
                                and dict(specs)[tag].replace("\\", "/").endswith("icl_run2/net_last.pt")):
                            ref = np.asarray(off[key]["sse"], float)
                            rel = float(np.max(np.abs(np.asarray(sse) - ref) / np.maximum(np.abs(ref), 1e-300)))
                            parity["n"] += 1
                            parity["bad"] += int(rel > 1e-9)
                            parity["max_rel"] = max(parity["max_rel"], rel)
                res[tag][key] = r
            if do_hampel:
                ham[key] = {"identity": ident, "hampel": score(hampel_local(X), X, T, M, s)[0]}
        for tag in nets:
            with open(os.path.join(OUT, f"{tag}_{name}.pkl"), "wb") as fh:
                pickle.dump({"collection": name, "checkpoint": dict(specs)[tag], "official_keys": sorted(keys),
                             "parity": parity if tag == "v2" else None, "results": res[tag]}, fh)
        if full:
            U.need(set(offi) == keys, f"{name}: protocol inputs missing")
            path, obj = os.path.join(full, "ext21u", "v2", f"{name}.pkl"), {"results": {k: {"v2": v} for k, v in offi.items()}}
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                pickle.dump(obj, fh)
        if do_hampel:
            with open(os.path.join(OUT, f"hampel_{name}.pkl"), "wb") as fh:
                pickle.dump({"collection": name, "official_keys": sorted(keys), "results": ham}, fh)
        print(f"{name}: {len(items)} inputs ({len(keys)} official) in {time.time() - t0:.0f} s; parity {parity}",
              flush=True)


if __name__ == "__main__":
    main()

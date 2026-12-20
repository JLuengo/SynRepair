"""Run a checkpoint on the benchmark. Cache inputs, logits and value estimates in <results_dir>/cache.
Usage: python icl_dump.py <shotclean_root> <results_dir> <variant> <tag> <ckpt> v2 [passes] [datasets] [rates] [seeds] [n_jobs] [aug] [cache_suffix]"""
import os
import pickle
import sys
import time

import numpy as np
import torch
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import icl_eval_loaders as ld  # noqa: E402
import icl_net as N1  # noqa: E402
import icl_net2 as N2  # noqa: E402
import icl_net3 as N3  # noqa: E402
import icl_net4 as N4  # noqa: E402
import bench_sets as bs  # noqa: E402

ROOT, RES, VAR, TAG, CKPT, VER = sys.argv[1:7]
PASSES = int(sys.argv[7]) if len(sys.argv) > 7 else 2
DSETS = sys.argv[8].split(",") if len(sys.argv) > 8 else bs.DATASETS
RATES = [float(r) for r in sys.argv[9].split(",")] if len(sys.argv) > 9 else [0.05, 0.1, 0.15, 0.2, 0.25]
SEEDS = [int(s) for s in sys.argv[10].split(",")] if len(sys.argv) > 10 else [1, 2, 3, 4, 5]
NJ = int(sys.argv[11]) if len(sys.argv) > 11 else 12
AUG = int(sys.argv[12]) if len(sys.argv) > 12 else 0
SUF = sys.argv[13] if len(sys.argv) > 13 else ""
CACHE = os.path.join(RES, "cache")


def prep(ds, fname, rate, seed):
    t, X, T = ld.load_variant(ROOT, VAR, bs.CFG[ds][0], fname, rate, seed)
    D = X.shape[1]
    Xin = X.copy() if VAR == "dither" else np.column_stack([np.round(X[:, d], ld.grid_decimals(X[:, d])) for d in range(D)])
    return (ds, fname, rate, seed), {"t": t, "X": X, "T": T, "Xin": Xin}


@torch.no_grad()
def run_v4(net, x0):
    mode = VER[-1]
    f, anchor, s = N4.features4(x0, None, x0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(f)
    lg1 = out[:, 0].float()
    m1 = (lg1.mean(0, keepdim=True) > 0).expand_as(lg1) if lg1.shape[0] > 1 else lg1 > 0
    xin = N2.interp_mask(x0, m1)
    f, anchor, s = N4.features4(xin, m1, x0)
    if mode == "A":
        f[:, -1] = 0.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(f)
    lg2 = out[:, 0].float()
    if mode == "A":
        lg = torch.where(m1, torch.maximum(lg2, lg1), lg2)
    elif mode == "B":
        lg = lg2
    else:
        lg = N4.decomp(out[:, 2].float()) * s ** 2
    v = anchor + s * N2.decomp(out[:, 1].float())
    return lg, lg1, v


@torch.no_grad()
def run(net, Xin, dev):
    x0 = torch.tensor(Xin.T, dtype=torch.float32, device=dev)
    if VER.startswith("v4"):
        return run_v4(net, x0)
    if VER == "v1":
        f, rm, s = N1.features(x0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(f)
        lg = out[:, 0].float()
        v = rm + s * N1.decomp(out[:, 1].float())
        return lg, lg, v
    feats = N2.features2 if VER == "v2" else N3.features3
    m1 = torch.zeros_like(x0, dtype=torch.bool)
    lg_prev, lg1 = None, None
    for it in range(PASSES):
        xin = N2.interp_mask(x0, m1) if it > 0 else x0
        f, anchor, s = feats(xin, m1 if it > 0 else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(f)
        lg = out[:, 0].float()
        if it == 0:
            lg1 = lg
        else:
            lg = torch.where(m1, torch.maximum(lg, lg_prev), lg)
        lg_prev = lg
        m1 = (lg.mean(0, keepdim=True) > 0).expand_as(lg) if lg.shape[0] > 1 else lg > 0
    v = anchor + s * N2.decomp(out[:, 1].float())
    return lg, lg1, v


def main():
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(ds, f, r, s) for ds in DSETS for f in bs.CFG[ds][1] for r in RATES for s in SEEDS]
    dpath = os.path.join(CACHE, f"data_{VAR}{SUF}.pkl")
    if os.path.exists(dpath):
        # Reuse the same inputs because small differences in the mean affect the injected noise.
        cached = pickle.load(open(dpath, "rb"))
        assert set(cached) == set(jobs), "the data cache does not hold the runs asked for"
        data = {}
        for k in jobs:
            d = cached[k]
            X = np.asarray(d["X"], float)
            Xin = X.copy() if VAR == "dither" else np.column_stack([np.round(X[:, j], ld.grid_decimals(X[:, j])) for j in range(X.shape[1])])
            data[k] = {"t": d["t"], "X": d["X"], "T": d["T"], "Xin": Xin}
    else:
        data = dict(Parallel(n_jobs=NJ)(delayed(prep)(*j) for j in jobs))
        pickle.dump({k: {kk: v[kk] for kk in ("t", "X", "T")} for k, v in data.items()}, open(dpath, "wb"))
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)
    dev = torch.device("cuda")
    net = ({"v1": N1.RepairNet, "v2": N2.RepairNet2, "v3": N3.RepairNet3}.get(VER) or N4.RepairNet4)().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    out = {}
    for k, d in data.items():
        if AUG:
            acc = []
            for flip in (False, True):
                for sg in (1.0, -1.0):
                    xi = sg * (d["Xin"][::-1].copy() if flip else d["Xin"])
                    a, b, c = run(net, xi, dev)
                    if flip:
                        a, b, c = a.flip(1), b.flip(1), c.flip(1)
                    acc.append((a, b, sg * c))
            lg = torch.stack([x[0] for x in acc]).mean(0)
            lg1 = torch.stack([x[1] for x in acc]).mean(0)
            v = torch.stack([x[2] for x in acc]).mean(0)
        else:
            lg, lg1, v = run(net, d["Xin"], dev)
        out[k] = {"lg": lg.cpu().numpy().T.astype(np.float32), "lg1": lg1.cpu().numpy().T.astype(np.float32),
                  "v": v.cpu().numpy().T}
    pickle.dump(out, open(os.path.join(CACHE, f"{VAR}{SUF}_{TAG}.pkl"), "wb"))
    print(f"{TAG} [{VAR}] cached {len(out)} runs in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

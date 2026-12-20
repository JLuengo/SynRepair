"""Apply a checkpoint to prepared episodes in two passes and save scores and flags in
ext/v2_<collection>_t<tier>.pkl.
Usage: python ext_v2.py <ext_data_dir> <results_dir> <ckpt> [collections] [tiers]"""
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_common as ec  # noqa: E402
import icl_net2 as N2  # noqa: E402
import rcommon as rc  # noqa: E402
from icl_eval_loaders import grid_decimals  # noqa: E402

ROOT, RES, CKPT = sys.argv[1:4]
COLLS = sys.argv[4].split(",") if len(sys.argv) > 4 else ec.COLLS
TIERS = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [1, 2]
PASSES = 2


@torch.no_grad()
def run_v2(net, Xin, dev):
    x0 = torch.tensor(Xin.T, dtype=torch.float32, device=dev)
    m1 = torch.zeros_like(x0, dtype=torch.bool)
    lg_prev = None
    for it in range(PASSES):
        xin = N2.interp_mask(x0, m1) if it > 0 else x0
        f, anchor, s = N2.features2(xin, m1 if it > 0 else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(f)
        lg = out[:, 0].float()
        if it > 0:
            lg = torch.where(m1, torch.maximum(lg, lg_prev), lg)
        lg_prev = lg
        m1 = (lg.mean(0, keepdim=True) > 0).expand_as(lg) if lg.shape[0] > 1 else lg > 0
    return lg.cpu().numpy().T


def repair(t, X, lg):
    D = X.shape[1]
    fl = lg.mean(1) > 0 if D > 1 else lg[:, 0] > 0
    return np.column_stack([rc.interp_flagged(t, X[:, d], fl) for d in range(D)]), fl


def main():
    os.makedirs(os.path.join(RES, "ext"), exist_ok=True)
    dev = torch.device("cuda")
    net = N2.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    for name in COLLS:
        data = ec.load(ROOT, name)
        for tier in TIERS:
            t0 = time.time()
            out = {}
            for key, T, t in ec.inputs(name, data, tier):
                X, M = ec.make_input(name, key[1], key[2], T, key[3], key[4], key[5])
                Xin = np.column_stack([np.round(X[:, d], grid_decimals(X[:, d])) for d in range(X.shape[1])])
                lg = run_v2(net, Xin, dev)
                Y, fl = repair(t, X, lg)
                r = ec.metrics(Y, X, T, M)
                r["flags"] = np.packbits(fl)
                out[key] = r
            pickle.dump(out, open(os.path.join(RES, "ext", f"v2_{name}_t{tier}.pkl"), "wb"))
            print(f"{name} tier {tier}: {len(out)} inputs in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

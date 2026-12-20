"""Apply a configured checkpoint to cached benchmark inputs. Save both passes' logits under results/dev_v2d
and print cell RMSE.
With TSR_BENCH_SUF (default _s10) the data cache is results/cache/data_<variant><suffix>.pkl and, for another suffix,
the output is results/dev_v2d/bench_<variant><suffix>_<tag>.pkl.
Usage: python dev_bench.py <config.json> <ckpt> <tag> [variants]"""
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

import icl_net2 as N2  # noqa: E402
import icl_net2v as NV  # noqa: E402

CFG_PATH, CKPT, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
VARS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["orig", "trunc"]
RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "dev_v2d")
SUF = os.environ.get("TSR_BENCH_SUF", "_s10")
OSUF = "" if SUF == "_s10" else SUF


@torch.no_grad()
def run(net, Xin, dev):
    x0 = torch.tensor(Xin.T, dtype=torch.float32, device=dev)
    m1 = torch.zeros_like(x0, dtype=torch.bool)
    lg_prev, lg1 = None, None
    for it in range(2):
        xin = N2.interp_mask(x0, m1) if it > 0 else x0
        f, _, _ = NV.features2(xin, m1 if it > 0 else None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(f)
        lg = out[:, 0].float()
        if it == 0:
            lg1 = lg
        else:
            lg = torch.where(m1, torch.maximum(lg, lg_prev), lg)
        lg_prev = lg
        m1 = (lg.mean(0, keepdim=True) > 0).expand_as(lg) if lg.shape[0] > 1 else lg > 0
    return lg, lg1


def main():
    NV.configure(CFG_PATH)
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    net = NV.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    for var in VARS:
        t0 = time.time()
        data = pickle.load(open(os.path.join(RES, "cache", f"data_{var}{SUF}.pkl"), "rb"))
        out = {}
        for k, d in data.items():
            lg, lg1 = run(net, NV.snap(d["X"]), dev)
            if not (torch.isfinite(lg).all() and torch.isfinite(lg1).all()):
                raise RuntimeError(f"non-finite logit in {k}")
            out[k] = {"lg": lg.cpu().numpy().T.astype(np.float32), "lg1": lg1.cpu().numpy().T.astype(np.float32)}
        path = os.path.join(OUT, f"bench_{var}{OSUF}_{TAG}.pkl")
        with open(path, "wb") as fh:
            pickle.dump(out, fh)
        print(f"{TAG} [{var}] {len(out)} runs in {time.time() - t0:.0f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()

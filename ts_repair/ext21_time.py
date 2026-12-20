"""Time the published methods or SynRepair on one input per collection. Write JSON timings to
results/ext21u/timing.
Usage: python ext21_time.py pub | v2 [threads]"""
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext21_common as U  # noqa: E402

OUT = os.path.join(U.RES, "ext21u", "timing")
REPS = 3
KEY = ("test", 0, "range", 0.10, U.SEEDS[0])


def the_input(name, data):
    sp, ep, fam, rate, seed = KEY
    T, t = data[sp][ep], data[f"t_{sp}"][ep]
    X, M = U.make_input(name, sp, ep, T, fam, rate, seed, data["levels"])
    return X, T, t, M


def head():
    return {"host": platform.node(), "processor": platform.processor(), "reps": REPS, "input": list(KEY),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def part_pub():
    import ext21_pub as XP
    res = head()
    res["collections"] = {}
    for name in U.NAMES:
        R = XP.Runner(name)
        X, T, t, M = the_input(name, R.data)
        ts = U.in_steps(t, R.st)
        sec = {}
        for m in XP.methods(name):
            sec[m] = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                if name in U.UNIV:
                    try:
                        R.P.run_one(R.L_, m, X, T, ts, R.cfg[m], 1)
                        status = "ok"
                    except Exception as e:
                        status = f"error: {type(e).__name__}"
                else:
                    _, status = XP.P9.repair(R.L_, m, X, T, ts, R.cfg[m], R.fit)
                sec[m].append(time.perf_counter() - t0)
                if status != "ok":
                    sec[m] = status
                    break
            print(name, X.shape, m, sec[m], flush=True)
        res["collections"][name] = {"L": int(X.shape[0]), "D": int(X.shape[1]), "errors": int(M.any(1).sum()), "sec": sec}
        os.chdir(HERE)
    return res, "pub.json"


def row_mask(net, X, dev):
    """the row decision of ext21_extra.masks alone"""
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    import mv_head as H
    from icl_eval_loaders import grid_decimals
    with torch.no_grad():
        L, D = X.shape
        Xin = np.column_stack([np.round(X[:, d], grid_decimals(X[:, d])) for d in range(D)])
        o = H.v2_passes(net, torch.tensor(Xin.T, dtype=torch.float32, device=dev)[None])
        if not bool(o["ok"].all()):
            return None
        lg = o["lg2"][0].cpu().numpy().T
        return np.repeat((lg.mean(1) > 0)[:, None], D, 1)


def part_v2(threads):
    import torch
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(threads)
    import ext21_extra as X21
    import mv_head as H
    ck = os.environ.get("TSR_CKPT", os.path.join("runs_v2d", "fx_s0", "net_last.pt"))
    res = head()
    res["torch_threads"], res["torch"], res["checkpoint"] = threads, torch.__version__, ck
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    if len(devs) > 1:
        res["gpu"] = torch.cuda.get_device_name(0)
    nets = {d.type: X21.load_net(os.path.join(HERE, ck), d) for d in devs}
    res["collections"] = {}
    for name in U.NAMES:
        data = U.load(name)
        X, T, t, M = the_input(name, data)
        sec = {}
        for d in devs:
            def once():
                if d.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                R = row_mask(nets[d.type], X, d)
                Y = X.astype(float).copy() if R is None else H.repair_values(t, X, R)
                if d.type == "cuda":
                    torch.cuda.synchronize()
                return time.perf_counter() - t0
            once()
            sec[d.type] = [once() for _ in range(REPS)]
            print(name, X.shape, d.type, sec[d.type], flush=True)
        res["collections"][name] = {"L": int(X.shape[0]), "D": int(X.shape[1]), "sec": sec}
    return res, f"v2_t{threads}.json"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res, fname = part_pub() if sys.argv[1] == "pub" else part_v2(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    with open(os.path.join(OUT, fname), "w") as fh:
        json.dump(res, fh, indent=1)
    print("written", fname, flush=True)

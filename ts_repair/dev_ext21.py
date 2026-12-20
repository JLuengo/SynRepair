"""Evaluate a configured checkpoint on the external inputs. Write per-collection NRMSE to dev_v2d/u21/<tag>
under TSR_V2_RES or results.
Usage: python dev_ext21.py <config.json> <ckpt> <tag> [collections|all]"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import icl_net2v as NV  # noqa: E402
import mv_head as H  # noqa: E402

CFG_PATH, CKPT, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
NAMES = U.NAMES if len(sys.argv) < 5 or sys.argv[4] == "all" else sys.argv[4].split(",")
OUT = os.path.join(os.environ.get("TSR_V2_RES") or U.RES, "dev_v2d", "u21", TAG)


def _row_mask():
    sys.argv, argv = [sys.argv[0], CFG_PATH, CKPT, TAG], sys.argv          # dev_e9 reads its arguments at import
    try:
        import dev_e9
    finally:
        sys.argv = argv
    return dev_e9.row_mask


@torch.no_grad()
def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = NV.configure(CFG_PATH)
    row_mask = _row_mask()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    net = NV.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    for name in NAMES:
        f = os.path.join(OUT, f"{name}.json")
        if os.path.exists(f):
            continue
        t0 = time.time()
        data = U.load(name)
        sds = U.scales(data)
        rows, nonfinite = [], 0
        for key, T, t in U.inputs(name, data):
            X, M = U.make_input(name, key[1], key[2], T, key[3], key[4], key[5], data["levels"])
            D = X.shape[1]
            Rt, ok = row_mask(net, torch.tensor(NV.snap(X).T, dtype=torch.float32, device=dev))
            if ok:
                R = Rt.cpu().numpy()[:, None].repeat(D, 1)
                Y = H.repair_values(t, X, R)
            else:
                nonfinite += 1
                R, Y = np.zeros_like(X, bool), X.astype(float)
            m = ec.metrics(Y, X, T, M)
            s = sds[key[2]]
            rows.append({"key": list(key), "group": U.group(key[3]), "err": U.nrmse(m["sse"], m["L"], s),
                         "dirty": U.nrmse(((X - T) ** 2).sum(0), len(T), s), "flag": int(R[:, 0].sum()),
                         "tp": int((R[:, 0] & M.any(1)).sum()), "cor": int(M.any(1).sum()), "ok": bool(ok)})
        groups = {}
        for g in U.GROUPS:
            r = [x for x in rows if x["group"] == g]
            if r:
                groups[g] = {"err": float(np.mean([x["err"] for x in r])), "dirty": float(np.mean([x["dirty"] for x in r])),
                             "n": len(r)}
        tmp = f"{f}.tmp{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump({"config": cfg, "ckpt": CKPT, "collection": name, "nonfinite": nonfinite, "groups": groups,
                       "rows": rows}, fh)
        os.replace(tmp, f)
        print(f"{TAG} {name}: " + ", ".join(f"{g} {v['err']:.4f}" for g, v in groups.items())
              + f"; {len(rows)} inputs ({nonfinite} non-finite) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

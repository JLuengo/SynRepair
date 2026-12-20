"""Evaluate a configured checkpoint on whole-row errors and clean episodes. Write
results/dev_v2d/e9_<tag>.json.
Usage: python dev_e9.py <config.json> <ckpt> <tag>"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import ext_common as ec  # noqa: E402
import ext9_common as e9  # noqa: E402
import icl_net2 as N2  # noqa: E402
import icl_net2v as NV  # noqa: E402
import mv_head as H  # noqa: E402

CFG_PATH, CKPT, TAG = sys.argv[1], sys.argv[2], sys.argv[3]
OLD, NEW = os.path.join(HERE, "ext_data"), os.path.join(HERE, "ext9_data")
OUT = os.path.join(HERE, "results", "dev_v2d")


@torch.no_grad()
def row_mask(net, x0):
    """Compute the row mask for one recording x0 (D, L) without cell scores.
    pass 1, m1 = mean logit over the channels > 0, pass 2 on the interpolated input, merged logit max on m1,
    row mask = mean merged logit > 0. -> R (L,) bool, ok"""
    f1, _, _ = NV.features2(x0, None)
    lg1 = H._logit(net, f1)
    m1 = (lg1.mean(0, keepdim=True) > 0).expand_as(lg1)
    f2, _, _ = NV.features2(N2.interp_mask(x0, m1), m1)
    lg2r = H._logit(net, f2)
    lg2 = torch.where(m1, torch.maximum(lg2r, lg1), lg2r)
    return lg2.mean(0) > 0, bool((torch.isfinite(lg1) & torch.isfinite(lg2r)).all())


def nrmse(E, s):
    return float(np.sqrt(np.mean((E / s[None]) ** 2)))


@torch.no_grad()
def main():
    cfg = NV.configure(CFG_PATH)
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    net = NV.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    res = {"config": cfg, "ckpt": CKPT, "collections": {}}
    for name in e9.collections(NEW):
        t0 = time.time()
        data = e9.load(name, OLD, NEW)
        s_cal = np.asarray(ec.spread(data["calib"][0]), float)
        sds = []
        for T in data["test"]:
            Tf = np.asarray(T, float)
            s, var = Tf.std(0), Tf.max(0) > Tf.min(0)
            sds.append(np.where(var & (s > 0), s, s_cal))
        whole_fams = [f for f in ec.families(data["test"]) if f in ec.TIER1]
        rows = []
        for key, T, t in e9.inputs(name, data):
            fam = key[3]
            if fam != "clean" and fam not in whole_fams:
                continue
            X, M = e9.make_input(name, key[1], key[2], T, fam, key[4], key[5], data["levels"])
            D = X.shape[1]
            Xin = NV.snap(X)
            Rt, ok = row_mask(net, torch.tensor(Xin.T, dtype=torch.float32, device=dev))
            if not ok:
                raise RuntimeError(f"non-finite logit in {key}")
            R = Rt.cpu().numpy()[:, None].repeat(D, 1)
            Y = H.repair_values(t, X, R)
            s = sds[key[2]]
            rows.append({"fam": fam, "rate": key[4], "seed": key[5], "ep": key[2],
                         "err": nrmse(Y - T, s), "dirty": nrmse(X - T, s),
                         "flag": int(R[:, 0].sum()), "tp": int((R[:, 0] & M.any(1)).sum()), "cor": int(M.any(1).sum())})
        w = [r for r in rows if r["fam"] != "clean"]
        c = [r for r in rows if r["fam"] == "clean"]
        res["collections"][name] = {"whole": float(np.mean([r["err"] for r in w])),
                                    "whole_dirty": float(np.mean([r["dirty"] for r in w])),
                                    "clean": float(np.mean([r["err"] for r in c])),
                                    "n_whole": len(w), "n_clean": len(c), "rows": rows}
        print(f"{TAG} {name}: whole {res['collections'][name]['whole']:.4f} (dirty "
              f"{res['collections'][name]['whole_dirty']:.4f}), clean {res['collections'][name]['clean']:.5f}, "
              f"{len(rows)} inputs in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(OUT, f"e9_{TAG}.json"), "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()

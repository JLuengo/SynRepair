"""Test a checkpoint on paired synthetic and GaitPDB inputs with different rounding grids. Write detection
and repair metrics to JSON.
Usage: python lattice_probe_u.py <config.json> <ckpt> <out.json>"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import ext_common as ec  # noqa: E402
import ext21_common as U  # noqa: E402
import icl_net as V1  # noqa: E402
import icl_net2 as N2  # noqa: E402
import icl_net2v as NV  # noqa: E402
import mv_head as H  # noqa: E402
from lattice_check import lattice  # noqa: E402

CFG_PATH, CKPT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def _row_mask():
    sys.argv, argv = [sys.argv[0], CFG_PATH, CKPT, "probe"], sys.argv       # dev_e9 reads its arguments at import
    try:
        import dev_e9
    finally:
        sys.argv = argv
    return dev_e9.row_mask


@torch.no_grad()
def logits1(net, y):
    f, _, _ = NV.features2(y, None)
    ok = torch.isfinite(f).all(dim=(1, 2))
    return H._logit(net, f[ok]), ok


@torch.no_grad()
def prior_probe(net, dev):
    torch.manual_seed(123)
    random.seed(123)
    np.random.seed(123)
    rows = []
    for L in (1024, 4096):
        B = 3000 if L == 1024 else 1000
        x, q = V1.gen_clean(B, L, dev)
        x = N2.legit_peaks(x, dev)
        x = torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)
        x, qf = N2.mixed_grid(x, q, dev)
        use = (q[:, 0] > 0) & (qf[:, 0] < q[:, 0])
        x, q, qf = x[use], q[use], qf[use]
        y_fine, _ = V1.inject(x, qf, dev)
        y_coarse = torch.where(y_fine != x, torch.round(y_fine / q) * q, x)
        err = ((y_fine - x).abs() > 0.5 * q) & ((y_coarse - x).abs() > 0.5 * q)
        off = ((y_fine / q) - torch.round(y_fine / q)).abs() > 1e-3
        lgf, okf = logits1(net, y_fine)
        lgc, okc = logits1(net, y_coarse)
        ok = okf & okc
        idx_f = torch.cumsum(okf.long(), 0) - 1
        idx_c = torch.cumsum(okc.long(), 0) - 1
        keep = ok.nonzero()[:, 0]
        lgf, lgc = lgf[idx_f[keep]], lgc[idx_c[keep]]
        e, o = err[keep], off[keep]
        size = ((y_coarse - x).abs() / q)[keep]
        sel = e & o
        for lo, hi in ((0.5, 2), (2, 5), (5, 20), (20, 1e12)):
            b = sel & (size >= lo) & (size < hi)
            if b.any():
                rows.append({"L": L, "size": [lo, hi], "n": int(b.sum()),
                             "recall_fine": float((lgf[b] > 0).float().mean()),
                             "recall_coarse": float((lgc[b] > 0).float().mean())})
        clean = ~(y_fine != x)[keep]
        rows.append({"L": L, "size": "all", "n": int(sel.sum()), "recall_fine": float((lgf[sel] > 0).float().mean()),
                     "recall_coarse": float((lgc[sel] > 0).float().mean()),
                     "fp_fine": float((lgf[clean] > 0).float().mean()), "fp_coarse": float((lgc[clean] > 0).float().mean()),
                     "series": int(len(keep))})
    return rows


@torch.no_grad()
def gait_probe(net, dev, row_mask, name="gaitpdb"):
    data = U.load(name)
    D = data["test"][0].shape[1]
    lat = [lattice(np.concatenate([np.asarray(T, float)[:, d] for T in data["test"]])) for d in range(D)]
    sds = U.scales(data)
    acc = {"as_generated": [], "on_lattice": []}
    moved, nonfinite = [], 0
    for key, T, t in U.inputs(name, data):
        if U.group(key[3]) != "whole":
            continue
        X, M = U.make_input(name, key[1], key[2], T, key[3], key[4], key[5], data["levels"])
        X2 = np.array(X, float, copy=True)
        for d, (p, k, u0) in enumerate(lat):
            if k and k > 1:
                c = M[:, d]
                u = np.round(X2[c, d] * 10.0 ** p)
                X2[c, d] = (u0 + k * np.round((u - u0) / k)) / 10.0 ** p
        moved.append(float(np.abs(X2 - X).max()))
        s = sds[key[2]]
        for tag, Xi in (("as_generated", X), ("on_lattice", X2)):
            Mi = Xi != T
            Rt, ok = row_mask(net, torch.tensor(NV.snap(Xi).T, dtype=torch.float32, device=dev))
            if ok:
                R = Rt.cpu().numpy()[:, None].repeat(D, 1)
                Y = H.repair_values(t, Xi, R)
            else:
                nonfinite += 1
                R, Y = np.zeros_like(Xi, bool), np.asarray(Xi, float)
            m = ec.metrics(Y, Xi, T, Mi)
            chg = Y != Xi
            acc[tag].append({"key": list(key), "fam": key[3], "rate": key[4], "err": U.nrmse(m["sse"], m["L"], s),
                             "dirty": U.nrmse(((Xi - T) ** 2).sum(0), len(T), s),
                             "tp": int((chg & Mi).sum()), "chg": int(chg.sum()), "cor": int(Mi.sum())})
    out = {"lattice_k": [k for _, k, _ in lat], "largest_move": max(moved), "n_inputs": len(acc["as_generated"]),
           "nonfinite": nonfinite}
    for tag, rr in acc.items():
        out[tag] = {"nrmse": float(np.mean([r["err"] for r in rr])), "dirty": float(np.mean([r["dirty"] for r in rr])),
                    "precision": sum(r["tp"] for r in rr) / max(1, sum(r["chg"] for r in rr)),
                    "recall": sum(r["tp"] for r in rr) / max(1, sum(r["cor"] for r in rr)),
                    "by_family": {f: float(np.mean([r["err"] for r in rr if r["fam"] == f])) for f in
                                  sorted(set(r["fam"] for r in rr))}}
    out["same_rows"] = int(sum(a["err"] == b["err"] for a, b in zip(acc["as_generated"], acc["on_lattice"])))
    return out


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = NV.configure(CFG_PATH)
    row_mask = _row_mask()
    dev = torch.device("cuda")
    net = NV.RepairNet2().to(dev).eval()
    net.load_state_dict(torch.load(CKPT, map_location=dev, weights_only=True))
    res = {"config": cfg, "ckpt": CKPT, "prior": prior_probe(net, dev)}
    for r in res["prior"]:
        print("prior", r, flush=True)
    res["gaitpdb"] = gait_probe(net, dev, row_mask)
    print("gaitpdb", json.dumps({k: v for k, v in res["gaitpdb"].items()}, indent=1), flush=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()

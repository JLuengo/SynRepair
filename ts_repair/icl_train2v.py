"""Train SynRepair on synthetic series using a JSON configuration with injector set to "fixed". Write
checkpoints, train_log.csv and config.json.
Usage: python icl_train2v.py <config.json> <out_dir> [steps]"""
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_KEYS = {"seed": 0, "injector": "fixed", "val_w": 0.5, "sched": "v2", "first_pass": "v2"}
RAW = json.load(open(sys.argv[1]))
TR = {k: RAW.get(k, v) for k, v in TRAIN_KEYS.items()}
sys.path.insert(0, HERE)
if TR["injector"] != "fixed":
    raise ValueError('injector must be "fixed"')

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import icl_net as V1  # noqa: E402
import icl_net2 as N2  # noqa: E402
import icl_net2v as NV  # noqa: E402

OUT = sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
TOK, C, LENS = 131072, 128, [1024, 2048, 4096, 8192]
BETA2 = 0.999


def batch_self(net, B, L, dev):
    """batch2 with the network's own first pass: half of the rows (as batch2) get m1 = pass-1 logit > 0"""
    x, q = V1.gen_clean(B, L, dev)
    x = N2.legit_peaks(x, dev)
    x = torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)
    x, qf = N2.mixed_grid(x, q, dev)
    y, m = V1.inject(x, qf, dev)
    two = V1._bern((B, 1), 0.5, dev)[:, 0] > 0
    f, anchor, s = NV.features2(y, None)
    m1 = torch.zeros_like(m)
    if two.any():
        ok1 = torch.isfinite(f).all(dim=(1, 2))
        with torch.autocast("cuda", dtype=torch.bfloat16):      # whole batch: fixed shapes for cudnn.benchmark
            lg1 = net(torch.where(ok1[:, None, None], f, torch.zeros_like(f)))[:, 0].float()
        mm = ((lg1 > 0) & ok1[:, None])[two]
        m1[two] = mm
        f2, a2, s2 = NV.features2(N2.interp_mask(y[two], mm), mm)
        f[two], anchor[two], s[two] = f2, a2, s2
    return f, anchor, s, y, x, m


def main():
    cfg = NV.configure(RAW)
    os.makedirs(OUT, exist_ok=True)
    full = {**cfg, **TR, "steps": STEPS, "icl_net": os.path.relpath(V1.__file__, HERE)}
    with open(os.path.join(OUT, "config.json"), "w") as fh:
        json.dump(full, fh, indent=1)
    print(json.dumps(full), flush=True)
    torch.manual_seed(TR["seed"])
    random.seed(TR["seed"])
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    net = NV.RepairNet2(c=C).to(dev)
    print(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M, features {NV.n_features()}", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, BETA2))
    if TR["sched"] == "v2":
        warm, floor = 500, 0.01
    else:
        warm, floor = round(2.0 / (1.0 - BETA2)), 0.0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / STEPS)))))
    log = open(os.path.join(OUT, "train_log.csv"), "a")
    log.write("step,loss,rep,bce,val,prec,rec,lr,sec\n")
    t0 = time.time()
    acc = {"loss": 0.0, "rep": 0.0, "bce": 0.0, "val": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "n": 0}
    for step in range(1, STEPS + 1):
        L = random.choice(LENS)
        B = TOK // L
        with torch.no_grad():
            if TR["first_pass"] == "v2":
                yin, m1, y, x, m = N2.batch2(B, L, dev)
                f, anchor, s = NV.features2(yin, m1)
            else:
                f, anchor, s, y, x, m = batch_self(net, B, L, dev)
            tv = N2.comp((x - anchor) / s)
            ok = torch.isfinite(f).all(dim=(1, 2)) & torch.isfinite(tv).all(dim=1) & torch.isfinite(y).all(dim=1)
            f, tv, m, y, x, anchor, s = f[ok], tv[ok], m[ok], y[ok], x[ok], anchor[ok], s[ok]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(f)
        lg, v = out[:, 0].float(), out[:, 1].float()
        mf = m.float()
        p = torch.sigmoid(lg)
        vhat = anchor + s * N2.decomp(v)
        xhat = (1 - p) * y + p * vhat
        rep = F.huber_loss(N2.comp((xhat - x) / s), torch.zeros_like(x), delta=1.0)
        bce = F.binary_cross_entropy_with_logits(lg, mf)
        val = (F.huber_loss(v, tv, reduction="none", delta=1.0) * mf).sum() / mf.sum().clamp(min=1.0)
        loss = rep + bce + TR["val_w"] * val if TR["val_w"] > 0 else rep + bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            pr = lg > 0
            acc["tp"] += float((pr & m).sum())
            acc["fp"] += float((pr & ~m).sum())
            acc["fn"] += float((~pr & m).sum())
            acc["loss"] += float(loss.detach())
            acc["rep"] += float(rep.detach())
            acc["bce"] += float(bce.detach())
            acc["val"] += float(val.detach())
            acc["n"] += 1
        if step % 100 == 0 or step == STEPS:
            n = acc["n"]
            prec = acc["tp"] / max(1.0, acc["tp"] + acc["fp"])
            rec = acc["tp"] / max(1.0, acc["tp"] + acc["fn"])
            line = (f"{step},{acc['loss'] / n:.4f},{acc['rep'] / n:.4f},{acc['bce'] / n:.4f},{acc['val'] / n:.4f},"
                    f"{prec:.4f},{rec:.4f},{sched.get_last_lr()[0]:.2e},{time.time() - t0:.0f}")
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            acc = {k: 0.0 for k in acc}
            acc["n"] = 0
        if step % 2000 == 0 or step == STEPS:
            torch.save(net.state_dict(), os.path.join(OUT, "net_last.pt"))
            if step % 10000 == 0:
                torch.save(net.state_dict(), os.path.join(OUT, f"net_{step}.pt"))
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

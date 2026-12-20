"""The functions inject() and gen_clean() implement the paper's synthetic generator with one component
switched off. Configure the training modules in memory.
Usage: apply(name, V1, N2, fixed=True)"""
import random

import torch
import torch.nn.functional as F

NAMES = ("nopeaks", "nobursts", "nouniform", "noquant", "ar1")


def apply(name, V1, N2, fixed=False):
    if name not in NAMES:
        raise ValueError(f"unknown prior variant {name}")

    def inject(x, q, dev, bursts=name != "nobursts", uniform=name != "nouniform"):
        B, L = x.shape
        r = V1._u((B, 1), 0.01, 0.35, dev)
        iso = torch.rand(B, L, device=dev) < r
        if bursts:
            lb = random.choice([2, 3, 4, 5, 6])
            starts = (torch.rand(B, L, device=dev) < r / lb).float()
            bm = F.max_pool1d(F.pad(starts[:, None], (lb - 1, 0)), lb, 1)[:, 0, :L] > 0
            m = torch.where(V1._bern((B, 1), 0.25, dev) > 0, bm, iso)
        else:
            m = iso
        lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
        R = hi - lo + 1e-9
        _, _, sc = V1.robust_scales(x)
        std = torch.where(V1._bern((B, 1), 0.8, dev) > 0, R * V1._logu((B, 1), 0.02, 6.0, dev),
                          sc * V1._logu((B, 1), 2.0, 50.0, dev))
        y = x + torch.randn(B, L, device=dev) * std
        if uniform:
            unif = lo + torch.rand(B, L, device=dev) * R
            y = torch.where(V1._bern((B, 1), 0.15, dev) > 0, unif, y)
        mode = torch.rand(B, 1, device=dev)
        mg = V1._u((B, 1), 0, 0.2, dev) * V1._bern((B, 1), 0.5, dev) * R
        lo2, W = lo - mg, R + 2 * mg
        u = torch.remainder((y - lo2) / W, 2.0)
        refl = lo2 + (1 - (1 - u).abs()) * W
        off = torch.maximum(V1._u((B, L), 0.005, 0.05, dev) * R, 1.5 * q)
        soft = torch.where(y > hi, hi - off, torch.where(y < lo, lo + off, y))
        y = torch.where(mode < 0.35, y, torch.where(mode < 0.7, refl, soft))
        if fixed:
            y = torch.where(q > 0, torch.round(y / q.clamp_min(1e-12)) * q, y)
            y = torch.where(m, y, x)
            return y, m & (y != x)
        y = torch.where(m, y, x)
        y = torch.where(q > 0, torch.round(y / q.clamp_min(1e-12)) * q, y)
        return y, y != x

    def gen_clean(B, L, dev, quant=name != "noquant", one=name == "ar1"):
        if one:
            x = V1._unit(V1.f_stationary(B, L, dev))
        else:
            allx = torch.stack([V1._unit(f(B, L, dev)) for f in V1.FAMS], 0)
            a = torch.randint(0, len(V1.FAMS), (B,), device=dev)
            b = torch.randint(0, len(V1.FAMS), (B,), device=dev)
            ar = torch.arange(B, device=dev)
            x = allx[a, ar]
            mix = V1._bern((B, 1), 0.25, dev) * V1._u((B, 1), 0.1, 1.0, dev)
            x = V1._unit(x + mix * allx[b, ar])
        x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        q = V1._logu((B, 1), 1e-4, 0.05, dev) * V1._bern((B, 1), 0.5, dev)
        if not quant:
            q = torch.zeros_like(q)
        x = torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)
        return x, q

    if name == "nopeaks":
        N2.legit_peaks = lambda x, dev: x
    elif name in ("nobursts", "nouniform"):
        V1.inject = inject
    else:
        V1.gen_clean = gen_clean

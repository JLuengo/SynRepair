"""Configure feature extraction and the detector from a dictionary or JSON file for the sensitivity analysis.
Usage: import icl_net2v"""
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import icl_eval_loaders as ld
import icl_net as V1
import icl_net2 as N2

comp, decomp = V1.comp, V1.decomp
EPS32 = torch.finfo(torch.float32).eps
TINY32 = torch.finfo(torch.float32).tiny

DEFAULTS = {
    "v2": {"mode": "v2", "ks": [3, 9, 27, 81], "anchor_k": 9, "pmin": 8, "ratio_min": 12.0, "band": 8, "winsor": 5.0,
           "det_div": 4, "det_cap": 1001, "lsg_div": 10.0, "floor": 1e-3, "grid_thr": 0.6},
    "v2d": {"mode": "v2d", "ks": [3, 9, 27], "anchor_k": 27, "bmax": 6, "grid_thr": 0.5},
}
CFG = dict(DEFAULTS["v2"])


def configure(cfg):
    """cfg: dict (or path of a JSON file) with "mode" and any constants to override -> the full configuration"""
    if isinstance(cfg, str):
        cfg = json.load(open(cfg))
    full = dict(DEFAULTS[cfg.get("mode", "v2")])
    full.update({k: v for k, v in cfg.items() if k in full})
    CFG.clear()
    CFG.update(full)
    return dict(CFG)


def grid_decimals(x, thr=None):
    """smallest p in 0..8 with more than half (thr = 0.5) or at least a share thr (otherwise) of the values of the
    numpy array x on the grid 10^-p (icl_eval_loaders.grid_decimals: thr = 0.6)"""
    thr = CFG["grid_thr"] if thr is None else thr
    for p in range(0, 9):
        sh = ld.on_grid(x, p).mean()
        if (sh > thr) if thr == 0.5 else (sh >= thr):
            return p
    return 8


def snap(X, thr=None):
    """X (L, D) -> every channel rounded to its decimal grid"""
    return np.column_stack([np.round(X[:, d], grid_decimals(X[:, d], thr)) for d in range(X.shape[1])])


def n_features(cfg=None):
    cfg = cfg or CFG
    return 3 * len(cfg["ks"]) + 2 + 4 + 2 + 1


# ----------------------------------------------------------------------------------------------- mode v2
def scales_v2(x, floor):
    med = x.median(dim=1, keepdim=True).values
    q = torch.quantile(x, torch.tensor([0.1, 0.25, 0.75, 0.9], device=x.device), dim=1).T
    g = torch.maximum(q[:, 2] - q[:, 1], (q[:, 3] - q[:, 0]) / 2.0)[:, None] + 1e-9 * med.abs() + 1e-12
    d = (x[:, 1:] - x[:, :-1]).abs()
    s1 = 1.4826 * d.median(dim=1, keepdim=True).values
    dn = torch.where(d > 0, d, torch.full_like(d, float("nan")))
    s2 = torch.nanmedian(dn, dim=1, keepdim=True).values
    s2 = torch.where(torch.isfinite(s2), s2, torch.zeros_like(s2))
    s = torch.maximum(torch.maximum(s1, s2), floor * g)
    return med, g, s


def periods_v2(x, med, g, cfg, top=2):
    """icl_net2.periods with its constants taken from cfg"""
    B, L = x.shape
    z = ((x - med) / g).clamp(-cfg["winsor"], cfg["winsor"])
    W = max(3, min(cfg["det_cap"], (L // cfg["det_div"]) | 1))
    c = F.pad(torch.cumsum(F.pad(z, (1, 0)), 1), (0, 0))
    half = W // 2
    idx = torch.arange(L, device=x.device)
    lo, hi = (idx - half).clamp(0, L), (idx + half + 1).clamp(0, L)
    trend = (c[:, hi] - c[:, lo]) / (hi - lo).float()
    z = z - trend
    pw = torch.fft.rfft(z, dim=1).abs().pow(2)
    f = torch.arange(pw.shape[1], device=x.device)
    per = L / f.clamp(min=1).float()
    ok = (per >= cfg["pmin"]) & (per <= L / 3)
    band = cfg["band"]
    pwp = F.pad(pw[:, None], (band, band), mode="replicate")[:, 0]
    loc = pwp.unfold(1, 2 * band + 1, 1).median(dim=-1).values + 1e-12
    r = torch.where(ok[None], pw / loc, torch.zeros_like(pw))
    Ps, valid = [], []
    for _ in range(top):
        j = r.argmax(1)
        P = (L / j.clamp(min=1).float()).round().long()
        Ps.append(P)
        valid.append(r.gather(1, j[:, None])[:, 0] > cfg["ratio_min"])
        pj = per[None].expand(B, -1)
        near = (pj - P[:, None].float()).abs() < 0.1 * P[:, None].float()
        r = torch.where(near, torch.zeros_like(r), r)
    return torch.stack(Ps, 1), torch.stack(valid, 1)


# ----------------------------------------------------------------------------------------------- mode v2d
def scales_v2d(x):
    """g = 1.4826 MAD (SD where the MAD is zero; eps32 |median| where both are zero; the smallest normal float32 if
    that is zero too); s = max(1.4826 med|dx|, med|dx != 0|, eps32 g)"""
    med = x.median(dim=1, keepdim=True).values
    g = 1.4826 * (x - med).abs().median(dim=1, keepdim=True).values
    g = torch.where(g > 0, g, x.std(dim=1, keepdim=True))
    g = torch.where(g > 0, g, EPS32 * med.abs())
    g = torch.where(g > 0, g, torch.full_like(g, TINY32))
    d = (x[:, 1:] - x[:, :-1]).abs()
    s1 = 1.4826 * d.median(dim=1, keepdim=True).values
    dn = torch.where(d > 0, d, torch.full_like(d, float("nan")))
    s2 = torch.nanmedian(dn, dim=1, keepdim=True).values
    s2 = torch.where(torch.isfinite(s2), s2, torch.zeros_like(s2))
    s = torch.maximum(torch.maximum(s1, s2), EPS32 * g)
    return med, g, s


def periods_acf(x, med, g, bmax, top=2):
    """period candidates from the autocorrelation r of the robust z-scores (x - med) / g, clipped at the universal
    threshold sqrt(2 ln L) and detrended by a centred moving average as wide as the longest period searched (L / 4):
    over the lags [bmax + 1, floor(L / 4)], one candidate per positive lobe of r (its maximum, kept if it is a local
    maximum); the first period is the candidate with the largest r, the second the next one not within (k + 1) / 2 lags
    of the k-th multiple of the first (the rounding of a non-integer period). Strength of a candidate: the Bartlett z = r_P / sqrt((1 + 2 sum_{j < P} r_j^2) / L).
    -> P (B, top) long, strength (B, top) float (0 where there is no candidate)"""
    B, L = x.shape
    pmin, pmax = bmax + 1, L // 4
    dev = x.device
    if pmax < pmin:
        return torch.full((B, top), pmin, dtype=torch.long, device=dev), torch.zeros(B, top, device=dev)
    c = math.sqrt(2.0 * math.log(L))
    z = ((x - med) / g).clamp(-c, c)
    W = (L // 4) | 1
    cum = F.pad(torch.cumsum(z, 1), (1, 0))
    half = W // 2
    idx = torch.arange(L, device=dev)
    lo, hi = (idx - half).clamp(0, L), (idx + half + 1).clamp(0, L)
    d = z - (cum[:, hi] - cum[:, lo]) / (hi - lo).float()
    d = d - d.mean(dim=1, keepdim=True)
    nfft = 1 << (2 * L - 1).bit_length()
    fd = torch.fft.rfft(d, n=nfft)
    ac = torch.fft.irfft(fd.real.pow(2) + fd.imag.pow(2), n=nfft)[:, :L]
    r = ac / ac[:, :1].clamp_min(TINY32)
    cs = torch.cumsum(r[:, 1:].pow(2), dim=1)                 # cs[:, k - 1] = sum_{j = 1..k} r_j^2
    lags = torch.arange(pmin, pmax + 1, device=dev)
    rp = r[:, lags]
    zb = rp / torch.sqrt((1.0 + 2.0 * cs[:, lags - 2]) / L)
    pos = rp > 0
    start = pos & ~torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), pos[:, :-1]], 1)
    run = torch.cumsum(start.long(), 1) * pos.long()           # lobe number, 0 outside the lobes
    ninf = torch.full_like(rp, -math.inf)
    runmax = torch.full((B, len(lags) + 1), -math.inf, device=dev).scatter_reduce(
        1, run, torch.where(pos, rp, ninf), reduce="amax")
    cand = pos & (rp >= runmax.gather(1, run)) & (rp >= r[:, lags - 1]) & (rp >= r[:, lags + 1])
    score = torch.where(cand, rp, ninf)
    Ps, st = [], []
    for _ in range(top):
        best, j = score.max(dim=1)
        ok = torch.isfinite(best)
        P = lags[j]
        Ps.append(torch.where(ok, P, torch.full_like(P, pmin)))
        st.append(torch.where(ok, zb.gather(1, j[:, None])[:, 0], torch.zeros_like(best)))
        k = torch.round(lags[None].float() / P[:, None].float())
        near = (k >= 1) & ((lags[None].float() - k * P[:, None].float()).abs() <= (k + 1) / 2)
        score = torch.where(near, ninf, score)
    return torch.stack(Ps, 1), torch.stack(st, 1)


# ----------------------------------------------------------------------------------------------- features
def features2(x, m1=None):
    """x (B, L) dirty series (snapped to its grid; points of m1 already interpolated) -> feats (B, NF, L), anchor, s"""
    cfg = CFG
    v2d = cfg["mode"] == "v2d"
    if v2d:
        med, g, s = scales_v2d(x)
    else:
        med, g, s = scales_v2(x, cfg["floor"])
    ch = []
    anchor = None
    for k in cfg["ks"]:
        lft, rgt = N2.side_medians(x, k)
        ch += [comp((x - lft) / s), comp((x - rgt) / s), comp((rgt - lft) / s)]
        if k == cfg["anchor_k"]:
            anchor = 0.5 * (lft + rgt)
    lsg = torch.log(s / g)
    ch += [comp((x - med) / g), (comp(lsg) if v2d else lsg / cfg["lsg_div"]).expand_as(x)]
    if v2d:
        P, strength = periods_acf(x, med, g, cfg["bmax"])
        valid = strength > 0
    else:
        P, valid = periods_v2(x, med, g, cfg)
    for i in range(P.shape[1]):
        st = torch.stack([N2.shifted(x, P[:, i]), N2.shifted(x, -P[:, i]), N2.shifted(x, 2 * P[:, i]),
                          N2.shifted(x, -2 * P[:, i])], 0)
        mp = torch.nanmedian(st, dim=0).values
        res = torch.where(torch.isfinite(mp), comp((x - mp) / s), torch.zeros_like(x))
        v = valid[:, i:i + 1].float()
        w = comp(strength[:, i:i + 1]) if v2d else v       # v2d: the Bartlett z of the candidate; v2: validity
        ch += [res * v, w.expand_as(x) * torch.isfinite(mp).float()]
    xp = torch.cat([x[:, :1], x[:, :-1]], 1)
    xn = torch.cat([x[:, 1:], x[:, -1:]], 1)
    ch += [comp((x - xp) / s), comp((xn - x) / s)]
    ch += [torch.zeros_like(x) if m1 is None else m1.float()]
    return torch.stack(ch, 1), anchor, s


class RepairNet2(N2.RepairNet2):
    """icl_net2.RepairNet2 with as many input channels as the configured features"""

    def __init__(self, c=128, stacks=2, max_pow=8):
        super().__init__(c=c, stacks=stacks, max_pow=max_pow)
        if n_features() != N2.NF2:                      # same initialisation draws as icl_net2 when the count matches
            self.inp = nn.Conv1d(n_features(), c, 1)


def patch():
    """make icl_net2.features2 / RepairNet2 follow this module (for scripts that look them up at call time)"""
    N2.features2 = features2
    N2.RepairNet2 = RepairNet2

"""Compute side medians, periodic residuals and mask features. Generate training batches and predict logits
and value estimates.
Usage: import icl_net2"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

import icl_net as V1

KS = (3, 9, 27, 81)
NF2 = 3 * len(KS) + 2 + 4 + 2 + 1      # side medians, global, periods, local diffs, pass-1 mask
comp, decomp = V1.comp, V1.decomp


# ----------------------------------------------------------------------------------------------- scales and features
def scales2(x):
    med = x.median(dim=1, keepdim=True).values
    q = torch.quantile(x, torch.tensor([0.1, 0.25, 0.75, 0.9], device=x.device), dim=1).T
    g = torch.maximum(q[:, 2] - q[:, 1], (q[:, 3] - q[:, 0]) / 2.0)[:, None] + 1e-9 * med.abs() + 1e-12
    d = (x[:, 1:] - x[:, :-1]).abs()
    s1 = 1.4826 * d.median(dim=1, keepdim=True).values
    dn = torch.where(d > 0, d, torch.full_like(d, float("nan")))
    s2 = torch.nanmedian(dn, dim=1, keepdim=True).values
    s2 = torch.where(torch.isfinite(s2), s2, torch.zeros_like(s2))
    s = torch.maximum(torch.maximum(s1, s2), 1e-3 * g)
    return med, g, s


def side_medians(x, k):
    """median of the k values strictly left / right of each point (edges replicated)"""
    xp = F.pad(x[:, None, :], (k, k), mode="replicate")[:, 0]
    w = xp.unfold(1, k, 1).median(dim=-1).values          # window starting at j covers xp[j : j + k]
    L = x.shape[1]
    left = w[:, 0:L]                                       # xp[t : t + k] = x[t - k : t]
    right = w[:, k + 1:k + 1 + L]                          # x[t + 1 : t + k + 1]
    return left, right


def periods(x, med, g, top=2, pmin=8, ratio_min=12.0):
    """top periods from the periodogram of the winsorised, detrended series; -> (B, top) long, valid (B, top) bool"""
    B, L = x.shape
    z = ((x - med) / g).clamp(-5, 5)
    W = max(3, min(1001, (L // 4) | 1))
    c = F.pad(torch.cumsum(F.pad(z, (1, 0)), 1), (0, 0))
    half = W // 2
    idx = torch.arange(L, device=x.device)
    lo, hi = (idx - half).clamp(0, L), (idx + half + 1).clamp(0, L)
    trend = (c[:, hi] - c[:, lo]) / (hi - lo).float()
    z = z - trend
    pw = torch.fft.rfft(z, dim=1).abs().pow(2)            # (B, L//2 + 1)
    f = torch.arange(pw.shape[1], device=x.device)
    per = L / f.clamp(min=1).float()
    ok = (per >= pmin) & (per <= L / 3)
    band = 8
    pwp = F.pad(pw[:, None], (band, band), mode="replicate")[:, 0]
    loc = pwp.unfold(1, 2 * band + 1, 1).median(dim=-1).values + 1e-12
    r = torch.where(ok[None], pw / loc, torch.zeros_like(pw))
    Ps, valid = [], []
    for _ in range(top):
        j = r.argmax(1)
        P = (L / j.clamp(min=1).float()).round().long()
        Ps.append(P)
        valid.append(r.gather(1, j[:, None])[:, 0] > ratio_min)
        pj = per[None].expand(B, -1)
        near = (pj - P[:, None].float()).abs() < 0.1 * P[:, None].float()
        r = torch.where(near, torch.zeros_like(r), r)
    return torch.stack(Ps, 1), torch.stack(valid, 1)


def shifted(x, lag):
    """x shifted by a per-row lag (B,) long: out[b, t] = x[b, t - lag[b]] where valid, else nan"""
    B, L = x.shape
    t = torch.arange(L, device=x.device)[None] - lag[:, None]
    ok = (t >= 0) & (t < L)
    out = x.gather(1, t.clamp(0, L - 1))
    return torch.where(ok, out, torch.full_like(out, float("nan")))


def features2(x, m1=None):
    """x (B, L) dirty series (snapped to its grid; points of m1 already interpolated) -> feats (B, NF2, L), anchor, s"""
    B, L = x.shape
    med, g, s = scales2(x)
    ch = []
    anchor = None
    for k in KS:
        lft, rgt = side_medians(x, k)
        ch += [comp((x - lft) / s), comp((x - rgt) / s), comp((rgt - lft) / s)]
        if k == 9:
            anchor = 0.5 * (lft + rgt)
    ch += [comp((x - med) / g), torch.log(s / g).expand_as(x) / 10.0]
    P, valid = periods(x, med, g)
    for i in range(P.shape[1]):
        st = torch.stack([shifted(x, P[:, i]), shifted(x, -P[:, i]), shifted(x, 2 * P[:, i]), shifted(x, -2 * P[:, i])], 0)
        mp = torch.nanmedian(st, dim=0).values
        res = torch.where(torch.isfinite(mp), comp((x - mp) / s), torch.zeros_like(x))
        v = valid[:, i:i + 1].float()
        ch += [res * v, v.expand_as(x) * torch.isfinite(mp).float()]
    xp = torch.cat([x[:, :1], x[:, :-1]], 1)
    xn = torch.cat([x[:, 1:], x[:, -1:]], 1)
    ch += [comp((x - xp) / s), comp((xn - x) / s)]
    ch += [torch.zeros_like(x) if m1 is None else m1.float()]
    return torch.stack(ch, 1), anchor, s


def interp_mask(x, m):
    """linear interpolation (in index) of the points of m from the nearest unmasked neighbours, per row"""
    B, L = x.shape
    idx = torch.arange(L, device=x.device)[None].expand(B, -1)
    keep = ~m
    li = torch.where(keep, idx, torch.full_like(idx, -1)).cummax(1).values
    ri = torch.where(keep, idx, torch.full_like(idx, L)).flip(1).cummin(1).values.flip(1)
    has_l, has_r = li >= 0, ri < L
    xl = x.gather(1, li.clamp(0, L - 1))
    xr = x.gather(1, ri.clamp(0, L - 1))
    w = (idx - li).float() / (ri - li).clamp(min=1).float()
    y = torch.where(has_l & has_r, xl + w * (xr - xl), torch.where(has_l, xl, xr))
    return torch.where(m & (has_l | has_r), y, x)


# ----------------------------------------------------------------------------------------------- network
class RepairNet2(nn.Module):
    def __init__(self, c=128, stacks=2, max_pow=8):
        super().__init__()
        self.inp = nn.Conv1d(NF2, c, 1)
        self.blocks = nn.ModuleList([V1.Block(c, 2 ** k) for _ in range(stacks) for k in range(max_pow + 1)])
        self.norm = V1.ChanLN(c)
        self.head = nn.Conv1d(c, 2, 1)

    def forward(self, f):
        h = self.inp(f)
        for b in self.blocks:
            h = b(h)
        return self.head(F.gelu(self.norm(h)))


# ----------------------------------------------------------------------------------------------- prior additions
def legit_peaks(x, dev):
    """add legitimate narrow peaks (1-5 points, smooth shape) to a fraction of the series"""
    B, L = x.shape
    rate = V1._logu((B, 1), 1e-4, 5e-3, dev) * V1._bern((B, 1), 0.4, dev)
    starts = (torch.rand(B, L, device=dev) < rate).float() * torch.randn(B, L, device=dev) * V1._u((B, 1), 0.5, 4.0, dev)
    w = random.choice([1, 2, 3, 4, 5])
    ker = torch.hann_window(w + 2, periodic=False, device=dev)[1:-1] if w > 1 else torch.ones(1, device=dev)
    pk = F.conv1d(F.pad(starts[:, None], (w - 1, 0)), ker.flip(0)[None, None]).squeeze(1)[:, :L]
    return x + pk


def mixed_grid(x, q, dev):
    """with prob 0.3: a fraction of points sits on a finer grid q / k; returns (x, fine step) for rounding the dirty data"""
    B, L = x.shape
    use = (V1._bern((B, 1), 0.3, dev) > 0) & (q > 0)
    k = torch.tensor([2.0, 4.0, 5.0, 8.0, 10.0], device=dev)[torch.randint(0, 5, (B, 1), device=dev)]
    qf = torch.where(use, q / k, q)
    frac = V1._u((B, 1), 0.05, 0.4, dev)
    fine = torch.rand(B, L, device=dev) < frac
    xf = torch.round(x / qf.clamp_min(1e-12)) * qf
    return torch.where(use & fine, xf, x), qf


def batch2(B, L, dev):
    """-> dirty input after the simulated first pass, m1, original dirty, clean, mask"""
    x, q = V1.gen_clean(B, L, dev)
    x = legit_peaks(x, dev)
    x = torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)
    x, qf = mixed_grid(x, q, dev)
    y, m = V1.inject(x, qf, dev)
    # simulated first pass: some true errors and a few clean points already interpolated (half of the batch)
    keep = V1._u((B, 1), 0.0, 1.0, dev)
    fp = V1._u((B, 1), 0.0, 0.03, dev)
    m1 = (m & (torch.rand(B, L, device=dev) < keep)) | (~m & (torch.rand(B, L, device=dev) < fp))
    m1 = m1 & (V1._bern((B, 1), 0.5, dev) > 0)
    yin = interp_mask(y, m1)
    return yin, m1, y, x, m

"""Generate training batches and compute masked residual features for detection, value estimation and
interpolation benefit.
Usage: import icl_net4"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import icl_net as V1
import icl_net2 as N2

NF4 = N2.NF2 + 1
comp, decomp = V1.comp, V1.decomp


def gen_clean_raw(B, L, dev):
    """like icl_net.gen_clean but also returns the unquantised series"""
    allx = torch.stack([V1._unit(f(B, L, dev)) for f in V1.FAMS], 0)
    a = torch.randint(0, len(V1.FAMS), (B,), device=dev)
    b = torch.randint(0, len(V1.FAMS), (B,), device=dev)
    ar = torch.arange(B, device=dev)
    mix = V1._bern((B, 1), 0.25, dev) * V1._u((B, 1), 0.1, 1.0, dev)
    x = V1._unit(allx[a, ar] + mix * allx[b, ar])
    x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    q = V1._logu((B, 1), 1e-4, 0.05, dev) * V1._bern((B, 1), 0.5, dev)
    return x, q


def quantise(x, q):
    return torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)


def legit_transients(x, dev, p_on=0.5, rate_lo=1e-3, rate_hi=2e-2, amp_hi=4.0):
    """prior p2 / p3: a series-level regime of legitimate short transients (1-3 points) whose size overlaps the errors
    (p6: a milder regime, p_on 0.2, rates 5e-4..1e-2, amplitudes up to 2.5; p7: a dense regime, p_on 0.3,
    rates 1e-2..6e-2, amplitudes up to 3, for series such as FRED with about 4 % legitimate one-point spikes)"""
    B, L = x.shape
    on = V1._bern((B, 1), p_on, dev)
    rate = V1._logu((B, 1), rate_lo, rate_hi, dev) * on
    amp = V1._u((B, 1), 0.5, amp_hi, dev)
    starts = (torch.rand(B, L, device=dev) < rate).float() * torch.randn(B, L, device=dev) * amp
    w = 1 if torch.rand(1).item() < 0.6 else (2 if torch.rand(1).item() < 0.6 else 3)
    ker = torch.hann_window(w + 2, periodic=False, device=dev)[1:-1] if w > 1 else torch.ones(1, device=dev)
    pk = F.conv1d(F.pad(starts[:, None], (w - 1, 0)), ker.flip(0)[None, None]).squeeze(1)[:, :L]
    return x + pk


def family_values(x, dev, spread=5.0):
    """prior p2: candidate values from the public error family: Gaussian with std 0.3 x |level| (random level offset,
    the features are shift-invariant), truncated continuously to a randomly widened clean range (no atoms)"""
    B, L = x.shape
    level = x.mean(1, keepdim=True) + torch.randn(B, 1, device=dev) * spread
    sd = 0.3 * level.abs() + 1e-6
    lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    mg = V1._u((B, 1), 0.0, 0.3, dev) * (hi - lo) * V1._bern((B, 1), 0.5, dev)
    a, b = (lo - mg - x) / sd, (hi + mg - x) / sd
    Phi = lambda z: 0.5 * (1 + torch.erf(z / 2 ** 0.5))
    u = Phi(a) + torch.rand(B, L, device=dev) * (Phi(b) - Phi(a))
    z = 2 ** 0.5 * torch.erfinv((2 * u - 1).clamp(-1 + 1e-7, 1 - 1e-7))
    return x + z * sd


def batch4(B, L, dev, prior="base"):
    """-> clean x, dirty y, mask m. prior "base": mixed grids; "p2": + transient regime and half
    of the series corrupted with values from the public error family (level spread 5); "p3": transient regime only;
    "p4": base + half of the series with family errors of moderate scale (level spread 0.5)"""
    xr, q = gen_clean_raw(B, L, dev)
    if prior in ("p2", "p3"):
        xr = legit_transients(xr, dev)
    elif prior == "p6":
        xr = legit_transients(N2.legit_peaks(xr, dev), dev, 0.2, 5e-4, 1e-2, 2.5)
    elif prior == "p7":
        xr = legit_transients(N2.legit_peaks(xr, dev), dev, 0.3, 1e-2, 6e-2, 3.0)
    else:
        xr = N2.legit_peaks(xr, dev)
    use = (V1._bern((B, 1), 0.3, dev) > 0) & (q > 0)
    k = torch.tensor([2.0, 4.0, 5.0, 8.0, 10.0], device=dev)[torch.randint(0, 5, (B, 1), device=dev)]
    qf = torch.where(use, q / k, q)
    frac = V1._u((B, 1), 0.05, 0.4, dev)
    fine_clean = use & (torch.rand(B, L, device=dev) < frac)
    qpt_clean = torch.where(fine_clean, qf.expand(B, L), q.expand(B, L))
    x = torch.where(qpt_clean > 0, torch.round(xr / qpt_clean.clamp_min(1e-12)) * qpt_clean, xr)
    fine_dirty = use & (torch.rand(B, L, device=dev) < frac)      # same grid policy for corrupted values
    qpt_dirty = torch.where(fine_dirty, qf.expand(B, L), q.expand(B, L))
    y, m = V1.inject(x, q, dev, qpt=qpt_dirty)
    if prior in ("p2", "p4"):
        fam = V1._bern((B, 1), 0.5, dev) > 0
        cand = family_values(x, dev, 5.0 if prior == "p2" else 0.5)
        cand = torch.where(qpt_dirty > 0, torch.round(cand / qpt_dirty.clamp_min(1e-12)) * qpt_dirty, cand)
        yf = torch.where(m, cand, x)
        y = torch.where(fam, yf, y)
        m = m & (y != x)
    return x, y, m


def strict_interp(y, mask):
    """for every t: linear interpolation from the nearest positions outside `mask`, strictly left and right of t"""
    B, L = y.shape
    idx = torch.arange(L, device=y.device)[None].expand(B, -1)
    keep = ~mask
    lpos = torch.where(keep, idx, torch.full_like(idx, -1)).cummax(1).values           # <= t
    lpos = torch.cat([torch.full_like(lpos[:, :1], -1), lpos[:, :-1]], 1)                # < t
    rpos = torch.where(keep, idx, torch.full_like(idx, L)).flip(1).cummin(1).values.flip(1)
    rpos = torch.cat([rpos[:, 1:], torch.full_like(rpos[:, :1], L)], 1)                 # > t
    hl, hr = lpos >= 0, rpos < L
    yl = y.gather(1, lpos.clamp(0, L - 1))
    yr = y.gather(1, rpos.clamp(0, L - 1))
    w = (idx - lpos).float() / (rpos - lpos).clamp(min=1).float()
    return torch.where(hl & hr, yl + w * (yr - yl), torch.where(hl, yl, torch.where(hr, yr, y)))


def features4(x_in, m1, y_orig, s_ref=None):
    """Add the residual of the observed value at masked points to the features of the interpolated input."""
    f, anchor, s = N2.features2(x_in, m1)
    if m1 is None:
        res = torch.zeros_like(x_in)
    else:
        res = torch.where(m1, comp((y_orig - x_in) / s), torch.zeros_like(x_in))
    return torch.cat([f, res[:, None]], 1), anchor, s


class RepairNet4(nn.Module):
    def __init__(self, c=128, stacks=2, max_pow=8):
        super().__init__()
        self.inp = nn.Conv1d(NF4, c, 1)
        self.blocks = nn.ModuleList([V1.Block(c, 2 ** k) for _ in range(stacks) for k in range(max_pow + 1)])
        self.norm = V1.ChanLN(c)
        self.head = nn.Conv1d(c, 3, 1)

    def forward(self, f):
        h = self.inp(f)
        for b in self.blocks:
            h = b(h)
        return self.head(F.gelu(self.norm(h)))

    def init_from_v2(self, sd):
        own = self.state_dict()
        for k, v in sd.items():
            if k == "inp.weight":
                own[k][:, :v.shape[1]] = v
                own[k][:, v.shape[1]:] = 0.0
            elif k in ("head.weight", "head.bias"):
                own[k][:v.shape[0]] = v
                own[k][v.shape[0]:] = 0.0
            elif k in own and own[k].shape == v.shape:
                own[k] = v
        self.load_state_dict(own)

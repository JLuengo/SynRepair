"""Generate clean series and inject errors. Provide feature extraction and convolutional blocks for the
detector.
Usage: import icl_net"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

NF = 6  # input channels


# ----------------------------------------------------------------------------------------------- helpers
def comp(z):
    return torch.sign(z) * torch.log1p(z.abs())


def decomp(y):
    return torch.sign(y) * torch.expm1(y.abs().clamp(max=40.0))


def rolling_median(x, w):
    """x (B, L) -> centred rolling median of odd width w, edges replicated"""
    p = w // 2
    xp = F.pad(x[:, None, :], (p, p), mode="replicate")[:, 0]
    return xp.unfold(1, w, 1).median(dim=-1).values


def robust_scales(x):
    """x (B, L) -> median (B,1), global scale (B,1), step scale s (B,1); robust to a minority of gross errors"""
    med = x.median(dim=1, keepdim=True).values
    qs = torch.tensor([0.1, 0.25, 0.75, 0.9], device=x.device, dtype=x.dtype)
    q = torch.quantile(x, qs, dim=1).T                       # (B, 4)
    g = torch.maximum(q[:, 2] - q[:, 1], (q[:, 3] - q[:, 0]) / 2.0)[:, None]
    g = g + 1e-9 * med.abs() + 1e-12
    d = (x[:, 1:] - x[:, :-1]).abs()
    qd = torch.quantile(d, torch.tensor([0.5, 0.75, 0.9], device=x.device, dtype=x.dtype), dim=1).T
    s = 1.4826 * qd[:, 0]
    s = torch.where(s > 0, s, qd[:, 1] / 1.15)
    s = torch.where(s > 0, s, qd[:, 2] / 1.645)
    s = torch.maximum(s[:, None], 1e-6 * g)
    return med, g, s


def features(x):
    """x (B, L) dirty series (already rounded to its grid) -> feats (B, NF, L), rolling median (B, L), s (B, 1)"""
    med, g, s = robust_scales(x)
    rm = rolling_median(x, 101)
    r5 = rolling_median(x, 5)
    xp = torch.cat([x[:, :1], x[:, :-1]], 1)
    xn = torch.cat([x[:, 1:], x[:, -1:]], 1)
    f = torch.stack([comp((x - rm) / s), comp((x - r5) / s), comp((x - med) / g),
                     comp((x - xp) / s), comp((xn - x) / s), torch.log(s / g).expand_as(x) / 10.0], 1)
    return f, rm, s


# ----------------------------------------------------------------------------------------------- network
class ChanLN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.norm = ChanLN(c)
        self.conv = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.pw = nn.Conv1d(c, c, 1)

    def forward(self, x):
        return x + self.pw(F.gelu(self.conv(self.norm(x))))


class RepairNet(nn.Module):
    """bidirectional dilated residual CNN; outputs per point: dirty logit, clean value as comp((clean - rm) / s)"""

    def __init__(self, c=128, stacks=2, max_pow=10):
        super().__init__()
        self.inp = nn.Conv1d(NF, c, 1)
        self.blocks = nn.ModuleList([Block(c, 2 ** k) for _ in range(stacks) for k in range(max_pow + 1)])
        self.norm = ChanLN(c)
        self.head = nn.Conv1d(c, 2, 1)

    def forward(self, f):
        h = self.inp(f)
        for b in self.blocks:
            h = b(h)
        return self.head(F.gelu(self.norm(h)))


# ----------------------------------------------------------------------------------------------- prior
def _u(shape, lo, hi, dev):
    return torch.empty(shape, device=dev).uniform_(lo, hi)


def _logu(shape, lo, hi, dev):
    return torch.exp(_u(shape, math.log(lo), math.log(hi), dev))


def _bern(shape, p, dev):
    return (torch.rand(shape, device=dev) < p).float()


def ar1(B, L, phi, sigma, dev, K=1024, unit_var=True):
    """AR(1) by truncated convolution; phi, sigma (B, 1); phi may be negative"""
    k = torch.arange(K, device=dev, dtype=torch.float32)[None]
    sgn = torch.where((k % 2 == 1) & (phi < 0), -1.0, 1.0)
    ker = sgn * phi.abs() ** k                                  # (B, K)
    if unit_var:
        ker = ker / ker.pow(2).sum(1, keepdim=True).sqrt()
    e = torch.randn(1, B, L + K - 1, device=dev)
    y = F.conv1d(e, ker.flip(1)[:, None, :], groups=B)[0]
    return y * sigma


def ema(x, tau, dev, K=256):
    """causal exponential smoothing with time constant tau (B, 1), left edge replicated"""
    B, L = x.shape
    k = torch.arange(K, device=dev, dtype=torch.float32)[None]
    ker = torch.exp(-k / tau)
    ker = ker / ker.sum(1, keepdim=True)
    xp = F.pad(x[None], (K - 1, 0), mode="replicate")
    return F.conv1d(xp, ker.flip(1)[:, None, :], groups=B)[0]


def _unit(x):
    med = x.median(dim=1, keepdim=True).values
    q = torch.quantile(x, torch.tensor([0.1, 0.9], device=x.device), dim=1).T
    return (x - med) / (q[:, 1:] - q[:, :1] + 1e-9)


def f_walk(B, L, dev):
    nu = _u((B, 1), 2.2, 10.0, dev)
    g = torch.distributions.Gamma(nu / 2, torch.full_like(nu, 0.5)).sample((L,))[..., 0].T
    t = torch.randn(B, L, device=dev) / torch.sqrt(g / nu)
    logv = ar1(B, L, _u((B, 1), 0.98, 0.999, dev), _u((B, 1), 0.1, 0.8, dev), dev) * _bern((B, 1), 0.5, dev)
    return torch.cumsum(t * torch.exp(logv) + torch.randn(B, 1, device=dev) * 0.05, 1)


def f_tick(B, L, dev):
    p0 = _u((B, 1), 0.3, 0.95, dev)
    r = torch.rand(B, L, device=dev)
    st = torch.where(r < 0.1, -2.0, torch.where(r < 0.5, -1.0, torch.where(r < 0.9, 1.0, 2.0)))
    st = st * (torch.rand(B, L, device=dev) > p0)
    jumps = _bern((B, L), 1.0, dev) * (torch.rand(B, L, device=dev) < _logu((B, 1), 1e-4, 1e-2, dev))
    jumps = torch.round(jumps * torch.randn(B, L, device=dev) * _u((B, 1), 4, 20, dev))
    return torch.cumsum(st + jumps, 1)


def f_seasonal(B, L, dev):
    t = torch.arange(L, device=dev, dtype=torch.float32)[None]
    x = torch.zeros(B, L, device=dev)
    for c in range(3):
        on = 1.0 if c == 0 else _bern((B, 1), 0.6, dev)
        P = _logu((B, 1), 6, 2000, dev)
        H = torch.randint(1, 6, (B, 1), device=dev)
        for h in range(1, 6):
            a = _u((B, 1), 0.0, 1.0, dev) / h * (h <= H).float() * on
            x = x + a * torch.sin(2 * math.pi * h * t / P + _u((B, 1), 0, 2 * math.pi, dev))
    am = 1 + _u((B, 1), 0, 0.5, dev) * _bern((B, 1), 0.5, dev) * torch.sin(2 * math.pi * t / _logu((B, 1), 200, 20000, dev))
    x = x * am + ar1(B, L, _u((B, 1), 0.0, 0.95, dev), _logu((B, 1), 0.01, 1.0, dev), dev)
    return x + torch.randn(B, 1, device=dev) * t / L


def f_steps(B, L, dev):
    lam = _logu((B, 1), 5e-4, 2e-2, dev)
    lev = torch.cumsum((torch.rand(B, L, device=dev) < lam).float() * torch.randn(B, L, device=dev), 1)
    sm = ema(lev, _logu((B, 1), 1, 30, dev), dev)
    lev = torch.where(_bern((B, 1), 0.5, dev) > 0, sm, lev)
    return lev + torch.randn(B, L, device=dev) * _logu((B, 1), 1e-3, 0.3, dev)


def f_smooth(B, L, dev):
    v = ar1(B, L, _u((B, 1), 0.9, 0.999, dev), torch.ones(B, 1, device=dev), dev)
    x = _unit(torch.cumsum(v, 1))
    return x + torch.randn(B, L, device=dev) * _logu((B, 1), 1e-4, 0.1, dev)


def f_bursty(B, L, dev):
    t = torch.arange(L, device=dev, dtype=torch.float32)[None]
    base = torch.exp(ar1(B, L, _u((B, 1), 0.8, 0.99, dev), _u((B, 1), 0.05, 0.4, dev), dev))
    base = base * (1 + _u((B, 1), 0, 0.6, dev) * torch.sin(2 * math.pi * t / _logu((B, 1), 20, 1500, dev)))
    x = base * torch.exp(torch.randn(B, L, device=dev) * _u((B, 1), 0.02, 0.3, dev))
    sp = (torch.rand(B, L, device=dev) < _logu((B, 1), 1e-4, 3e-3, dev)).float()
    return x * (1 + sp * _u((B, L), 0.5, 3.0, dev))


def f_stationary(B, L, dev):
    return ar1(B, L, _u((B, 1), -0.5, 0.99, dev), torch.ones(B, 1, device=dev), dev)


def f_traj(B, L, dev):
    v = ar1(B, L, _u((B, 1), 0.95, 0.999, dev), torch.ones(B, 1, device=dev), dev) + torch.randn(B, 1, device=dev)
    sw = (torch.rand(B, L, device=dev) < _logu((B, 1), 1e-3, 2e-2, dev)).float()
    moving = (torch.cumsum(sw, 1) % 2 == 0).float()
    moving = torch.where(_bern((B, 1), 0.3, dev) > 0, torch.ones_like(moving), moving)
    return torch.cumsum(v * moving, 1)


def f_kpi(B, L, dev):
    t = torch.arange(L, device=dev, dtype=torch.float32)[None]
    P = _logu((B, 1), 50, 1500, dev)
    pat = torch.zeros(B, L, device=dev)
    dec = _u((B, 1), 0.5, 1.5, dev)
    for h in range(1, 9):
        pat = pat + _u((B, 1), 0, 1, dev) / h ** dec * torch.sin(2 * math.pi * h * t / P + _u((B, 1), 0, 6.28, dev))
    pat = _unit(pat)
    noise = torch.randn(B, L, device=dev) * _u((B, 1), 0.05, 1.0, dev) * (1 + _u((B, 1), 0, 1, dev) * (pat - pat.min(1, keepdim=True).values))
    shifts = torch.cumsum((torch.rand(B, L, device=dev) < _logu((B, 1), 1e-5, 1e-3, dev)).float() * torch.randn(B, L, device=dev), 1)
    return pat + noise + shifts


FAMS = [f_walk, f_tick, f_seasonal, f_steps, f_smooth, f_bursty, f_stationary, f_traj, f_kpi]


def gen_clean(B, L, dev):
    """-> clean series (B, L), unit scale, and quantisation step q (B, 1) (0 = continuous)"""
    allx = torch.stack([_unit(f(B, L, dev)) for f in FAMS], 0)          # (F, B, L)
    a = torch.randint(0, len(FAMS), (B,), device=dev)
    b = torch.randint(0, len(FAMS), (B,), device=dev)
    ar = torch.arange(B, device=dev)
    x = allx[a, ar]
    mix = _bern((B, 1), 0.25, dev) * _u((B, 1), 0.1, 1.0, dev)
    x = _unit(x + mix * allx[b, ar])
    x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    q = _logu((B, 1), 1e-4, 0.05, dev) * _bern((B, 1), 0.5, dev)
    x = torch.where(q > 0, torch.round(x / q.clamp_min(1e-12)) * q, x)
    return x, q


def inject(x, q, dev, qpt=None):
    """Return corrupted series and masks. Round candidates before insertion so unselected values stay exact.
    Supply qpt for a separate quantization step at each point."""
    B, L = x.shape
    r = _u((B, 1), 0.01, 0.35, dev)
    iso = torch.rand(B, L, device=dev) < r
    lb = random.choice([2, 3, 4, 5, 6])
    starts = (torch.rand(B, L, device=dev) < r / lb).float()
    bm = F.max_pool1d(F.pad(starts[:, None], (lb - 1, 0)), lb, 1)[:, 0, :L] > 0
    m = torch.where(_bern((B, 1), 0.25, dev) > 0, bm, iso)
    lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
    R = hi - lo + 1e-9
    _, _, sc = robust_scales(x)
    std = torch.where(_bern((B, 1), 0.8, dev) > 0, R * _logu((B, 1), 0.02, 6.0, dev), sc * _logu((B, 1), 2.0, 50.0, dev))
    y = x + torch.randn(B, L, device=dev) * std
    unif = lo + torch.rand(B, L, device=dev) * R
    y = torch.where(_bern((B, 1), 0.15, dev) > 0, unif, y)
    mode = torch.rand(B, 1, device=dev)
    # reflection into a range widened by a margin
    mg = _u((B, 1), 0, 0.2, dev) * _bern((B, 1), 0.5, dev) * R
    lo2, W = lo - mg, R + 2 * mg
    u = torch.remainder((y - lo2) / W, 2.0)
    refl = lo2 + (1 - (1 - u).abs()) * W
    # pull inside by at least 1.5 quantisation steps (never exactly at the extremes)
    off = torch.maximum(_u((B, L), 0.005, 0.05, dev) * R, 1.5 * q)
    soft = torch.where(y > hi, hi - off, torch.where(y < lo, lo + off, y))
    y = torch.where(mode < 0.35, y, torch.where(mode < 0.7, refl, soft))
    qq = q.expand(B, L) if qpt is None else qpt
    y = torch.where(qq > 0, torch.round(y / qq.clamp_min(1e-12)) * qq, y)
    y = torch.where(m, y, x)
    return y, m & (y != x)

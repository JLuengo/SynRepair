"""Combine channel logits into row decisions, optionally score individual cells and interpolate flagged
values.
Usage: import mv_head"""
import math

import numpy as np
import torch
import torch.nn as nn

import icl_net2 as N2
import rcommon as rc
from icl_eval_loaders import grid_decimals

NFH = 26
ROWMEAN = (10, 11)                    # inputs that carry information of the other channels (zeroed in "nopeer")
VAL_IDX = (0, 1, 3, 4, 18, 19)        # features2 channels: x - left / right median (k = 3, 9), first differences
W = 32
DMAX = 32                             # scope of the extension (E0)


# ----------------------------------------------------------------------------------------------- frozen v2
def _logit(net, f):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=f.is_cuda):
        return net(f)[:, 0].float().contiguous()


@torch.no_grad()
def v2_passes(net, Y):
    """the frozen two-pass row detector of ext_v2.run_v2 on a batch of recordings Y (E, D, L), D > 1.
    -> lg1, lg2r (per-channel logits of pass 1 and of pass 2 before merging), lg2 (merged, as returned by run_v2),
    R (E, L) final row mask, val (E, D, 6, L) local value features of pass 2, ok (E,) bool: the raw logits of both
    passes are finite (to be checked by the caller: a non-finite logit would silently drop out of the row decision)"""
    E, D, L = Y.shape
    x0 = Y.reshape(E * D, L)
    f1, _, _ = N2.features2(x0, None)
    lg1 = _logit(net, f1)
    m1 = (lg1.view(E, D, L).mean(1, keepdim=True) > 0).expand(E, D, L).reshape(E * D, L)
    f2, _, _ = N2.features2(N2.interp_mask(x0, m1), m1)
    lg2r = _logit(net, f2)
    lg2 = torch.where(m1, torch.maximum(lg2r, lg1), lg2r)
    return {"lg1": lg1.view(E, D, L), "lg2r": lg2r.view(E, D, L), "lg2": lg2.view(E, D, L),
            "R": lg2.view(E, D, L).mean(1) > 0, "val": f2[:, list(VAL_IDX)].view(E, D, len(VAL_IDX), L),
            "ok": (torch.isfinite(lg1) & torch.isfinite(lg2r)).view(E, D * L).all(1)}


# ----------------------------------------------------------------------------------------------- head inputs
def _shift(a, k):
    """a (..., L) -> a[t + k], edges replicated"""
    L = a.shape[-1]
    return a[..., (torch.arange(L, device=a.device) + k).clamp(0, L - 1)]


def _sc(a):
    return (a / 5.0).clamp(-6.0, 6.0)


def head_inputs(o):
    """o: output of v2_passes -> F (E, D, L, NFH) cell inputs, frac (E, D, L) share of the other channels with a
    positive pass-2 logit"""
    lg1, lg2r, R = o["lg1"], o["lg2r"], o["R"]
    E, D, L = lg1.shape
    if D < 2:
        raise ValueError("the head needs at least two channels (D = 1 is plain v2)")
    ch = [_sc(_shift(lg1, k)) for k in (-2, -1, 0, 1, 2)] + [_sc(_shift(lg2r, k)) for k in (-2, -1, 0, 1, 2)]
    ch += [_sc(lg1.mean(1, keepdim=True)).expand(E, D, L), _sc(o["lg2"].mean(1, keepdim=True)).expand(E, D, L)]
    for a in (lg1, lg2r):
        lft, rgt = N2.side_medians(a.reshape(E * D, L), 3)
        ch += [_sc(a - lft.view(E, D, L)), _sc(a - rgt.view(E, D, L))]
    ch += [o["val"][:, :, i] / 4.0 for i in range(len(VAL_IDX))]
    out = (~R)[:, None].expand(E, D, L)
    a = torch.where(out, lg2r, torch.full_like(lg2r, float("nan")))
    q = torch.nan_to_num(torch.nanquantile(a, torch.tensor([0.25, 0.5, 0.75], device=a.device), dim=2), nan=0.0)
    share = ((lg2r > 0) & out).float().sum(2) / out.float().sum(2).clamp(min=1.0)
    ch += [v[..., None].expand(E, D, L) for v in (_sc(q[1]), _sc(q[2] - q[0]), share)]
    ch += [torch.full_like(lg1, math.log(D) / math.log(32.0))]
    pos = (lg2r > 0).float()
    return torch.stack(ch, -1), (pos.sum(1, keepdim=True) - pos) / (D - 1)


class SparseHead(nn.Module):
    """DeepSets over channels: phi embeds each cell, the embeddings of the other channels at the same time step are
    pooled (mean, max), rho scores the cell. kind: "E" (main), "nopeer" (ablation: no pooled peers, no share of
    positive peers, no row-mean logits)"""

    def __init__(self, kind="E", w=W):
        super().__init__()
        if kind not in ("E", "nopeer"):
            raise ValueError(f"unknown kind of head: {kind}")
        self.kind = kind
        self.phi = nn.Sequential(nn.Linear(NFH, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        self.rho = nn.Sequential(nn.Linear(3 * w + 1, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, 1))
        nn.init.constant_(self.rho[-1].bias, -4.0)

    def forward(self, F, frac):
        if self.kind == "nopeer":
            F = F.clone()
            F[..., list(ROWMEAN)] = 0.0
        e = self.phi(F)                                               # (E, D, L, w)
        D = e.shape[1]
        loo_mean = (e.sum(1, keepdim=True) - e) / (D - 1)
        top = e.topk(2, dim=1)
        own = top.indices[:, :1] == torch.arange(D, device=e.device)[None, :, None, None]
        loo_max = torch.where(own, top.values[:, 1:2], top.values[:, :1])
        peer = torch.cat([loo_mean, loo_max, frac[..., None]], -1)
        if self.kind == "nopeer":
            peer = torch.zeros_like(peer)
        return self.rho(torch.cat([e, peer], -1))[..., 0]


# ----------------------------------------------------------------------------------------------- training target
KAPPA = 0.01                          # a repair must lower the squared error by more than (0.1 robust SD)^2
WCAP = 25.0                           # cap of |gain| in the weight of a cell, (5 robust SD)^2
RFLOOR = 0.01                         # floor of v2's scaled RMSE of a recording in its weight (the clean-input margin)
# head name -> (architecture, target, cells taken as flagged when the gain of a cell is computed):
#   target "gain": label 1[gain > 0], weight min(|gain|, WCAP) / max(v2's scaled RMSE of the recording, RFLOOR),
#   weighted BCE summed over the cells outside R and divided by all the cells of the recording;
#   target "changed": label "the cell was changed", weight 1, mean over the cells outside R.
#   flagged cells: "oracle" R and every changed cell; "self_R" / "self_O" R and the cells that the head of the
#   previous round of training flags (in the first round: R alone / as oracle).
# Every head decides at score 0.
HEADS = {"O": ("E", "gain", "oracle"), "SO": ("E", "gain", "self_O"), "SR": ("E", "gain", "self_R"),
         "O_nopeer": ("nopeer", "gain", "oracle"), "SO_nopeer": ("nopeer", "gain", "self_O"),
         "SR_nopeer": ("nopeer", "gain", "self_R"), "changed": ("E", "changed", None)}


def _anchors(flagged):
    """flagged (B, L) -> li, ri (B, L): index of the nearest unflagged cell strictly before / after each cell
    (-1 / L if there is none)"""
    B, L = flagged.shape
    idx = torch.arange(L, device=flagged.device)[None].expand(B, -1)
    keep = ~flagged
    li = torch.where(keep, idx, torch.full_like(idx, -1)).cummax(1).values
    ri = torch.where(keep, idx, torch.full_like(idx, L)).flip(1).cummin(1).values.flip(1)
    li = torch.cat([torch.full_like(li[:, :1], -1), li[:, :-1]], 1)
    ri = torch.cat([ri[:, 1:], torch.full_like(ri[:, :1], L)], 1)
    return li, ri


def toggle_gain(x, y, flagged, sp):
    """what flagging each cell is worth, the other flags held fixed: scaled squared error of the repaired channel
    with the cell kept minus the same with the cell flagged, minus KAPPA. The repair is the deployed one (linear
    interpolation in index of every flagged cell between its nearest unflagged neighbours, the nearest value at the
    ends), so the difference covers every output that changes: the cell itself and the flagged runs that touch it,
    which lose it as an anchor. It does not depend on whether the cell itself is in flagged. As in repair_torch, a
    channel with fewer than two unflagged cells stays as observed: with no other unflagged cell the gain is -KAPPA
    (nothing changes); with exactly one, keeping the cell repairs the whole channel from the two anchors and flagging
    it returns the channel as observed.
    x clean, y observed, flagged (E, D, L); sp (E, D, 1) robust spread of the clean channel. -> (E, D, L) float32."""
    E, D, L = y.shape
    B = E * D
    xd, yd, f = x.reshape(B, L).double(), y.reshape(B, L).double(), flagged.reshape(B, L)
    mu = xd.mean(1, keepdim=True)
    xd, yd = xd - mu, yd - mu                                         # differences only: less cancellation
    t = torch.arange(L, device=y.device, dtype=torch.float64)[None]
    z = torch.zeros(B, 1, dtype=torch.float64, device=y.device)
    X0 = torch.cat([z, xd.cumsum(1)], 1)                              # X0[k] = sum of x over cells < k
    X1 = torch.cat([z, (t * xd).cumsum(1)], 1)
    X2 = torch.cat([z, (xd * xd).cumsum(1)], 1)
    idx = torch.arange(L, device=y.device)[None].expand(B, -1)
    li, ri = _anchors(f)
    has_l, has_r = li >= 0, ri < L
    yl, yr = yd.gather(1, li.clamp(0, L - 1)), yd.gather(1, ri.clamp(0, L - 1))

    def seg(i, j, yi, yj, hl, hr):
        """squared error of the cells strictly between i and j when they are interpolated between the anchors at i
        (value yi, present if hl) and j (yj, present if hr)"""
        n = (j - i - 1).double()
        both = hl & hr
        beta = torch.where(both, (yj - yi) / (j - i).clamp(min=1).double(), torch.zeros_like(yi))
        base = torch.where(hl, yi, yj)
        sx = X0.gather(1, j) - X0.gather(1, i + 1)
        sux = X1.gather(1, j) - X1.gather(1, i + 1) - i.double() * sx
        sxx = X2.gather(1, j) - X2.gather(1, i + 1)
        su, suu = n * (n + 1) / 2, n * (n + 1) * (2 * n + 1) / 6
        s = base * base * n + 2 * base * beta * su + beta * beta * suu - 2 * base * sx - 2 * beta * sux + sxx
        return torch.where(hl | hr, s, torch.zeros_like(s)).clamp(min=0.0)

    yes, no = torch.ones_like(has_l), torch.zeros_like(has_l)
    fix = seg(li, ri, yl, yr, has_l, has_r)
    keep = seg(li, idx, yl, yd, has_l, yes) + (yd - xd) ** 2 + seg(idx, ri, yd, yr, yes, has_r)
    # exactly one other unflagged cell (at li or at ri): the kept side also repairs the cells beyond that anchor and
    # the flagged side is the channel as observed
    others = (~f).sum(1, keepdim=True) - (~f).long()                 # unflagged cells of the channel other than the cell
    xl, xr = xd.gather(1, li.clamp(0, L - 1)), xd.gather(1, ri.clamp(0, L - 1))
    beyond = torch.where(has_l, seg(torch.full_like(li, -1), li.clamp(min=0), yl, yl, no, yes) + (yl - xl) ** 2,
                         seg(ri.clamp(max=L - 1), torch.full_like(ri, L), yr, yr, yes, no) + (yr - xr) ** 2)
    observed = ((yd - xd) ** 2).sum(1, keepdim=True)
    d = torch.where(others >= 2, keep - fix, torch.where(others == 1, keep + beyond - observed, torch.zeros_like(fix)))
    return (d / sp.double().reshape(B, 1) ** 2 - KAPPA).float().view(E, D, L)


def target(kind, x, y, m, flagged, sp, rw):
    """label and weight of every cell. kind "changed": the cell was changed, weight 1. kind "gain": flagging the cell
    is worth it given the flagged cells, weight min(|gain|, WCAP) times the weight rw (E,) of the recording.
    -> t, w (E, D, L) float32"""
    if kind == "changed":
        return m.float(), torch.ones_like(m, dtype=torch.float32)
    g = toggle_gain(x, y, flagged, sp)
    return (g > 0).float(), g.abs().clamp(max=WCAP) * rw[:, None, None]


def recording_weight(x, y, Rf, sp):
    """1 / max(scaled RMSE of v2's repair of the recording, RFLOOR): to first order, what a change of the recording's
    mean squared error does to its RMSE. x, y, Rf (E, D, L) -> (E,) float32"""
    e2 = ((repair_torch(y, Rf) - x.double()) / sp) ** 2
    return (1.0 / e2.mean((1, 2)).sqrt().clamp(min=RFLOOR)).float()


# ----------------------------------------------------------------------------------------------- scores and repair
@torch.no_grad()
def scores(net, heads, Y):
    """-> o (v2_passes), {name: head score (E, D, L)}; head inputs only if a head is given"""
    o = v2_passes(net, Y)
    if not heads:
        return o, {}
    F, frac = head_inputs(o)
    return o, {k: h(F, frac) for k, h in heads.items()}


def repair_torch(Y, mask):
    """final repair of synthetic recordings (uniform time axis), as rcommon.interp_flagged: every channel is
    interpolated linearly (in index) at its own flagged cells between the nearest unflagged neighbours, the nearest
    value at the ends; a channel with fewer than two unflagged cells stays as observed. The arithmetic is in float64
    (the observations are float32 and a float32 result could round a repair away). Y, mask (..., L) -> float64"""
    L = Y.shape[-1]
    y, m = Y.reshape(-1, L).double(), mask.reshape(-1, L)
    m = m & ((~m).sum(1, keepdim=True) >= 2)
    idx = torch.arange(L, device=y.device)[None].expand(y.shape[0], -1)
    li = torch.where(~m, idx, torch.full_like(idx, -1)).cummax(1).values
    ri = torch.where(~m, idx, torch.full_like(idx, L)).flip(1).cummin(1).values.flip(1)
    has_l, has_r = li >= 0, ri < L
    yl, yr = y.gather(1, li.clamp(0, L - 1)), y.gather(1, ri.clamp(0, L - 1))
    w = (idx - li).double() / (ri - li).clamp(min=1).double()
    v = torch.where(has_l & has_r, yl + w * (yr - yl), torch.where(has_l, yl, yr))
    return torch.where(m & (has_l | has_r), v, y).view(Y.shape)


def repair_values(t, X, mask):
    """final repair of a real recording with more than one channel: every channel is interpolated linearly in time
    at its own flagged cells from the observed values, in float64 whatever the dtype of X (as repair_torch: a float32
    result could round a repair away). t (L,), X (L, D), mask (L, D) bool -> (L, D) float64"""
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack([rc.interp_flagged(t, X[:, d], mask[:, d]) for d in range(X.shape[1])])


@torch.no_grad()
def repair_recording(net, head, t, X, dev):
    """a real recording: t (L,) timestamps, X (L, D) observed values, 1 <= D <= 32. The network sees X snapped to the
    decimal grid of each channel; the final cell mask is R or (score > 0), where the score is the head's (head: a
    SparseHead), the merged pass-2 logit of the cell (head = "own": the own-logit rule) or absent (head None: plain
    v2); for D = 1 always the v2 rule lg > 0 and the repair of v2. Every channel is interpolated linearly in time at
    its own flagged cells, from the original values (D > 1: repair_values, float64). -> repaired (L, D), mask (L, D)"""
    L, D = X.shape
    if not (head is None or isinstance(head, SparseHead) or head == "own"):
        raise ValueError("head: None, a SparseHead or \"own\"")
    if not 1 <= D <= DMAX:
        raise ValueError("the extension is defined for at most 32 channels (fix a subset beforehand)")
    Xin = np.column_stack([np.round(X[:, d], grid_decimals(X[:, d])) for d in range(D)])
    Y = torch.tensor(Xin.T, dtype=torch.float32, device=dev)[None]
    if D == 1:
        x0 = Y[0]
        f1, _, _ = N2.features2(x0, None)
        lg1 = _logit(net, f1)
        m1 = lg1 > 0
        f2, _, _ = N2.features2(N2.interp_mask(x0, m1), m1)
        lg2 = _logit(net, f2)
        fin = bool((torch.isfinite(lg1) & torch.isfinite(lg2)).all())
        mask = (torch.where(m1, torch.maximum(lg2, lg1), lg2) > 0).cpu().numpy().T
    else:
        o, sc = scores(net, {"h": head} if isinstance(head, SparseHead) else {}, Y)
        fin = bool(o["ok"].all()) and all(bool(torch.isfinite(v).all()) for v in sc.values())
        mask = o["R"][:, None].expand(1, D, L)
        if head is not None:
            mask = mask | ((o["lg2"] if isinstance(head, str) else sc["h"]) > 0)
        mask = mask[0].cpu().numpy().T
    if not fin:
        raise RuntimeError("non-finite logit or score: the recording cannot be repaired")
    if D == 1:
        return rc.interp_flagged(t, X[:, 0], mask[:, 0])[:, None], mask
    return repair_values(t, X, mask), mask

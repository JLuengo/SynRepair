"""Read SHoTClean series and scores. Provide interpolation, spike detection and RMSE functions.
Usage: import rcommon"""
import os
import sys
from statistics import NormalDist

import numpy as np
from scipy.ndimage import median_filter, percentile_filter

CFG = {
    "stock": ("single", ["stock/stock12k.data"], "results/One/stock/RMS.csv"),
    "CA": ("single", ["CA/CA.csv"], "results/One/CA/RMS.csv"),
    "KPI": ("single", ["KPI/KPI.data"], "results/One/KPI/RMS.csv"),
    "FRED": ("single", ["FRED/TOTALSA.data"], "results/One/FRED/RMS.csv"),
    "exchange": ("multi", ["exchange/exchange.data"], "results/Multi/exchange/RMS.csv"),
    "UCI": ("multi", ["UCI/AEP.data"], "results/Multi/UCI/RMS.csv"),
    "Porto": ("multi", [f"Porto/porto_{i}.data" for i in range(1, 11)], "results/Multi/Porto/RMS_results.csv"),
}
DATASETS = ["stock", "FRED", "CA", "KPI", "exchange", "UCI", "Porto"]


def load_dirty(root, kind, fname, rate, seed):
    """SHoTClean's own reader and injector -> t (n,), dirty (n, D), truth (n, D)"""
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from tools.utils import Assist, Assist_Single
    a = Assist_Single() if kind == "single" else Assist()
    ds = a.add_noise(a.read_data(fname, ","), rate, seed)
    pts = ds.get_timeseries()
    t = np.array([float(p.get_timestamp()) for p in pts])
    val = np.array([np.atleast_1d(np.asarray(p.get_value(), float)) for p in pts])
    tru = np.array([np.atleast_1d(np.asarray(p.get_truth(), float)) for p in pts])
    return t, val, tru


def read_published(root, path):
    lines = [l.rstrip("\n") for l in open(os.path.join(root, path)) if l.strip()]
    sep = "\t" if "\t" in lines[0] else ","
    head = [float(v) for v in lines[0].split(sep)[1:]]
    return {l.split(sep)[0]: {round(h, 3): float(v) for h, v in zip(head, l.split(sep)[1:])} for l in lines[1:]}


def rms(x, truth):
    return float(np.sqrt(np.mean((x - truth) ** 2)))


def interp_flagged(t, x, flag):
    y = x.copy()
    if flag.any() and (~flag).sum() >= 2:
        y[flag] = np.interp(t[flag], t[~flag], x[~flag])
    return y


def hampel(t, x, w=2, k=5.0, passes=2):
    y = x.copy()
    flag = np.zeros(len(x), bool)
    for _ in range(passes):
        r = x - median_filter(y, size=2 * w + 1, mode="nearest")
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        flag = np.abs(r) > k * s
        y = interp_flagged(t, x, flag)
    return y, flag


def clean_neighbours(flag):
    """for every i: index of the nearest unflagged point strictly to the left / right, and whether it exists"""
    n = len(flag)
    idx = np.where(~flag)[0]
    ar = np.arange(n)
    pl = np.searchsorted(idx, ar, side="left") - 1
    pr = np.searchsorted(idx, ar, side="right")
    has_l, has_r = pl >= 0, pr < len(idx)
    li = idx[np.clip(pl, 0, len(idx) - 1)]
    ri = idx[np.clip(pr, 0, len(idx) - 1)]
    return li, ri, has_l, has_r, idx


def spike_z_interp(x, flag, q, W, rho=0.5, two_sided=True):
    """two-sided spike score against the linear interpolation of the nearest unflagged neighbours.
    z = |x - interpolation| / scale if x lies outside the interval spanned by its two neighbours (both deviations with
    the same sign), else 0: a point on a trend or at a level shift is not a spike. scale = quantile q of the same
    residual over W consecutive unflagged triplets, rescaled to a Gaussian sigma, floored at rho x the global value.
    Residuals are divided by sqrt(2 gl gr / (gl + gr)) (gl, gr = distances to the neighbours; 1 for adjacent ones)."""
    n = len(x)
    li, ri, has_l, has_r, idx = clean_neighbours(flag)
    ar = np.arange(n)
    if len(idx) < 5:
        return np.zeros(n), np.ones(n)
    a, b, c = idx[:-2], idx[1:-1], idx[2:]
    gl, gr = (b - a).astype(float), (c - b).astype(float)
    rr = np.abs(x[b] - (x[a] + (x[c] - x[a]) * gl / (gl + gr))) / np.sqrt(2 * gl * gr / (gl + gr))
    fac = NormalDist().inv_cdf((1 + q) / 2)
    loc = percentile_filter(rr, q * 100, size=min(W, len(rr)), mode="nearest") / fac
    glob = np.quantile(rr, q) / fac
    sc = np.maximum(loc, rho * glob) + 1e-12
    p = np.clip(np.searchsorted(idx, ar, side="right") - 2, 0, len(sc) - 1)
    s = sc[p]
    two = has_l & has_r
    GL, GR = np.maximum(ar - li, 1).astype(float), np.maximum(ri - ar, 1).astype(float)
    dl, dr = x - x[li], x - x[ri]
    res = x - (x[li] + (x[ri] - x[li]) * GL / (GL + GR))
    z2 = np.abs(res) / np.sqrt(2 * GL * GR / (GL + GR))
    if two_sided:
        z2 = np.where(dl * dr > 0, z2, 0.0)
    z1 = np.where(has_l, np.abs(dl) / np.sqrt(2 * GL), np.abs(dr) / np.sqrt(2 * GR))
    return np.where(two, z2, z1) / s, s


def spike_z_extrap(x, flag, q, W, rho=0.5):
    """two-sided spike score against the linear extrapolations from the two nearest unflagged points on each side:
    z = min(|x - left extrapolation|, |x - right extrapolation|) / scale if both have the same sign, else 0. Handles
    steep trends (where a spike can lie between its neighbours) and level shifts. scale = quantile q of the one-sided
    extrapolation residual over unflagged triplets, as in the other statistics."""
    n = len(x)
    li, ri, has_l, has_r, idx = clean_neighbours(flag)
    ar = np.arange(n)
    m = len(idx)
    if m < 6:
        return np.zeros(n), np.ones(n)
    a, b, c = idx[:-2], idx[1:-1], idx[2:]
    rr = np.abs(x[c] - (x[b] + (x[b] - x[a]) / (b - a) * (c - b))) / np.sqrt((c - b).astype(float))
    fac = NormalDist().inv_cdf((1 + q) / 2)
    loc = percentile_filter(rr, q * 100, size=min(W, len(rr)), mode="nearest") / fac
    glob = np.quantile(rr, q) / fac
    sc = np.maximum(loc, rho * glob) + 1e-12
    s = sc[np.clip(np.searchsorted(idx, ar, side="right") - 3, 0, len(sc) - 1)]
    pl = np.searchsorted(idx, ar, side="left") - 1          # position in idx of the nearest unflagged left point
    pr = np.searchsorted(idx, ar, side="right")
    ok_l, ok_r = pl >= 1, pr <= m - 2
    l1, l2 = idx[np.clip(pl, 0, m - 1)], idx[np.clip(pl - 1, 0, m - 1)]
    r1, r2 = idx[np.clip(pr, 0, m - 1)], idx[np.clip(pr + 1, 0, m - 1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        el = (x - (x[l1] + (x[l1] - x[l2]) / np.maximum(l1 - l2, 1) * (ar - l1))) / np.sqrt(np.maximum(ar - l1, 1))
        er = (x - (x[r1] - (x[r2] - x[r1]) / np.maximum(r2 - r1, 1) * (r1 - ar))) / np.sqrt(np.maximum(r1 - ar, 1))
    both = ok_l & ok_r
    z = np.where(both, np.where(el * er > 0, np.minimum(np.abs(el), np.abs(er)), 0.0),
                 np.where(ok_l, np.abs(el), np.where(ok_r, np.abs(er), 0.0)))
    return z / s, s


def spike_z(x, flag, q, W, rho=0.5, stat="diff"):
    """two-sided spike score of every point against its nearest unflagged neighbours.
    stat "diff": z = min(|x - left|, |x - right|) / scale if both deviations have the same sign, else 0 (a level shift
    or a point between its neighbours is not a spike). Deviations are divided by sqrt(gap) so that neighbours further
    away are allowed to differ more. scale = quantile q of |differences between consecutive unflagged points| over W
    such points, rescaled to a Gaussian sigma, floored at rho x the same quantile over the whole series.
    stat "interp": see spike_z_interp; "res": the same residual without the two-sided condition; "extrap": see
    spike_z_extrap."""
    if stat == "interp":
        return spike_z_interp(x, flag, q, W, rho)
    if stat == "res":
        return spike_z_interp(x, flag, q, W, rho, two_sided=False)
    if stat == "extrap":
        return spike_z_extrap(x, flag, q, W, rho)
    n = len(x)
    li, ri, has_l, has_r, idx = clean_neighbours(flag)
    ar = np.arange(n)
    if len(idx) < 3:
        return np.zeros(n), np.ones(n)
    g = np.diff(idx).astype(float)
    cd = np.abs(np.diff(x[idx])) / np.sqrt(g)
    fac = NormalDist().inv_cdf((1 + q) / 2)
    loc = percentile_filter(cd, q * 100, size=min(W, len(cd)), mode="nearest") / fac
    glob = np.quantile(cd, q) / fac
    sc = np.maximum(loc, rho * glob) + 1e-12
    p = np.clip(np.searchsorted(idx, ar, side="right") - 1, 0, len(sc) - 1)
    s = sc[p]
    dl = (x - x[li]) / np.sqrt(np.maximum(ar - li, 1))
    dr = (x - x[ri]) / np.sqrt(np.maximum(ri - ar, 1))
    two = has_l & has_r
    m = np.where(two, np.where(dl * dr > 0, np.minimum(np.abs(dl), np.abs(dr)), 0.0),
                 np.where(has_l, np.abs(dl), np.abs(dr)))
    return m / s, s


def repair_spike(t, X, k, q, W, mode="or", iters=4, return_all=False, stat="diff"):
    """training-free two-sided spike detector + linear interpolation.
    mode (multivariate only): "or" = a point is flagged by its own dimension or by the row statistic
    (mean over dimensions of min(z^2, 100) > k^2); "row" = by the row statistic only (all dimensions together)."""
    n, D = X.shape
    F = np.column_stack([hampel(t, X[:, d])[1] for d in range(D)])
    Z = np.zeros((n, D))
    S = np.ones((n, D))
    for _ in range(iters):
        for d in range(D):
            Z[:, d], S[:, d] = spike_z(X[:, d], F[:, d], q, W, stat=stat)
        Fn = Z > k
        if D > 1:
            row = np.mean(np.minimum(Z ** 2, 100.0), axis=1) > k ** 2
            Fn = np.repeat(row[:, None], D, axis=1) if mode == "row" else (Fn | row[:, None])
        if (Fn == F).all():
            break
        F = Fn
    Y = np.column_stack([interp_flagged(t, X[:, d], F[:, d]) for d in range(D)])
    return (Y, F, Z, S) if return_all else Y


def oracle_lin(t, X, T):
    pos = np.any(np.abs(X - T) > 0, axis=1)
    return np.column_stack([interp_flagged(t, X[:, d], pos) for d in range(X.shape[1])]), pos

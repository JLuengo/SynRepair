"""Read SHoTClean series and return timestamps, corrupted inputs and clean values for a benchmark protocol.
Usage: import icl_eval_loaders"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rcommon as rc  # noqa: E402


def on_grid(x, p):
    v = x * 10.0 ** p
    return np.abs(v - np.round(v)) < 1e-8 + 1e-12 * np.abs(v)


def grid_decimals(x):
    for p in range(0, 9):
        if on_grid(x, p).mean() >= 0.6:
            return p
    return 8


def their_unclipped(root, kind, fname, rate, seed):
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from tools.utils import Assist, Assist_Single
    a = Assist_Single() if kind == "single" else Assist()
    ts = a.read_data(fname, ",")
    a.get_min_max = lambda _ts: (-np.inf, np.inf)
    pts = a.add_noise(ts, rate, seed).get_timeseries()
    t = np.array([float(p.get_timestamp()) for p in pts])
    val = np.array([np.atleast_1d(np.asarray(p.get_value(), float)) for p in pts])
    tru = np.array([np.atleast_1d(np.asarray(p.get_truth(), float)) for p in pts])
    return t, val, tru


def load_variant(root, var, kind, fname, rate, seed):
    if var in ("orig", "dither"):
        t, X, T = rc.load_dirty(root, kind, fname, rate, seed)
        if var == "dither":
            rng = np.random.default_rng(1000 + seed)
            step = np.array([10.0 ** -grid_decimals(T[:, d]) for d in range(T.shape[1])])
            j = rng.uniform(-0.5, 0.5, T.shape) * step
            X, T = X + j, T + j
        return t, X, T
    t, val, tru = their_unclipped(root, kind, fname, rate, seed)
    pos = val != tru
    lo, hi = tru.min(0), tru.max(0)
    W = np.where(hi > lo, hi - lo, 1.0)
    if var == "noleak":
        u = np.remainder((val - lo) / W, 2.0)
        new = lo + (1 - np.abs(1 - u)) * W
    else:
        from scipy.stats import truncnorm
        rng = np.random.default_rng(2000 + seed)
        sd = np.abs(0.3 * tru.mean(0)) + 1e-12
        a, b = (lo - tru) / sd, (hi - tru) / sd
        new = truncnorm.rvs(a, b, loc=tru, scale=sd, random_state=rng)
    for d in range(tru.shape[1]):
        new[:, d] = np.round(new[:, d], grid_decimals(tru[:, d]))
    return t, np.where(pos, new, tru), tru

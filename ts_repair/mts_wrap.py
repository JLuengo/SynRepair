"""MTSClean (Ding et al., PVLDB 2024) through the authors' implementation (ext_tools/MTSClean, commit 999f386 of
github.com/dx0o0/DataQualityGroup-MTSClean).
Fit on clean data: the authors' rescaling of each column (minimum subtracted, mean 10), row constraints mined with
RowConstraintMiner (Ridge models on three attributes, loss threshold 5 and the authors' selection rules) and speed
constraints with ColConstraintMiner (smallest and largest first difference).
Repair: MTSClean.clean, that is, one linear program per row on the row constraints, then the speed pass with window 10,
and the inverse rescaling.
Two changes leave the output unchanged: the authors' clean() runs the row pass four times on the same observed data,
which gives four identical results, so it is run once; and a row that satisfies every row constraint (the authors'
_check_row_violations) is the unique optimum of its linear program, so it is copied without calling the solver.
The random choice of the response attribute in the miner is seeded (random.seed(0)); a column without spread keeps a
scale factor of 1. The plotting and profiling set up by the authors' modules at import are not used."""
import os
import random
import sys
import types

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.realpath(__file__))
SRC = os.path.join(HERE, "ext_tools", "MTSClean")


def _authors():
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    for m in ("hypernetx", "pykalman", "geatpy"):           # imported by the authors' modules, not used to clean
        sys.modules.setdefault(m, types.ModuleType(m))
    try:
        import deap  # noqa: F401                            # only the Pareto and soft variants use it
    except ImportError:
        stub = types.ModuleType("deap")
        for sub in ("base", "creator", "tools", "algorithms"):
            setattr(stub, sub, types.ModuleType(f"deap.{sub}"))
        sys.modules["deap"] = stub
    import matplotlib
    matplotlib.use("Agg")
    use, matplotlib.use = matplotlib.use, (lambda *a, **k: None)
    try:
        import cleaning_algorithms.MTSClean as M
        from constraints import ColConstraintMiner, RowConstraintMiner
    finally:
        matplotlib.use = use
    M.profiler.disable()
    return M, RowConstraintMiner, ColConstraintMiner


class _Bar:
    def update(self, n=1):
        pass


def fit(T):
    """clean data T (L x D) -> model: rescaling, row constraints, speed constraints"""
    M, RowMiner, ColMiner = _authors()
    T = np.asarray(T, float)
    cols = [f"c{d}" for d in range(T.shape[1])]
    mn = T.min(0)
    mean = (T - mn).mean(0)
    sc = np.where(mean > 0, 10.0 / np.where(mean > 0, mean, 1.0), 1.0)
    df = pd.DataFrame((T - mn) * sc, columns=cols)
    random.seed(0)
    rows, _ = RowMiner(df).mine_row_constraints(attr_num=3)
    speed, _ = ColMiner(df).mine_col_constraints()
    return {"cols": cols, "min": mn, "scale": sc, "rows": rows, "speed": speed}


def repair(X, model):
    """observed series X (L x D) -> repaired series, in the original units"""
    M, _, _ = _authors()
    from scipy.optimize import linprog
    X = np.asarray(X, float)
    cols, mn, sc, cons = model["cols"], model["min"], model["scale"], model["rows"]
    data = pd.DataFrame((X - mn) * sc, columns=cols)
    algo = M.MTSClean()
    n_rows, n_cols = data.shape
    out = data.values.copy()
    for row_idx in range(n_rows):                    # the authors' _clean_with_row_constraints, one pass
        row = data.iloc[row_idx, :]
        if not cons or not algo._check_row_violations(row, cons):
            continue
        c = np.hstack([np.ones(n_cols), np.ones(n_cols)])
        A_ub, b_ub = [], []
        for _, coefs, rho_min, rho_max in cons:
            extended = np.hstack([coefs, -coefs])
            A_ub.append(extended)
            b_ub.append(rho_max - np.dot(coefs, row))
            A_ub.append(-extended)
            b_ub.append(-rho_min + np.dot(coefs, row))
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * n_cols * 2)
        if res.success:
            out[row_idx, :] = res.x[:n_cols] - res.x[n_cols:] + row
    cleaned = algo._clean_with_speed_constraints(pd.DataFrame(out, columns=cols), model["speed"], _Bar())
    return cleaned.values / sc + mn

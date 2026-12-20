"""Datasets of the SHoTClean benchmark used in the paper: the datasets of the main comparison of SHoTClean that are
distributed with its code and can be downloaded without registration. rcommon.py keeps the first seven (its sources
are part of earlier frozen evaluations); PSM is added here.
CFG[name] = (kind, data files under ext_shotclean/datasets, RMS table of the authors under ext_shotclean/ or None when
the authors' repository has no table for the rates of the protocol)."""
import rcommon as rc

CFG = dict(rc.CFG)
CFG["PSM"] = ("multi", ["PSM/PSM.data"], None)
DATASETS = ["stock", "FRED", "CA", "KPI", "exchange", "UCI", "PSM", "Porto"]
RATES = [0.05, 0.1, 0.15, 0.2, 0.25]
SEEDS = list(range(1, 11))
PUBLISHED = ("stock-FRED-CA-KPI-exchange-UCI-Porto", "PSM")


def published_runs(res, var):
    """per-run RMSE of the published methods written by run_published.py for a protocol (orig: only the datasets
    without a table of the authors)"""
    import json
    import os
    rows = []
    for name in PUBLISHED:
        p = os.path.join(res, f"published_{var}_{name}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    return rows

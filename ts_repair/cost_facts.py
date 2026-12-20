"""Print calibration counts and timing input lengths from prepared episodes, calibration files and pub.json.
Usage: python cost_facts.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext21_cal as XC  # noqa: E402
import ext21_pub as XP  # noqa: E402
import ext21_common as U  # noqa: E402

pub = json.load(open(os.path.join(U.RES, "ext21u", "timing", "pub.json")))
rows = []
for name in U.NAMES:
    data = U.load(name)
    if data["test"][0].shape[1] > 1:
        grid, _, _ = XC.grid_of(name, data)
        n_cfg, n_m = sum(len(v) for v in grid.values()), len(grid)
    else:                                   # univariate: the grid stored in the calibration file (ext_pub.py)
        cal = json.load(open(XP.cal_path(name)))
        sc = cal.get("scores", {})
        n_cfg = sum(len(v["all"]) if isinstance(v, dict) and "all" in v else 1 for v in sc.values()) if sc else -1
        n_m = len(sc) if sc else -1
        print(name, "calibration file keys", list(cal)[:8], flush=True)
    n_in = len(U.calib_items(name, data))
    c = pub["collections"][name]
    rows.append((name, c["L"], c["D"], n_in, n_cfg, n_m))
    print(name, "L", c["L"], "D", c["D"], "calib inputs", n_in, "configs", n_cfg, "methods", n_m, flush=True)
print("L range", min(r[1] for r in rows), max(r[1] for r in rows), "D range", min(r[2] for r in rows), max(r[2] for r in rows))
print("calib inputs range", min(r[3] for r in rows), max(r[3] for r in rows), "configs range", min(r[4] for r in rows), max(r[4] for r in rows))
print("host", pub["host"], pub["processor"])

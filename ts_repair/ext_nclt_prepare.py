"""Align GPS observations with NCLT reference trajectories. Write split arrays and nclt_manifest.json under
clean/.
Usage: python ext_nclt_prepare.py <ext_data_dir>"""
import io
import json
import os
import sys
import tarfile

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
RAW = os.path.join(ROOT, "raw", "nclt")
SESS = ["2012-01-08", "2012-03-17", "2012-09-28", "2013-04-05"]
LAT0, LON0 = 0.738167915410646, -1.46098650670922
A, B = 6378137.0, 6356752.3142
E2 = 1 - B ** 2 / A ** 2
RNS = A * (1 - E2) / (1 - E2 * np.sin(LAT0) ** 2) ** 1.5
REW = A / np.sqrt(1 - E2 * np.sin(LAT0) ** 2)


def rigid(P, Q):
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    return R, mq - mp @ R.T


def main():
    info = {}
    for s in SESS:
        g = np.loadtxt(io.BytesIO(tarfile.open(os.path.join(RAW, f"{s}_sen.tar.gz")).extractfile(f"{s}/gps.csv").read()),
                       delimiter=",")
        g = g[(g[:, 1] == 3) & np.isfinite(g[:, 3]) & np.isfinite(g[:, 4])]
        g = g[np.r_[True, np.diff(g[:, 0]) > 0]]
        gt = pd.read_csv(os.path.join(RAW, f"groundtruth_{s}.csv"), header=None, low_memory=False)
        gt = gt.apply(pd.to_numeric, errors="coerce").to_numpy(float)
        gt = gt[np.isfinite(gt[:, :3]).all(1)]
        t = g[:, 0]
        j = np.searchsorted(gt[:, 0], t)
        ok = (j > 0) & (j < len(gt))
        jj = np.clip(j, 1, len(gt) - 1)
        ok &= (gt[jj, 0] - gt[jj - 1, 0]) < 0.05e6
        g, t = g[ok], t[ok]
        ref = np.column_stack([np.interp(t, gt[:, 0], gt[:, 1]), np.interp(t, gt[:, 0], gt[:, 2])])
        obs = np.column_stack([np.sin(g[:, 3] - LAT0) * RNS, np.sin(g[:, 4] - LON0) * REW * np.cos(LAT0)])
        c = int(0.2 * len(t))
        R, tr = rigid(obs[:c], ref[:c])
        obs = obs @ R.T + tr
        ts = (t - t[0]) / 1e6
        test = slice(c, min(len(t), c + 5000))
        np.savez(os.path.join(ROOT, "clean", f"nclt_{s}.npz"), X_cal=obs[:c], T_cal=ref[:c], t_cal=ts[:c],
                 X_test=obs[test], T_test=ref[test], t_test=ts[test])
        e = np.hypot(*(obs[test] - ref[test]).T)
        info[s] = {"fixes": int(len(t)), "cal": c, "test": int(test.stop - test.start),
                   "rotation_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), "translation_m": tr.tolist(),
                   "test_error_m_median_p90_max": [float(np.median(e)), float(np.percentile(e, 90)), float(e.max())]}
        print(s, info[s], flush=True)
    json.dump(info, open(os.path.join(ROOT, "clean", "nclt_manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

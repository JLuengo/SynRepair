"""Compare GPS-Walk flags with the reference trajectory and saved RMSE. Write ext/real_gpswalk_analysis.json.
Usage: python gps_analysis.py"""
import json
import os
import sys

import numpy as np
import torch
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
import ext21_extra as X21  # noqa: E402
import mv_head as H  # noqa: E402

RES = os.environ.get("TSR_V2_RES", os.path.join(HERE, "results"))
CKPT = os.environ.get("TSR_CKPT", os.path.join("icl_run2", "net_last.pt"))
a = np.loadtxt(os.path.join(HERE, "ext_data", "raw", "mtcsc_gps_walk_final_xy-e4.data"), delimiter=",")
t, X, T = a[2000:, 0].astype(float), a[2000:, 1:3].copy(), a[2000:, 3:5].copy()
dev = torch.device("cuda")
net = X21.load_net(os.path.join(HERE, CKPT), dev)
F = X21.masks(net, X, dev)["row"][:, 0]
Y = H.repair_values(t, X, np.repeat(F[:, None], 2, 1))
rmse = float(np.sqrt(np.mean((Y - T) ** 2)))
ref = json.load(open(os.path.join(RES, "ext", "real_gpswalk_v2.json")))["v2"]["rmse"]
bad = np.any(X != T, axis=1)
runs, i, n = [], 0, len(bad)
while i < n:
    if bad[i]:
        j = i
        while j < n and bad[j]:
            j += 1
        runs.append((i, j - i))
        i = j
    else:
        i += 1
lens = np.array([r[1] for r in runs])
runlen = np.zeros(n, int)
for s0, ln in runs:
    runlen[s0:s0 + ln] = ln
step = float(np.median(np.linalg.norm(np.diff(T, axis=0), axis=1)))
size = np.linalg.norm(X - T, axis=1)[bad]
out = {"rmse_v2": rmse, "rmse_ref": ref, "n_rows": int(n), "n_bad": int(bad.sum()), "n_runs": len(runs),
       "run_len_median": float(np.median(lens)), "run_len_max": int(lens.max()),
       "rows_in_runs_ge2": int(bad[runlen >= 2].sum()), "rows_in_runs_ge5": int(bad[runlen >= 5].sum()),
       "median_step_ref": step, "err_size_median": float(np.median(size)), "err_size_q10": float(np.quantile(size, 0.1)),
       "err_size_q90": float(np.quantile(size, 0.9)), "share_err_below_2steps": float(np.mean(size < 2 * step)),
       "v2_flagged": int(F.sum()), "v2_tp": int((F & bad).sum()), "v2_precision": float((F & bad).sum() / max(F.sum(), 1)),
       "v2_recall": float((F & bad).sum() / bad.sum()),
       "v2_recall_by_run": {k: float((F & bad & m).sum() / max((bad & m).sum(), 1)) for k, m in
                            (("1", runlen == 1), ("2-4", (runlen >= 2) & (runlen <= 4)), ("5+", runlen >= 5))},
       "rows_by_run": {k: int((bad & m).sum()) for k, m in
                       (("1", runlen == 1), ("2-4", (runlen >= 2) & (runlen <= 4)), ("5+", runlen >= 5))},
       "v2_recall_by_size": {k: float((F & bad & m).sum() / max((bad & m).sum(), 1)) for k, m in
                             (("<2 steps", np.linalg.norm(X - T, axis=1) < 2 * step),
                              (">=2 steps", np.linalg.norm(X - T, axis=1) >= 2 * step))}}
json.dump(out, open(os.path.join(RES, "ext", "real_gpswalk_analysis.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

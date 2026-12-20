"""Write the runs of one single-file dataset in a data cache of bench_data.py as one .npz file per run (t, X, T), the
input that run_published.py reads when TSR_PUB_DATA is set. The output folder must be new or empty.
Usage: python pub_split.py <cache.pkl> <dataset> <out_dir>"""
import os
import pickle
import sys

import numpy as np

src, ds, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
if os.listdir(out):
    sys.exit(f"{out} is not empty")
with open(src, "rb") as fh:
    data = pickle.load(fh)
runs = {(r, s): (f, v) for (d, f, r, s), v in data.items() if d == ds}
files = {f for f, _ in runs.values()}
if len(files) != 1 or len(runs) != sum(d == ds for d, *_ in data):
    sys.exit(f"{ds} has {len(files)} files: one file per dataset is required")
for (r, s), (f, v) in sorted(runs.items()):
    np.savez(os.path.join(out, f"{ds}_{r:.2f}_{s}.npz"), t=np.asarray(v["t"]), X=np.asarray(v["X"]),
             T=np.asarray(v["T"]))
print(f"{len(runs)} runs of {ds} written to {out}", flush=True)

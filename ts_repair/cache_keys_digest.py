"""Print a digest of each field of each run in a benchmark input cache.
Usage: python cache_keys_digest.py <variant> > out.txt"""
import hashlib
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
data = pickle.load(open(os.path.join(HERE, "results", "cache", f"data_{sys.argv[1]}_s10.pkl"), "rb"))
for k in sorted(data, key=repr):
    out = [repr(k)]
    for f in ("t", "X", "T"):
        a = np.ascontiguousarray(np.asarray(data[k][f], float))
        out.append(f + ":" + hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()[:12])
    print(" ".join(out))

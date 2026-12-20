"""Merge the rows of the published methods on one dataset run on two machines (disjoint seeds) into one result file.
The merged rows must cover exactly the expected grid of rates and seeds once, with the RMSE of every method and the
difference between the cached and the locally generated data (data_diff, see run_published.py).
Usage: python pub_merge.py <dataset> <out.json> <in1.json> <in2.json> [...]"""
import json
import math
import os
import sys

RATES = [0.05, 0.1, 0.15, 0.2, 0.25]
SEEDS = list(range(1, 11))

ds, out, *ins = sys.argv[1:]
rows, src = [], {}
for f in ins:
    with open(f) as fh:
        part = json.load(fh)
    rows += part
    src[f] = part
expected = {(ds, 0, r, s) for r in RATES for s in SEEDS}
keys = [(r["ds"], r["trip"], r["rate"], r["seed"]) for r in rows]
assert len(keys) == len(set(keys)), "duplicated runs"
assert set(keys) == expected, f"missing {sorted(expected - set(keys))}, unexpected {sorted(set(keys) - expected)}"
meths = list(rows[0]["rms"])
assert len(meths) > 0 and all(list(r["rms"]) == meths for r in rows), "methods differ between runs"
assert all(isinstance(v, (int, float)) and math.isfinite(v) for r in rows for v in r["rms"].values()), "invalid RMSE"
assert all("data_diff" in r for r in rows), "a run was not read from the data cache"
rows.sort(key=lambda r: (r["rate"], r["seed"]))
tmp = out + ".tmp"
with open(tmp, "w") as fh:
    json.dump(rows, fh)
os.replace(tmp, out)
for f, part in src.items():
    d = [r["data_diff"] for r in part]
    print(f"{os.path.basename(f)}: {len(part)} runs, largest data_diff {max(d):.3g}, runs with a difference {sum(x > 0 for x in d)}")
print(f"{len(rows)} runs of {ds} and {len(meths)} methods written to {out}", flush=True)

"""Train with the prior variant specified in the JSON configuration. Write checkpoints, the training log,
config.json and prior.json.
Usage: python icl_train2p.py <config.json> <out_dir> [steps]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PRIOR = json.load(open(sys.argv[1]))["prior"]

import icl_train2v as T  # noqa: E402  (reads the same command line)
import icl_prior_variants as PV  # noqa: E402

if __name__ == "__main__":
    assert T.TR["injector"] == "fixed" and T.TR["first_pass"] == "v2"
    PV.apply(PRIOR, T.V1, T.N2, fixed=T.TR["injector"] == "fixed")
    os.makedirs(T.OUT, exist_ok=True)
    with open(os.path.join(T.OUT, "prior.json"), "w") as fh:
        json.dump({"prior": PRIOR}, fh)
    print(f"prior variant: {PRIOR}", flush=True)
    T.main()

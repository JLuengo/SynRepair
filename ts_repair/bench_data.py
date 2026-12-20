"""Write the data cache of the SHoTClean benchmark for some datasets without running a model: per run (dataset, file,
rate, seed) the time stamps, the dirty values and the clean values, as icl_dump.py writes them
(results/cache/data_<variant><suffix>.pkl). The cache of a machine is the canonical data of the runs: the injector of
the original protocol draws its noise scale with np.mean, whose last bits can differ between machines.
Usage: python bench_data.py <shotclean_root> <results_dir> <variant> <datasets,comma> <suffix> [n_jobs]"""
import os
import pickle
import sys
import time

from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_sets as bs  # noqa: E402
import icl_eval_loaders as ld  # noqa: E402

ROOT, RES, VAR = sys.argv[1], sys.argv[2], sys.argv[3]
DSETS = sys.argv[4].split(",")
SUF = sys.argv[5]
NJ = int(sys.argv[6]) if len(sys.argv) > 6 else 4


def prep(ds, fname, rate, seed):
    t, X, T = ld.load_variant(ROOT, VAR, bs.CFG[ds][0], fname, rate, seed)
    return (ds, fname, rate, seed), {"t": t, "X": X, "T": T}


def main():
    t0 = time.time()
    os.makedirs(os.path.join(RES, "cache"), exist_ok=True)
    jobs = [(ds, f, r, s) for ds in DSETS for f in bs.CFG[ds][1] for r in bs.RATES for s in bs.SEEDS]
    data = dict(Parallel(n_jobs=NJ)(delayed(prep)(*j) for j in jobs))
    path = os.path.join(RES, "cache", f"data_{VAR}{SUF}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(data, fh, protocol=4)
    print(f"{VAR}: {len(data)} runs written to {path} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

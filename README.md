# SynRepair

SynRepair repairs erroneous values in time series without calibration. We train a convolutional detector only on synthetic series. It flags time steps in two passes and replaces the flagged values by linear interpolation of the remaining observations.

J. Luengo. *Learning to repair time series errors from synthetic error mechanisms without calibration*. Submitted to Knowledge-Based Systems.

## Environments

Run the commands below in Bash from `ts_repair/`, with the repository mounted at the same path in both images.

```bash
cd ts_repair
docker build -t synrepair-gpu -f docker/Dockerfile.gpu docker
docker build -t synrepair-cpu -f docker/Dockerfile.cpu docker
```

Use the GPU image for training and inference (PyTorch 2.5.1, CUDA 12.1, NumPy 2.4.6, SciPy 1.17.1 and joblib 1.6.0). Use the CPU image for the published methods, data preparation and plotting. It pins NumPy, SciPy, scikit-learn, pandas, numba, llvmlite, tigramite, Matplotlib, tqdm, joblib and threadpoolctl on Python 3.12.

The network runs in bfloat16, so decisions may change slightly with the GPU and PyTorch version. We obtained the results on NVIDIA A100 GPUs with PyTorch 2.5.1 and measured the times of the cost table on an AMD Ryzen 9 9950X3D CPU and an NVIDIA GeForce RTX 5090 GPU.

## Third-party code

We use the benchmark and published methods from SHoTClean, Time-RCD and MTSClean without modifications. `mts_wrap.py` calls the MTSClean code of its authors and describes two shortcuts that leave its output unchanged.

```bash
git clone https://github.com/ZJU-DAILY/SHoTClean ext_shotclean
git -C ext_shotclean checkout fb7512d687c41fadcdb62036986e8f1501138585
git clone https://github.com/thu-sail-lab/Time-RCD ext_tools/Time-RCD
git -C ext_tools/Time-RCD checkout b031773e323bc0e6c9dcd8c9119b800ec4d70f8c
git clone https://github.com/dx0o0/DataQualityGroup-MTSClean ext_tools/MTSClean
git -C ext_tools/MTSClean checkout 999f38608d7a02ea8e6c52373d319ed7818e0f4c
```

For Time-RCD, run `python -m pip install ./ext_tools/Time-RCD` in the GPU environment. The detector loads the pretrained weights on first use.

## Data

The public sources in Section 3 are downloadable without registration. Place the raw files in the following directories before preparing the episodes.

- `ext_data/raw/` contains `saugeen.zip`, `silso_SN_m_tot_V2.0.csv`, `US_births_2000-2014_SSA.csv`, `pedestrian.zip`, `metro_traffic.zip`, `jena_climate_2009_2016.csv.zip`, `ETTh1.csv`, `pamap2.zip`, `hydraulic.zip`, `geolife_1.3.zip` and `mtcsc_gps_walk_final_xy-e4.data`.
- `ext9_data/raw/` contains `gas_dynamic_mixtures.zip`, `electricity_load_2011_2014.zip`, `metropt3.zip` and `eegmmidb/S001R03.edf` through `eegmmidb/S012R03.edf`.
- `ext_data/raw/nclt/` contains `<session>_sen.tar.gz` and `groundtruth_<session>.csv` for each NCLT session listed below.

`ext10_prepare.py` downloads its inputs. Install 7-Zip with support for the IMS archives and put `7z` on PATH or set `SEVENZIP` to its executable.

```bash
python ext_prepare.py ext_data
python ext9_prepare.py ext9_data
python ext10_prepare.py ext10_data download
python ext10_prepare.py ext10_data prepare
python ext_nclt_prepare.py ext_data
```

## Models

The trained models are `runs_v2d/fx_s{0,1,2}/net_last.pt`. We use seed 0 for the main results and seed 1 as the reference for the variants in Section 5.6. To train for 12,000 steps, run the following in the GPU environment. Skip the first loop to keep the supplied checkpoints.

```bash
for cfg in cfg_v2d/fx_*.json; do
    python icl_train2v.py "$cfg" "runs_v2d/$(basename "$cfg" .json)" 12000
done
for cfg in cfg_v2d/fb_*.json; do
    python icl_train2v.py "$cfg" "runs_v2d/$(basename "$cfg" .json)" 12000
done
for cfg in cfg_v2d/fp_*.json; do
    python icl_train2p.py "$cfg" "runs_v2d/$(basename "$cfg" .json)" 12000
done
```

## Reproducing the results

For the tables and Figure 2 alone, see the last step. For a full run, set these variables in both environments. Use a separate working copy to preserve the supplied results.

```bash
export TSR_V2_RES="$PWD/results_fx0" TSR_MAIN_TAG=fx_s0
export TSR_CKPT="$PWD/runs_v2d/fx_s0/net_last.pt"
shot="$PWD/ext_shotclean"
```

### Benchmark

The eight datasets are those of the main comparison of SHoTClean that are distributed with its code and can be downloaded without registration. On the CPU, write the data of every run once (`bench_data.py`; these files are the data of the runs on every machine, since the injector of the original protocol can differ in the last bits between machines) and run the published methods with the authors' scripts. The original protocol takes the authors' result tables for seven datasets; PSM has no such table for these rates, so its published methods run under both protocols.

```bash
for protocol in orig trunc; do
    python bench_data.py "$shot" "$PWD/results" "$protocol" stock,FRED,CA,KPI,exchange,UCI,PSM,Porto _s10
    python pub_split.py "results/cache/data_${protocol}_s10.pkl" PSM "results/cache/pub_${protocol}_PSM"
    TSR_PUB_DATA="$PWD/results/cache/pub_${protocol}_PSM" python run_published.py "$shot" "$PWD/results" "$protocol" PSM
done
python run_published.py "$shot" "$PWD/results" trunc stock,FRED,CA,KPI,exchange,UCI,Porto
```

With `TSR_PUB_DATA`, `run_published.py` reads the dirty values of each PSM run from the data written by `bench_data.py` and records in each row the largest difference with the values generated on the running machine (`data_diff`). The seeds can therefore be split between machines, with `TSR_PUB_TAG` naming the output of each part, and joined with `python pub_merge.py PSM results/published_trunc_PSM.json <parts>`, which checks that every rate and seed is present once. Each PSM run needs about 8 GB of memory.

In the GPU image, evaluate the main model and the variants on the same data. The grid thresholds in `fx0_g*.json` use the seed-0 weights.

```bash
for protocol in orig trunc; do
    python icl_dump.py "$shot" "$PWD/results" "$protocol" "$TSR_MAIN_TAG" "$TSR_CKPT" v2 2 \
        stock,FRED,CA,KPI,exchange,UCI,PSM,Porto 0.05,0.10,0.15,0.20,0.25 1,2,3,4,5,6,7,8,9,10 12 0 _s10
done
tags=()
for cfg in cfg_v2d/{fx_*,fx0_g*,fb_*,fp_*}.json; do
    tag=$(basename "$cfg" .json)
    tags+=("$tag")
    ckpt="runs_v2d/$tag/net_last.pt"
    case "$tag" in fx0_g*) ckpt="$TSR_CKPT" ;; esac
    python dev_bench.py "$cfg" "$ckpt" "$tag"
done
python bench_cells.py "${tags[@]}"
```

Back on the CPU, compute the fixed rule, the self-calibrated rule and the oracle interpolation, and build the benchmark tables and tests.

```bash
python lazy_syn_v2p_run.py bench
for protocol in orig trunc; do
    python final_table.py "$shot" "$PWD/results" "$protocol"
done
PYTHONPATH=../paper python -c 'import bench_tables as b; b.tables()'
python bench_extra.py
python review_bench.py
python check_fred.py
```

### External collections

On the CPU, calibrate the published methods, evaluate them on the standard and low error rates and run MTSClean, whose constraints are mined from the calibration part of each collection.

```bash
python ext_pub.py "$PWD/ext_data" "$PWD/results" "$shot" calib cal saugeen,silso,births,pedestrian,metro,jena,ett,pamap2,hydraulic
python ext9_pub.py calib
python ext21_cal.py calib incart,bidmc,gaitpdb,srrl,smd,ims,geomag
python extU_pub.py test
python extU_pub.py collect
python ext9_pub.py freeze
python ext9_pub.py test
python ext9_pub.py collect
python ext21_pub.py verify all
python ext21_pub.py test all
python ext21_pub.py test_low all
python ext21_pub.py collect all
python lazy_syn_v2p_run.py ext1
python lazy_syn_v2p_run.py ext9
python ext21_lazy.py
python ext21_oracle.py all
TSR_EXTRA_OUT="$TSR_V2_RES/ext21u/extra" python ext21_mts.py all
```

In the GPU shell used for the benchmark, evaluate SynRepair, Hampel and Time-RCD, then the variants.

```bash
export TSR_EXTRA_OUT="$TSR_V2_RES/ext21u/extra"
python ext21_extra.py "v2=$TSR_CKPT" all --hampel --full "$TSR_V2_RES"
python ext21_extra.py fx_s1=runs_v2d/fx_s1/net_last.pt,fx_s2=runs_v2d/fx_s2/net_last.pt all
TSR_EXTRA_OUT="$PWD/results/ext21u/extra" python ext21_timercd.py all
for tag in "${tags[@]}"; do
    ckpt="runs_v2d/$tag/net_last.pt"
    case "$tag" in fx0_g*) ckpt="$TSR_CKPT" ;; esac
    python dev_ext21.py "cfg_v2d/$tag.json" "$ckpt" "$tag" all
done
python dev_compare.py "${tags[@]}"
python ext21_tables.py
python ext21_tier2.py
python review_ext21.py
python ext21_ci.py
```

### Real errors

Set the dataset names in both shells.

```bash
datasets=(gpswalk nclt_2012-01-08 nclt_2012-03-17 nclt_2012-09-28 nclt_2013-04-05)
```

```bash
# CPU
for ds in "${datasets[@]}"; do
    python ext_real.py "$PWD/ext_data" "$PWD/results" pub "$ds" "$shot"
    python ext_real.py "$PWD/ext_data" "$PWD/results" simple "$ds"
done

# GPU
for ds in "${datasets[@]}"; do
    python ext_real.py "$PWD/ext_data" "$TSR_V2_RES" v2 "$ds" "$shot" "$TSR_CKPT"
done
python gps_analysis.py
```

### Lattice check

```bash
python lattice_probe_u.py cfg_v2d/fx_s0.json "$TSR_CKPT" "$TSR_V2_RES/ext21/lattice_probe_fx_s0.json"
```

### Costs

```bash
# CPU
python ext21_time.py pub
python cost_facts.py
# GPU image with CUDA available
python ext21_time.py v2 1
python ext21_time.py v2 8
```

### Tables and Figure 2

The scripts use the aggregates in `results_fx0/` and `results/ext21u/timing/`. To finish the tables, supply the five pairs of `real_*_pub.json` and `real_*_simple.json` files in `results/ext/` as described above. Figure 2 uses only the supplied results.

```bash
python ../paper/figures/make_fig2.py
python ../paper/make_tables.py
```

The outputs are `paper/tables/tab_*.tex` and `paper/figures/fig2_tradeoff.png`.

## License

MIT License. See `LICENSE`.

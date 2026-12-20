"""Read the source files in raw/ and write calibration and test episodes to clean/*.npz with a manifest.
Usage: python ext_prepare.py <ext_data_dir>"""
import gzip
import hashlib
import io
import json
import os
import sys
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "clean")
EP = 5000
rng = np.random.default_rng(20261206)


def tsf_series(path_zip):
    z = zipfile.ZipFile(path_zip)
    lines = z.read(z.namelist()[0]).decode("latin1").splitlines()
    i = lines.index("@data") + 1
    out = []
    for l in lines[i:]:
        if not l.strip():
            continue
        name, start, vals = l.split(":", 2)
        v = np.array([np.nan if x == "?" else float(x) for x in vals.split(",")])
        out.append((name, datetime.strptime(start, "%Y-%m-%d %H-%M-%S"), v))
    return out


def split_single(x, n_cal, note):
    """calibration = first n_cal points; test = consecutive episodes of EP points from the rest (at most 3)"""
    cal = [x[:n_cal]]
    rest = x[n_cal:]
    test = [rest[i:i + EP] for i in range(0, len(rest), EP) if len(rest[i:i + EP]) >= 1000][:3]
    return cal, test, note


def zero_run_share(v, min_len):
    z = (v == 0).astype(int)
    share, run = 0, 0
    for a in np.r_[z, 0]:
        if a:
            run += 1
        else:
            share += run if run >= min_len else 0
            run = 0
    return share / len(v)


def saugeen():
    (_, _, v), = tsf_series(os.path.join(RAW, "saugeen.zip"))
    return split_single(v[:, None], 4741, "daily flow 1915-; calibration first 4,741 days, test 3 x 5,000 days")


def silso():
    df = pd.read_csv(os.path.join(RAW, "silso_SN_m_tot_V2.0.csv"), sep=";", header=None)
    df = df[(df[0] >= 1749) & (df[0] <= 2024)]
    v = df[3].to_numpy(float)
    assert (v >= 0).all() and len(v) == 3312
    return split_single(v[:, None], 662, "monthly mean total sunspot number Jan 1749-Dec 2024 (V2.0, unsmoothed); "
                        "calibration first 662 months, test the remaining 2,650")


def births():
    df = pd.read_csv(os.path.join(RAW, "US_births_2000-2014_SSA.csv"))
    v = df["births"].to_numpy(float)
    return split_single(v[:, None], 1096, "US daily births (SSA) 2000-2014; calibration 2000-2002, test 2003-2014")


def pedestrian():
    ser = tsf_series(os.path.join(RAW, "pedestrian.zip"))
    cut = datetime(2020, 1, 1)
    elig = []
    for name, start, v in ser:
        n = int((cut - start).total_seconds() // 3600)
        if n < EP or len(v) < n or np.isnan(v[n - EP:n]).any():
            continue
        w = v[n - EP:n]
        if zero_run_share(w, 24) > 0.01 or w.std() == 0:
            continue
        elig.append((name, w))
    pick = rng.permutation(len(elig))[:4]
    sel = [elig[i] for i in pick]
    return ([sel[0][1][:, None]], [s[1][:, None] for s in sel[1:]],
            f"hourly counts, the 5,000 hours before 2020-01-01; eligible sensors {len(elig)} (no NaN, <1 % in zero runs "
            f">= 24 h); calibration sensor {sel[0][0]}, test sensors {[s[0] for s in sel[1:]]}")


def metro():
    z = zipfile.ZipFile(os.path.join(RAW, "metro_traffic.zip"))
    df = pd.read_csv(io.BytesIO(gzip.decompress(z.read(z.namelist()[0]))))
    df["date_time"] = pd.to_datetime(df["date_time"])
    g = df.groupby("date_time")["traffic_volume"].agg(["min", "max"])
    conflict = g["min"] != g["max"]
    s = g["min"].astype(float)
    s[conflict] = np.nan
    full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"))
    ok = full.notna().to_numpy()
    runs, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    runs = sorted([r for r in runs if r[1] - r[0] >= 1000], key=lambda r: r[0])
    v = full.to_numpy()
    cal = [v[runs[0][0]:runs[0][1]][:, None]]
    test = [v[a:min(b, a + EP)][:, None] for a, b in runs[1:4]]
    return cal, test, (f"hourly traffic volume; duplicate hours with equal volume collapsed (no conflicting hours); the "
                       f"data are fragmented (longest gap-free run 1,915 h): the {len(runs)} gap-free runs >= 1,000 h, in "
                       f"time order, give the calibration part (first run) and three test episodes")


def beijing():
    z = zipfile.ZipFile(os.path.join(RAW, "beijing_aq.zip"))
    inner = zipfile.ZipFile(io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip")))
    cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    st = []
    for n in sorted(x for x in inner.namelist() if x.endswith(".csv")):
        df = pd.read_csv(io.BytesIO(inner.read(n)))
        a = df[cols].to_numpy(float)
        ok = ~np.isnan(a).any(1)
        best, i = (0, 0), 0
        while i < len(ok):
            if ok[i]:
                j = i
                while j < len(ok) and ok[j]:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
        if best[1] - best[0] >= 2000:
            st.append((df["station"].iloc[0], a[best[0]:best[0] + min(EP, best[1] - best[0])]))
    pick = rng.permutation(len(st))[:4]
    sel = [st[i] for i in pick]
    return ([sel[0][1]], [s[1] for s in sel[1:]],
            f"hourly PM2.5, PM10, SO2, NO2, CO, O3; per station the first 5,000 h of its longest NA-free run "
            f"({len(st)} stations with >= 2,000 h); calibration {sel[0][0]}, test {[s[0] for s in sel[1:]]}")


def ett():
    df = pd.read_csv(os.path.join(RAW, "ETTh1.csv"))
    a = df.drop(columns=["date"]).to_numpy(float)
    cal, test, _ = split_single(a, 3420, "")
    return cal, test, "ETTh1, 7 channels, hourly; calibration first 3,420 h, test the next 3 episodes (5,000 / 5,000 / 4,000 h)"


def pamap2():
    z = zipfile.ZipFile(os.path.join(RAW, "pamap2.zip"))
    inner = zipfile.ZipFile(io.BytesIO(z.read("PAMAP2_Dataset.zip")))
    cols = [4, 5, 6, 21, 22, 23, 38, 39, 40]          # +-16 g accelerometer axes of the hand, chest and ankle IMUs
    out = []
    for s in ("101", "102", "105", "108"):
        a = np.loadtxt(io.BytesIO(inner.read(f"PAMAP2_Dataset/Protocol/subject{s}.dat")))
        x = a[:, cols]                                  # native 100 Hz (decimation would hit the scattered NaN)
        ok = ~np.isnan(x).any(1)
        best, i = (0, 0), 0
        while i < len(ok):
            if ok[i]:
                j = i
                while j < len(ok) and ok[j]:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
        assert best[1] - best[0] >= EP, s
        k = best[0]
        out.append((s, x[k:k + EP]))
    return ([out[0][1]], [o[1] for o in out[1:]],
            "PAMAP2 protocol recordings, 9 accelerometer axes (+-16 g; hand, chest, ankle) at 100 Hz; first 5,000 "
            "samples of each subject's longest NaN-free run; calibration subject 101, test subjects 102, 105, 108")


def hydraulic():
    z = zipfile.ZipFile(os.path.join(RAW, "hydraulic.zip"))
    ps = [np.loadtxt(io.BytesIO(z.read(f"PS{i}.txt"))) for i in range(1, 7)]
    prof = np.loadtxt(io.BytesIO(z.read("profile.txt")))
    cyc = [0, 500, 1100, 1700]
    return ([np.column_stack([p[cyc[0], :EP] for p in ps])],
            [np.column_stack([p[c, :EP] for p in ps]) for c in cyc[1:]],
            f"pressure sensors PS1-PS6 (100 Hz), first 5,000 samples of cycles {cyc} (calibration cycle 0); "
            f"profiles (cooler, valve, pump, accumulator, stable) {prof[cyc].tolist()}")


def geolife():
    z = zipfile.ZipFile(os.path.join(RAW, "geolife_1.3.zip"))
    files = sorted(n for n in z.namelist() if n.endswith(".plt"))
    order = rng.permutation(len(files))
    sel, users = [], set()
    for i in order:
        n = files[i]
        u = n.split("/")[2]
        if u in users:
            continue
        rows = [l.split(",") for l in z.read(n).decode().splitlines()[6:]]
        if len(rows) < 2000:
            continue
        lat = np.array([float(r[0]) for r in rows])
        lon = np.array([float(r[1]) for r in rows])
        days = np.array([float(r[4]) for r in rows])
        t = (days - days[0]) * 86400.0
        dt = np.diff(t)
        if (dt <= 0).any() or (dt > 5.5).any():
            continue
        R = 6371000.0
        xm = np.radians(lon - lon[0]) * R * np.cos(np.radians(lat[0]))
        ym = np.radians(lat - lat[0]) * R
        sp = np.hypot(np.diff(xm), np.diff(ym)) / dt
        acc = np.abs(np.diff(sp)) / dt[1:]
        if sp.max() > 50 or acc.max() > 10:
            continue
        L = min(EP, len(t))
        sel.append((n, t[:L] - t[0], np.column_stack([xm[:L], ym[:L]])))
        users.add(u)
        if len(sel) == 4:
            break
    return ([sel[0][2]], [s[2] for s in sel[1:]],
            "GeoLife 1.3 tracks (one per user, random order with a fixed seed), >= 2,000 fixes, sampling intervals "
            "<= 5.5 s, implied speed <= 50 m/s and |acceleration| <= 10 m/s^2 everywhere; local metric projection (m) "
            f"around the first fix; first 5,000 fixes; calibration {sel[0][0]}, test {[s[0] for s in sel[1:]]}",
            [sel[0][1]], [s[1] for s in sel[1:]])


def jena():
    """reserve collection: replaces Beijing, whose six pollutants have no NA-free run longer than 816 h"""
    z = zipfile.ZipFile(os.path.join(RAW, "jena_climate_2009_2016.csv.zip"))
    df = pd.read_csv(io.BytesIO(z.read("jena_climate_2009_2016.csv")))
    cols = ["p (mbar)", "T (degC)", "Tdew (degC)", "rh (%)", "wv (m/s)", "rho (g/m**3)"]
    a = df[cols].to_numpy(float)
    t = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S").to_numpy()
    dt = np.r_[600.0, np.diff(t).astype("timedelta64[s]").astype(float)]
    badv, badt = (a <= -9000).any(1), dt != 600.0

    def window(k):
        while True:
            bv = np.where(badv[k:k + EP])[0]
            bt = np.where(badt[k + 1:k + EP])[0] + 1
            if not len(bv) and not len(bt):
                return k
            k += int(max(bv.max() + 1 if len(bv) else 0, bt.max() if len(bt) else 0))
    ks = [window(k) for k in (0, 105000, 210000, 315000)]
    return ([a[ks[0]:ks[0] + EP]], [a[k:k + EP] for k in ks[1:]],
            f"MPI-BGC Jena weather station (Keras copy of the 2009-2016 records), 10-min p, T, Tdew, rh, wv, rho; "
            f"windows of 5,000 regular steps without -9999 codes starting at rows {ks} (calibration the first)")


COLL = [("saugeen", saugeen), ("silso", silso), ("births", births), ("pedestrian", pedestrian), ("metro", metro),
        ("jena", jena), ("ett", ett), ("pamap2", pamap2), ("hydraulic", hydraulic), ("geolife", geolife)]


def main():
    os.makedirs(OUT, exist_ok=True)
    man = {"created": datetime.now().isoformat(timespec="seconds"), "episode_max": EP, "collections": {}}
    for name, f in COLL:
        r = f()
        cal, test, note = r[:3]
        tc = r[3] if len(r) > 3 else [np.arange(len(c), dtype=float) for c in cal]
        tt = r[4] if len(r) > 4 else [np.arange(len(e), dtype=float) for e in test]
        arr = {}
        for i, (c, t) in enumerate(zip(cal, tc)):
            arr[f"calib_{i}"], arr[f"t_calib_{i}"] = c, t
        for i, (e, t) in enumerate(zip(test, tt)):
            assert not np.isnan(e).any(), name
            arr[f"test_{i}"], arr[f"t_test_{i}"] = e, t
        p = os.path.join(OUT, f"{name}.npz")
        np.savez(p, **arr)
        man["collections"][name] = {"note": note, "D": int(test[0].shape[1]), "calib_lengths": [len(c) for c in cal],
                                    "test_lengths": [len(e) for e in test],
                                    "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
        print(name, man["collections"][name]["D"], man["collections"][name]["calib_lengths"],
              man["collections"][name]["test_lengths"], flush=True)
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

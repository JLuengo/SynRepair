"""Download raw recordings and extract the IMS archives with 7-Zip. Prepare calibration and test episodes in
clean/*.npz and write clean/manifest.json.
Usage: python ext10_prepare.py <ext10_data_dir> <download|prepare>"""
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


ROOT, MODE = sys.argv[1], sys.argv[2]
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "clean")
EP = 5000
MIN_RUN = 10000
SEVENZIP = os.environ.get("SEVENZIP") or shutil.which("7z")
PHYSIONET = "https://physionet.org/files"


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def fetch(url, path, tries=4):
    """download url to path (skipped if the file exists); -> path"""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download"}),
                                        timeout=300) as r:
                data = r.read()
            with open(path + ".part", "wb") as fh:
                fh.write(data)
            os.replace(path + ".part", path)
            return path
        except Exception as e:                                         # noqa: BLE001
            if k == tries - 1:
                raise RuntimeError(f"download failed: {url}: {e}")
            time.sleep(5 * (k + 1))


def to_lattice(cal, test):
    """channels whose calibration and test values are integer multiples of the calibration step -> in units of that
    step; the others unchanged. cal, test: lists of (L x D) arrays -> cal, test, steps (None: unchanged)"""
    D = cal[0].shape[1]
    steps = []
    for d in range(D):
        u = np.unique(np.concatenate([c[:, d] for c in cal]))
        g = np.diff(u)
        c = float(g[g > 0].min()) if (g > 0).any() else None
        ok = c is not None and all(np.abs(e[:, d] / c - np.round(e[:, d] / c)).max() < 1e-6 for e in cal + test)
        steps.append(c if ok else None)
    conv = lambda e: np.column_stack([np.round(e[:, d] / steps[d]) if steps[d] else e[:, d] for d in range(D)])
    return [conv(e) for e in cal], [conv(e) for e in test], steps



def stretches(ok):
    """boolean vector -> list of (start, end) of runs of True"""
    d = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def windows_from_stretches(X, t, ok, n_need=4):
    """consecutive windows of EP rows of the stretches of >= MIN_RUN complete rows, in time order -> list of (x, t)"""
    out = []
    for a, b in stretches(ok):
        if b - a < MIN_RUN:
            continue
        for s in range(a, b - EP + 1, EP):
            out.append((X[s:s + EP], t[s:s + EP]))
            if len(out) == n_need:
                return out
    return out


def finish(name, wins, note):
    """wins: list of (x, t), the first for calibration -> the tuple of main() or None if fewer than four"""
    if len(wins) < 4:
        return None
    cal, test, steps = to_lattice([wins[0][0]], [w[0] for w in wins[1:4]])
    note = note + "; lattice steps: " + ", ".join("-" if s is None else f"{s:g}" for s in steps)
    return cal, test, note, [wins[0][1]], [w[1] for w in wins[1:4]]


# ----------------------------------------------------------------------------------------------- incart
def wfdb16(hea, dat):
    lines = [l for l in open(hea).read().splitlines() if l and not l.startswith("#")]
    nsig, fs, n = lines[0].split()[1:4]
    nsig, fs, n = int(nsig), float(fs), int(n)
    fmts = [l.split()[1] for l in lines[1:1 + nsig]]
    names = [l.split()[-1] for l in lines[1:1 + nsig]]
    need(all(f == "16" for f in fmts), f"{hea}: not WFDB format 16")
    x = np.fromfile(dat, dtype="<i2")
    need(x.size == nsig * n, f"{dat}: size")
    return names, fs, x.reshape(n, nsig).astype(np.int64)


def incart(download=False):
    leads = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    elig, a = [], 15420
    for r in range(1, 76):
        rec = f"I{r:02d}"
        hea = fetch(f"{PHYSIONET}/incartdb/1.0.0/{rec}.hea", os.path.join(RAW, "incart", f"{rec}.hea"))
        dat = fetch(f"{PHYSIONET}/incartdb/1.0.0/{rec}.dat", os.path.join(RAW, "incart", f"{rec}.dat"))
        if download:
            if r == 8:
                return None
            continue
        names, fs, X = wfdb16(hea, dat)
        need(fs == 257.0 and len(X) >= MIN_RUN, f"{rec}: rate or length")
        w = X[a:a + EP][:, [names.index(l) for l in leads]].astype(float)
        if (np.abs(w) >= 32767).any() or (w.std(0) == 0).any():
            continue
        elig.append((w, np.arange(EP) / 257.0))
        if len(elig) == 4:
            break
    return finish("incart", elig, "records " + "first four eligible of I01-I75")


# ----------------------------------------------------------------------------------------------- bidmc
def bidmc(download=False):
    cols = ["RESP", "PLETH", "V", "AVR", "II"]
    elig = []
    for r in range(1, 54):
        p = fetch(f"{PHYSIONET}/bidmc/1.0.0/bidmc_csv/bidmc_{r:02d}_Signals.csv",
                  os.path.join(RAW, "bidmc", f"bidmc_{r:02d}_Signals.csv"))
        if download:
            if r == 8:
                return None
            continue
        df = pd.read_csv(p)
        df.columns = [c.strip() for c in df.columns]
        if not all(c in df.columns for c in cols) or len(df) < MIN_RUN:
            continue
        w = df[cols].to_numpy(float)[7500:12500]
        if len(w) < EP or not np.isfinite(w).all() or (w.std(0) == 0).any():
            continue
        elig.append((w, np.arange(EP) / 125.0))
        if len(elig) == 4:
            break
    return finish("bidmc", elig, "first four eligible of bidmc_01-53")


# ----------------------------------------------------------------------------------------------- gaitpdb
def gaitpdb(download=False):
    elig = []
    for s in range(1, 31):
        name = f"GaCo{s:02d}_01.txt"
        try:
            p = fetch(f"{PHYSIONET}/gaitpdb/1.0.0/{name}", os.path.join(RAW, "gaitpdb", name))
        except RuntimeError:
            continue                                                   # no such subject
        if download:
            continue
        X = np.loadtxt(p)
        if X.ndim != 2 or X.shape[1] != 19 or len(X) < MIN_RUN:
            continue
        w = X[1000:6000, 1:17]
        if len(w) < EP or not np.isfinite(w).all() or (w.std(0) == 0).any():
            continue
        elig.append((w, X[1000:6000, 0]))
        if len(elig) == 4:
            break
    return None if download else finish("gaitpdb", elig, "first four eligible of GaCo01_01-GaCo30_01")


# ----------------------------------------------------------------------------------------------- srrl
SRRL_COLS = ["Global CMP22 (vent/cor) [W/m^2]", "Direct NIP [W/m^2]", "Diffuse CM22-1 (vent/cor) [W/m^2]",
             "Downwelling IR PIR Vent [W/m^2]", "Upwelling IR PIR [W/m^2]", "Upwelling Shortwave CMP11 [W/m^2]"]


def srrl_day(day):
    p = fetch(f"https://midcdmz.nlr.gov/apps/data_api.pl?site=BMS&begin={day:%Y%m%d}&end={day:%Y%m%d}",
              os.path.join(RAW, "srrl", f"{day:%Y%m%d}.csv"))
    return p


def srrl(download=False):
    starts = [datetime(2023, 6, 1), datetime(2023, 9, 1), datetime(2023, 12, 1), datetime(2024, 3, 1)]
    wins = []
    for i, s0 in enumerate(starts):
        got = None
        for shift in range(8):
            s = s0 + timedelta(days=shift)
            days = [s + timedelta(days=k) for k in range(7)]
            paths = [srrl_day(d) for d in days]
            if download:
                break
            frames = []
            for p in paths:
                df = pd.read_csv(p)
                df.columns = [c.strip() for c in df.columns]
                if not all(c in df.columns for c in SRRL_COLS):
                    frames = None
                    break
                frames.append(df[SRRL_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float))
            if frames is None:
                continue
            X = np.concatenate(frames)
            ok = np.isfinite(X).all(1) & (X > -999).all(1)
            nreq = MIN_RUN if i == 0 else EP
            if len(X) >= nreq and ok[:nreq].all():
                got = (X[:EP], np.arange(EP, dtype=float))
                break
        if download:
            continue
        if got is None:
            return None
        wins.append(got)
    return None if download else finish("srrl", wins, "7-day windows from 2023-06-01, 2023-09-01, 2023-12-01, 2024-03-01")


# ----------------------------------------------------------------------------------------------- smd
def smd(download=False):
    names = ["machine-1-1", "machine-1-2", "machine-1-3", "machine-1-4"]
    eps = []
    for n in names:
        p = fetch(f"https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset/train/{n}.txt",
                  os.path.join(RAW, "smd", f"{n}.txt"))
        if download:
            continue
        X = np.loadtxt(p, delimiter=",")
        need(len(X) >= MIN_RUN, f"{n}: length")
        eps.append(X[:EP])
    if download:
        return None
    keep = [d for d in range(eps[0].shape[1]) if all(len(np.unique(e[:, d])) > 2 for e in eps)][:32]
    if len(keep) < 3:
        return None
    wins = [(e[:, keep], np.arange(EP, dtype=float)) for e in eps]
    return finish("smd", wins, f"machines 1-1 (calibration), 1-2, 1-3, 1-4; metrics kept {keep}")


# ----------------------------------------------------------------------------------------------- ims
def ims(download=False):
    z = fetch("https://data.nasa.gov/docs/legacy/IMS.zip", os.path.join(RAW, "ims", "IMS.zip"))
    ex = os.path.join(RAW, "ims", "x")
    if not os.path.isdir(ex):
        subprocess.run([SEVENZIP, "x", "-y", f"-o{ex}", z], check=True, stdout=subprocess.DEVNULL)
    inner_done = os.path.join(RAW, "ims", "inner.done")
    if not os.path.exists(inner_done):
        inner = [os.path.join(dp, f) for dp, _, fs in os.walk(ex) for f in fs
                 if "1st_test" in f.lower() and f.lower().endswith((".rar", ".7z", ".zip"))
                 and "__macosx" not in dp.lower() and not f.startswith("._")]
        need(len(inner) == 1, f"IMS: inner archive of the first test not found: {inner}")
        subprocess.run([SEVENZIP, "x", "-y", f"-o{ex}", inner[0]], check=True, stdout=subprocess.DEVNULL)
        open(inner_done, "w").write(inner[0])
    if download:
        return None
    first = None
    for dirpath, dirs, files in os.walk(ex):
        if os.path.basename(dirpath).lower().startswith("1st_test") and "__macosx" not in dirpath.lower():
            first = (dirpath, sorted(files))
    need(first is not None, "IMS: 1st_test not found")
    d, files = first
    pick = [files[0], files[100], files[200], files[300]]
    wins = []
    for f in pick:
        X = np.loadtxt(os.path.join(d, f))
        need(X.ndim == 2 and X.shape[1] == 8 and len(X) >= MIN_RUN, f"IMS {f}: shape {X.shape}")
        wins.append((X[:EP], np.arange(EP) / 20480.0))
    return finish("ims", wins, f"1st_test files {pick}")


# ----------------------------------------------------------------------------------------------- usgs
USGS_SITES = ["USGS-05420500", "USGS-03612600", "USGS-01646500", "USGS-11447650", "USGS-05586300"]
USGS_PARAMS = ["00010", "00095", "00300", "00400", "63680"]


def usgs_series(site, par):
    p = os.path.join(RAW, "usgs", f"{site}_{par}.json")
    if not os.path.exists(p):
        url = ("https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items?f=json&limit=50000"
               f"&monitoring_location_id={site}&parameter_code={par}&time=2023-01-01T00:00:00Z/2023-12-31T23:59:59Z")
        feats = []
        while url:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-download"}),
                                        timeout=300) as r:
                js = json.loads(r.read())
            feats += [(f["properties"]["time"], f["properties"]["value"]) for f in js.get("features", [])]
            url = next((l["href"] for l in js.get("links", []) if l.get("rel") == "next"), None)
            time.sleep(0.5)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            json.dump(feats, fh)
    return json.load(open(p))


def usgs(download=False):
    for site in USGS_SITES:
        ser = {par: usgs_series(site, par) for par in USGS_PARAMS}
        if any(len(v) == 0 for v in ser.values()):
            continue
        if download:
            continue
        frames = []
        for par in USGS_PARAMS:
            s = pd.Series({pd.Timestamp(t): pd.to_numeric(v, errors="coerce") for t, v in ser[par]}, name=par)
            frames.append(s[~s.index.duplicated()])
        df = pd.concat(frames, axis=1).sort_index()
        grid = pd.date_range(df.index.min(), df.index.max(), freq="15min")
        df = df.reindex(grid)
        X = df.to_numpy(float)
        ok = np.isfinite(X).all(1)
        t = (grid - grid[0]).total_seconds().to_numpy() / 60.0
        wins = windows_from_stretches(X, t, ok)
        res = finish("usgs", wins, f"site {site}, 2023, 15-min")
        if res is not None:
            return res
    return None


# ----------------------------------------------------------------------------------------------- ndbc
def ndbc(download=False):
    rows = []
    for y in range(2015, 2024):
        p = fetch(f"https://www.ndbc.noaa.gov/data/historical/stdmet/46042h{y}.txt.gz",
                  os.path.join(RAW, "ndbc", f"46042h{y}.txt.gz"))
        if download:
            continue
        txt = gzip.open(p, "rt").read().splitlines()
        hdr = txt[0].lstrip("#").split()
        for l in txt[2:]:
            v = l.split()
            if len(v) != len(hdr):
                continue
            rows.append(dict(zip(hdr, v)))
    if download:
        return None
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["YY"] + "-" + df["MM"] + "-" + df["DD"] + " " + df["hh"] + ":" + df["mm"])
    for c in ("WVHT", "DPD", "APD", "WTMP"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[(df["WVHT"] < 99)].copy()
    df["ts"] = df["ts"].dt.floor("h")
    df = df.drop_duplicates("ts").set_index("ts").sort_index()
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(grid)
    X = df[["WVHT", "DPD", "APD", "WTMP"]].to_numpy(float)
    miss = (X >= 99).any(1) | ~np.isfinite(X).all(1)
    X[miss] = np.nan
    t = (grid - grid[0]).total_seconds().to_numpy() / 3600.0
    return finish("ndbc", windows_from_stretches(X, t, ~miss), "buoy 46042, hourly wave records 2015-2023")


# ----------------------------------------------------------------------------------------------- omni
OMNI_FIELDS = [(59, 67), (67, 75), (91, 99), (99, 107), (123, 131), (155, 162), (162, 171)]   # 0-based [a, b)


def omni(download=False):
    nines = re.compile(r"^-?9+\.?9*$")
    for y in (2019, 2020, 2021):
        p = fetch(f"https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_min{y}.asc",
                  os.path.join(RAW, "omni", f"omni_min{y}.asc"))
        if download:
            continue
        lines = open(p).read().splitlines()
        X = np.full((len(lines), len(OMNI_FIELDS)), np.nan)
        for i, l in enumerate(lines):
            for j, (a, b) in enumerate(OMNI_FIELDS):
                s = l[a:b].strip()
                if s and not nines.match(s):
                    X[i, j] = float(s)
        t = np.arange(len(lines), dtype=float)                       # minutes of the year (complete files)
        res = finish("omni", windows_from_stretches(X, t, np.isfinite(X).all(1)), f"year {y}, 1-min")
        if res is not None:
            return res
    return None


# ----------------------------------------------------------------------------------------------- iris
def iris(download=False):
    return None


# ----------------------------------------------------------------------------------------------- geomag (reserve)
def geomag(download=False):
    frames = []
    for k in range(12):                                                # 60 days in 5-day requests
        s = datetime(2023, 1, 1) + timedelta(days=5 * k)
        e = s + timedelta(days=5) - timedelta(minutes=1)
        p = fetch(f"https://geomag.usgs.gov/ws/data/?id=BOU&starttime={s:%Y-%m-%dT%H:%M:%SZ}&endtime={e:%Y-%m-%dT%H:%M:%SZ}"
                  "&elements=X,Y,Z&sampling_period=60&format=iaga2002", os.path.join(RAW, "geomag", f"BOU_{s:%Y%m%d}.txt"))
        if download:
            continue
        lines = open(p).read().splitlines()
        i = next(j for j, l in enumerate(lines) if l.startswith("DATE"))
        for l in lines[i + 1:]:
            v = l.split()
            if len(v) >= 6:
                frames.append([float(x) for x in v[3:6]])
    if download:
        return None
    X = np.array(frames)
    X[(X >= 99999).any(1)] = np.nan
    t = np.arange(len(X), dtype=float)
    return finish("geomag", windows_from_stretches(X, t, np.isfinite(X).all(1)), "BOU, 1-min X, Y, Z, 2023-01-01 to 03-01")


MAIN = [("incart", incart), ("bidmc", bidmc), ("gaitpdb", gaitpdb), ("srrl", srrl), ("smd", smd), ("ims", ims),
        ("usgs", usgs), ("ndbc", ndbc), ("omni", omni), ("iris", iris)]
RESERVES = [("geomag", geomag)]


def main():
    if MODE == "download":
        for name, fn in MAIN + RESERVES:
            try:
                fn(download=True)
                print(name, "downloaded", flush=True)
            except Exception as e:                                     # noqa: BLE001
                print(name, "download error:", e, flush=True)
        return
    need(MODE == "prepare", "mode: download or prepare")
    os.makedirs(OUT, exist_ok=True)
    man = {"created": datetime.now().isoformat(timespec="seconds"), "episode_max": EP, "collections": {}}
    qualified = []
    for name, fn in MAIN + RESERVES:
        if name in dict(RESERVES) and len(qualified) >= 10:
            break
        res = fn()
        if res is None:
            man["collections"][name] = {"note": "not counted", "counted": False}
            print(name, "not counted", flush=True)
            continue
        cal, test, note, tcal, ttest = res
        D = cal[0].shape[1]
        if not 3 <= D <= 32:
            man["collections"][name] = {"note": f"not counted: {D} channels", "counted": False}
            continue
        arrs = {}
        for sp, eps, ts in (("calib", cal, tcal), ("test", test, ttest)):
            for i, (x, t) in enumerate(zip(eps, ts)):
                need(x.ndim == 2 and len(t) == len(x) and np.isfinite(x).all() and (np.diff(t) > 0).all(),
                     f"{name} {sp} {i} malformed")
                arrs[f"{sp}_{i}"] = x.astype(float)
                arrs[f"t_{sp}_{i}"] = np.asarray(t, float)
        path = os.path.join(OUT, f"{name}.npz")
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **arrs)
        man["collections"][name] = {"note": note, "counted": True, "D": int(D),
                                    "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        qualified.append(name)
        print(name, D, "channels", flush=True)
    for n in qualified:
        man["collections"][n]["role"] = "confirm"
    with open(os.path.join(OUT, "manifest.json"), "x") as fh:
        json.dump(man, fh, indent=1)
    print("qualified:", qualified, flush=True)


if __name__ == "__main__":
    main()

"""Read raw recordings and the GeoLife test manifest. Write calibration and test arrays and a manifest under
clean/.
Usage: python ext9_prepare.py <ext9_data_dir>"""
import hashlib
import io
import json
import os
import sys
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from icl_eval_loaders import grid_decimals  # noqa: E402

ROOT = sys.argv[1]
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "clean")
EP = 5000
MIN_RUN = 10000
rng = np.random.default_rng(20261208)
BIOSEMI32 = ["Fp1", "AF3", "F7", "F3", "FC1", "FC5", "T7", "C3", "CP1", "CP5", "P7", "P3", "Pz", "PO3", "O1", "Oz",
             "O2", "PO4", "P4", "P8", "CP6", "CP2", "C4", "T8", "FC6", "FC2", "F4", "F8", "AF4", "Fp2", "Fz", "Cz"]


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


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


def read_edf(path):
    """minimal EDF reader -> labels, samples per record, physical / digital ranges, digital data per signal (int)"""
    raw = open(path, "rb").read()
    ns, nrec = int(raw[252:256]), int(raw[236:244])
    h = raw[256:256 + 256 * ns]
    fields, o, out = [("label", 16), ("trans", 80), ("dim", 8), ("pmin", 8), ("pmax", 8), ("dmin", 8), ("dmax", 8),
                      ("pref", 80), ("nsamp", 8), ("res", 32)], 0, {}
    for name, w in fields:
        out[name] = [h[o + i * w:o + (i + 1) * w].decode("latin1").strip() for i in range(ns)]
        o += w * ns
    nsamp = [int(v) for v in out["nsamp"]]
    rec = sum(nsamp)
    body = np.frombuffer(raw[256 + 256 * ns:256 + 256 * ns + 2 * rec * nrec], dtype="<i2").reshape(nrec, rec)
    sig, a = [], 0
    for n in nsamp:
        sig.append(body[:, a:a + n].reshape(-1).astype(np.int64))
        a += n
    return out, nsamp, sig, float(raw[244:252])


def eeg():
    elig, notes = [], []
    for s in range(1, 13):
        sid = f"S{s:03d}"
        hdr, nsamp, sig, dur = read_edf(os.path.join(RAW, "eegmmidb", f"{sid}R03.edf"))
        lab = {l.replace(".", "").upper(): i for i, l in enumerate(hdr["label"])}
        idx = [lab.get(c.upper()) for c in BIOSEMI32]
        if None in idx:
            notes.append(f"{sid}: missing electrodes")
            continue
        fs = [nsamp[i] / dur for i in idx]
        if any(f != 160.0 for f in fs) or any(hdr["pmin"][i] != hdr["dmin"][i] or hdr["pmax"][i] != hdr["dmax"][i]
                                               for i in idx):
            notes.append(f"{sid}: not 160 Hz or not integer uV")
            continue
        X = np.column_stack([sig[i] for i in idx]).astype(float)
        lim = np.array([[float(hdr["dmin"][i]), float(hdr["dmax"][i])] for i in idx])
        w = X[:EP]
        if len(X) < MIN_RUN or ((w <= lim[:, 0]) | (w >= lim[:, 1])).any() or (w.std(0) == 0).any():
            notes.append(f"{sid}: too short, at a digital limit or constant")
            continue
        elig.append((sid, w))
        if len(elig) == 4:
            break
    need(len(elig) == 4, "fewer than four eligible EEG subjects")
    t = np.arange(EP) / 160.0
    cal, test, steps = to_lattice([elig[0][1]], [e[1] for e in elig[1:]])
    return (cal, test,
            f"PhysioNet eegmmidb 1.0.0, run R03, BioSemi-32 electrodes {BIOSEMI32}, integer uV, 160 Hz; first {EP} "
            f"samples; calibration {elig[0][0]}, test {[e[0] for e in elig[1:]]}; skipped: {notes}; steps {steps}",
            [t], [t, t, t])


def gas():
    z = zipfile.ZipFile(os.path.join(RAW, "gas_dynamic_mixtures.zip"))
    with z.open("ethylene_CO.txt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", skiprows=1, header=None, usecols=range(3, 19), dtype=float, engine="c")
    a = df.to_numpy(float)
    starts = [600_000, 1_600_000, 2_600_000, 3_600_000]
    need(not np.isnan(a[starts[0]:starts[-1] + EP]).any(), "gas: missing values in the used stretch")
    eps = []
    for s in starts:
        w = np.round(a[s:s + EP], 2)
        need(len(w) == EP and not np.isnan(w).any() and (w.std(0) > 0).all(), f"gas window at row {s} not usable")
        eps.append(w)
    t = np.arange(EP) * 0.01
    cal, test, steps = to_lattice([eps[0]], eps[1:])
    outside = np.ones(len(a), bool)
    for s in starts:
        outside[max(0, s - EP):s + 2 * EP] = False
    lev = [np.unique(np.round(a[outside & ~np.isnan(a[:, d]), d], 2)) for d in range(a.shape[1])]
    cover = [float(np.mean([np.isin(e[:, d], lev[d]).mean() for e in cal + test])) for d in range(a.shape[1])]
    return (cal, test,
            f"UCI gas sensor array under dynamic gas mixtures, ethylene_CO recording ({len(a)} rows at 100 Hz, rows "
            f"{starts[0]}-{starts[-1] + EP} complete), 16 sensor channels, 2 decimals; windows of {EP} rows starting at "
            f"rows {starts} (calibration the first); steps {steps}; levels per channel from the rows outside the "
            f"windows: counts {[len(x) for x in lev]}, share of the episodes' values among them "
            f"{[round(c, 4) for c in cover]}", [t], [t, t, t], {f"levels_{d}": lev[d] for d in range(len(lev))})


def last_sunday(year, month):
    d = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return (d - pd.Timedelta(days=(d.dayofweek + 1) % 7)).normalize()


def electricity():
    z = zipfile.ZipFile(os.path.join(RAW, "electricity_load_2011_2014.zip"))
    df = pd.read_csv(io.BytesIO(z.read("LD2011_2014.txt")), sep=";", decimal=",", index_col=0)
    df.index = pd.to_datetime(df.index)
    starts = [pd.Timestamp(s) for s in ("2012-04-02", "2012-11-05", "2013-04-01", "2013-11-04")]
    dst = [last_sunday(y, m) for y in (2011, 2012, 2013, 2014) for m in (3, 10)]
    wins = []
    for s in starts:
        i = df.index.get_loc(s)
        w = df.iloc[i:i + EP]
        need(len(w) == EP and (np.diff(w.index.values).astype("timedelta64[s]").astype(int) == 900).all(),
             f"electricity window at {s} not regular")
        days = set(w.index.normalize())
        need(not any(d in days for d in dst), f"electricity window at {s} holds a daylight-saving change day")
        wins.append(w)
    i0 = df.index.get_loc(starts[0])
    ref = df.iloc[i0:i0 + 2 * EP].to_numpy(float)                     # calibration window + the 5,000 rows after it
    need(len(ref) == 2 * EP and df.index[i0 + 2 * EP - 1] < starts[1], "electricity: reference rows reach a test window")
    elig = []
    for j in range(df.shape[1]):
        v, c0 = ref[:, j], ref[:EP, j]
        if np.isnan(v).any() or (v == 0).any() or c0.std() == 0:
            continue
        u = np.unique(c0)
        g = np.diff(u)
        c = g[g > 0].min()
        if np.abs(c0 / c - np.round(c0 / c)).max() < 1e-6:
            elig.append(j)
    need(len(elig) >= 32, f"only {len(elig)} eligible meters")
    pick = sorted(rng.permutation(elig)[:32].tolist())
    eps = [w.iloc[:, pick].to_numpy(float) for w in wins]
    need(not any(np.isnan(e).any() for e in eps), "electricity: missing values in a window")
    cal, test, steps = to_lattice([eps[0]], eps[1:])
    need(all(st is not None for st in steps), "electricity: a selected meter is off its calibration step in a test window")
    t = np.arange(EP) * 900.0
    return (cal, test,
            f"UCI ElectricityLoadDiagrams20112014, 15-min, windows of {EP} steps starting {[str(s) for s in starts]} "
            f"(calibration the first; no daylight-saving change day inside); {len(elig)} eligible meters (judged on the "
            f"10,000 rows from the calibration start: complete, no zero, not constant, on their step); 32 drawn with "
            f"seed 20261208: {[df.columns[j] for j in pick]}; steps {[round(float(x), 9) for x in steps]}",
            [t], [t, t, t])


def metropt():
    z = zipfile.ZipFile(os.path.join(RAW, "metropt3.zip"))
    cols = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
    df = pd.read_csv(io.BytesIO(z.read("MetroPT3(AirCompressor).csv")), usecols=["timestamp"] + cols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] < pd.Timestamp("2020-04-18 00:00:00")].reset_index(drop=True)
    t = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds().to_numpy()
    a = df[cols].to_numpy(float)
    ok = ~np.isnan(a).any(1)
    brk = np.r_[True, (np.diff(t) <= 0) | (np.diff(t) > 30) | ~ok[1:] | ~ok[:-1]]
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:], len(t)]
    runs = [(s, e) for s, e in zip(starts, ends) if e - s >= MIN_RUN and ok[s:e].all()]
    if not runs:
        return None
    dec = [grid_decimals(a[:, d]) for d in range(a.shape[1])]
    eps, tt, where = [], [], []
    for s, e in runs:
        for k in range(s, e - EP + 1, EP):
            eps.append(np.column_stack([np.round(a[k:k + EP, d], dec[d]) for d in range(a.shape[1])]))
            tt.append(t[k:k + EP] - t[k])
            where.append(str(df["timestamp"].iloc[k]))
            if len(eps) == 4:
                break
        if len(eps) == 4:
            break
    need(len(eps) == 4, "fewer than four MetroPT-3 episodes")
    need(all((e.std(0) > 0).all() for e in eps), "a constant MetroPT-3 channel in an episode")
    cal, test, steps = to_lattice([eps[0]], eps[1:])
    return (cal, test,
            f"UCI MetroPT-3, 7 analog channels {cols}, rows before 2020-04-18 (first failure report); "
            f"{len(runs)} stretches of >= {MIN_RUN} rows (breaks: time not increasing or jumps > 30 s; longest "
            f"{max(e - s for s, e in runs)} rows); episodes of {EP} rows starting {where} (calibration the first); "
            f"decimals {dec}; steps {steps}; recorded timestamps", [tt[0]], tt[1:])


def geolife_calib():
    """Select a GeoLife calibration track from a user outside the test trajectories."""
    old = json.load(open(os.path.join(ROOT, "..", "ext_data", "clean", "manifest.json")))["collections"]["geolife"]
    used = [p for p in old["note"].split("'") if p.endswith(".plt")]
    need(len(used) == 3, "test tracks of the first set not found in its manifest")
    users = {p.split("/")[2] for p in used}
    names = {p.split("/")[-1] for p in used}
    z = zipfile.ZipFile(os.path.join(ROOT, "..", "ext_data", "raw", "geolife_1.3.zip"))
    for n in sorted(x for x in z.namelist() if x.endswith(".plt")):
        if n.split("/")[2] in users or n.split("/")[-1] in names:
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
        return n, t[:L] - t[0], np.column_stack([xm[:L], ym[:L]]), sorted(users)
    raise RuntimeError("no eligible geolife track")


COLL = [("eeg", eeg), ("gas", gas), ("electricity", electricity), ("metropt", metropt)]


def main():
    os.makedirs(OUT, exist_ok=True)
    man = {"created": datetime.now().isoformat(timespec="seconds"), "episode_max": EP, "collections": {}}
    for name, fn in COLL:
        res = fn()
        if res is None:
            man["collections"][name] = {"note": "not counted: no qualifying stretch", "counted": False}
            print(name, "not counted", flush=True)
            continue
        cal, test, note, tcal, ttest = res[:5]
        arrs = dict(res[5]) if len(res) > 5 else {}
        for sp, eps, ts in (("calib", cal, tcal), ("test", test, ttest)):
            for i, (x, t) in enumerate(zip(eps, ts)):
                need(x.ndim == 2 and len(t) == len(x) and np.isfinite(x).all() and (np.diff(t) > 0).all(),
                     f"{name} {sp} {i} malformed")
                arrs[f"{sp}_{i}"] = x.astype(float)
                arrs[f"t_{sp}_{i}"] = np.asarray(t, float)
        path = os.path.join(OUT, f"{name}.npz")
        with open(path, "xb") as fh:
            np.savez_compressed(fh, **arrs)
        man["collections"][name] = {"note": note, "counted": True, "D": int(cal[0].shape[1]),
                                    "calib_lengths": [len(x) for x in cal], "test_lengths": [len(x) for x in test],
                                    "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
        print(name, man["collections"][name]["D"], "channels", flush=True)
    n, t, x, users = geolife_calib()
    path = os.path.join(OUT, "geolife_calib.npz")
    with open(path, "xb") as fh:
        np.savez_compressed(fh, calib_0=x.astype(float), t_calib_0=t.astype(float))
    man["geolife_calib"] = {"note": f"calibration track {n} ({len(t)} fixes; users of the test tracks excluded: {users})",
                            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    print("geolife calibration track", n, flush=True)
    with open(os.path.join(OUT, "manifest.json"), "x") as fh:
        json.dump(man, fh, indent=1)


if __name__ == "__main__":
    main()

"""Variability survey for manuscript Figure 4: every UTC minute (run on Kebne).

STAGE=survey   (SLURM array) one-minute vector RMS for every UTC minute of each released day -> WORK/windows
STAGE=analyze  joins upstream OMNI, lunation statistics, Figure 4 and recurrence table -> WORK/results
STAGE=increments  short-lag native |B| increments just outside the wake, full vs new Moon -> WORK/results

Window selection (unchanged from the ten-minute sampling of the first version): 536-544 calibration-valid native
vectors from one gain range and coefficient model, strictly increasing times, adjacent spacing <= 0.25 s, quality
bits 0-22 clear ("clean" additionally requires all bits clear). Spacecraft SSE position is interpolated linearly
from the archived five-second table at the window center (bracketing rows <= 10 s apart); the corrected
MA990130.TAB is used for 1999-01-30. All accepted windows enter the statistics; windows centered inside the
geometric lunar wake (SSE x < 0 and distance from the Moon-Sun line < 1737.4 km) are only counted. Figure 4 is one
row of three panels (phase, magnetopause, bow shock); the dayside/nightside phase comparison is in the statistics only.
"""
import os
import sys
from pathlib import Path

import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spiceypy as spice
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
MB = HERE.parents[2]
sys.path.insert(0, str(MB / "src"))
sys.path.insert(0, str(HERE.parent / "mission_validation"))
from moonbroom.magnetotail import shue_tail_radius  # noqa: E402
from paths import reference_file  # noqa: E402

# --- settings -----------------------------------------------------------------------------------------------
WORK = MB.parent / "variability_survey"
PCAL = MB / "output/pds_bundle/lp_mager_pseudocal/data/mag_9hz_pcal"
OMNI = MB / "data/omni_hro_1min"
KERNELS = [MB / "spice_kernels" / k for k in ("naif0012.tls", "de440s.bsp")]
R = 1737.4
RE = 6371.0
MIN_N, MAX_N, MAX_STEP_NS = 536, 544, 250_000_000
FLAG_MASK = (1 << 23) - 1          # quality bits 0-22
MAX_BRACKET_S = 10.0
PHASE_HALF_WIDTH = 15.0            # full/new Moon sectors
EDGE_BAND_RE = 4.0                 # bands either side of the terrestrial surfaces
MIN_PER_SIDE = 5                   # accepted minutes per lunation and side
PANEL_COLORS = ["#0F52BA", "#047857", "#9B111E"]   # sapphire, emerald, ruby (one per Figure 4 panel)
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left"})
COLS = ["utc", "doy", "Bx_SEL", "By_SEL", "Bz_SEL", "Bx_SSE", "By_SSE", "Bz_SSE", "B_RMS",
        "X_SEL", "Y_SEL", "Z_SEL", "X_SSE", "Y_SSE", "Z_SSE", "ISUN"]


def survey_day(path):
    day = pd.Timestamp(path.stem.split("_")[-2])
    tab = reference_file(day.strftime("MA%y%m%d.TAB"))
    if not tab.exists():
        return None
    ref = pd.read_csv(tab, sep=r"\s+", header=None, names=COLS, usecols=["utc", "X_SSE", "Y_SSE", "Z_SSE"])
    ref.utc = pd.to_datetime(ref.utc, format="mixed", errors="coerce")
    ref = ref.dropna().sort_values("utc")
    ref = ref[(ref[["X_SSE", "Y_SSE", "Z_SSE"]].abs() < 4000).all(axis=1)]
    c = cdflib.CDF(path)
    t = c.varget("Epoch")
    order = np.argsort(t, kind="stable")
    t = t[order]
    b, flags, valid, gain, model = [c.varget(k)[order] for k in
                                    ("B_SCD", "quality_flags", "calibration_valid", "range", "model_index")]
    zero = cdflib.cdfepoch.compute_tt2000([day.year, day.month, day.day, 0, 0, 0, 0, 0, 0])
    starts = zero + np.arange(1440, dtype=np.int64) * 60_000_000_000
    lo, hi = t.searchsorted(starts), t.searchsorted(starts + 60_000_000_000)
    rows = []
    for i, (l, h) in enumerate(zip(lo, hi)):
        if not MIN_N <= h - l <= MAX_N:
            continue
        sl = slice(l, h)
        if not (valid[sl].all() and np.ptp(gain[sl]) == 0 and np.ptp(model[sl]) == 0):
            continue
        dt = np.diff(t[sl])
        if dt.min() <= 0 or dt.max() > MAX_STEP_NS or np.any(flags[sl] & FLAG_MASK):
            continue
        rows.append((i, np.sqrt(b[sl].var(axis=0, dtype=float).sum()), not np.any(flags[sl]), int(gain[l])))
    if not rows:
        return None
    w = pd.DataFrame(rows, columns=["minute", "rms", "clean", "range"])
    w["utc"] = day + pd.to_timedelta(w.minute * 60 + 30, unit="s")
    # linear interpolation of the archived position at the window center
    rs = (ref.utc - day).dt.total_seconds().to_numpy()
    ws = (w.utc - day).dt.total_seconds().to_numpy()
    j = np.clip(np.searchsorted(rs, ws), 1, len(rs) - 1)
    ok = (rs[j] - rs[j-1] <= MAX_BRACKET_S) & (rs[j-1] <= ws) & (ws <= rs[j])
    f = np.where(ok, (ws - rs[j-1]) / np.where(rs[j] > rs[j-1], rs[j] - rs[j-1], 1), np.nan)
    for k, col in zip("xyz", ("X_SSE", "Y_SSE", "Z_SSE")):
        v = ref[col].to_numpy()
        w[k] = (1 - f) * v[j-1] + f * v[j]
    w = w.dropna(subset=["x"]).copy()
    if w.empty:
        return None
    et = np.array([spice.str2et(u.strftime("%Y-%m-%dT%H:%M:%S")) for u in w.utc])
    moon, sun = [np.asarray(spice.spkpos(body, et, "ECLIPJ2000", "NONE", "EARTH")[0]) for body in ("MOON", "SUN")]
    w["phase"] = np.degrees(np.arctan2(moon[:, 1], moon[:, 0]) - np.arctan2(sun[:, 1], sun[:, 0])) % 360
    ex = sun / np.linalg.norm(sun, axis=1)[:, None]
    ey = np.cross([0, 0, 1], ex)
    ey /= np.linalg.norm(ey, axis=1)[:, None]
    ez = np.cross(ex, ey)
    sx = sun - moon
    sx /= np.linalg.norm(sx, axis=1)[:, None]
    sy = np.cross([0, 0, 1], sx)
    sy /= np.linalg.norm(sy, axis=1)[:, None]
    position = moon + sx * w.x.to_numpy()[:, None] + sy * w.y.to_numpy()[:, None] + \
        np.cross(sx, sy) * w.z.to_numpy()[:, None]
    for name, axis in zip("XYZ", (ex, ey, ez)):
        w[name] = (position * axis).sum(axis=1) / RE
    return w.drop(columns="minute")


def survey():
    for k in KERNELS:
        spice.furnsh(str(k))
    out = WORK / "windows"
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(PCAL.glob("*/lp_pcal_mag-9hz_*_v01.cdf"))
    task, ntask = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    for path in days[task::ntask]:
        target = out / f"{path.stem.split('_')[-2]}.csv.gz"
        if target.exists():
            continue
        w = survey_day(path)
        (w if w is not None else pd.DataFrame()).to_csv(target, index=False, float_format="%.6g")
        print(path.name, 0 if w is None else len(w), flush=True)


def load():
    parts = [pd.read_csv(f, parse_dates=["utc"]) for f in sorted((WORK / "windows").glob("*.csv.gz"))
             if f.stat().st_size > 40]
    d = pd.concat(parts, ignore_index=True).sort_values("utc").reset_index(drop=True)
    d["cycle"] = np.r_[0, np.cumsum(np.diff(d.phase) < -180)]
    d["rho_moon"] = np.hypot(d.y, d.z)
    d["in_wake"] = (d.x < 0) & (d.rho_moon < R)
    d["alt"] = np.linalg.norm(d[["x", "y", "z"]], axis=1) - R
    wind = []
    for path in sorted(OMNI.glob("*.asc")):
        a = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 1, 2, 3, 18, 27])
        a.index = (pd.Timestamp(int(a[0].iat[0]), 1, 1) + pd.to_timedelta(a[1] - 1, unit="D")
                   + pd.to_timedelta(a[2] * 60 + a[3], unit="min"))
        wind.append(a[[18, 27]])
    sw = pd.concat(wind)
    sw = sw[~sw.index.duplicated()].reindex(d.utc.dt.floor("min"))
    bz, p = sw[18].to_numpy(copy=True), sw[27].to_numpy(copy=True)
    p[(p >= 99.99) | (p <= 0)] = np.nan
    bz[np.abs(bz) >= 9999] = np.nan
    rho = np.hypot(d.Y, d.Z)
    d["mp"] = rho - shue_tail_radius(d.X, p, bz)
    dx = d.X - 3
    d["bs"] = (rho - np.sqrt((23.3 - 1.16 * dx)**2 - dx**2)).where(d.X < 0)
    return d


def lunation_profile(sub, key, bins):
    g = sub.groupby(["cycle", pd.cut(sub[key], bins)], observed=True).rms.agg(["size", "median"])
    mat = g["median"].where(g["size"] >= MIN_PER_SIDE).unstack().reindex(columns=pd.IntervalIndex.from_breaks(bins))
    ok = mat.count() >= 5
    return (bins[1:] + bins[:-1]) / 2, mat.median().where(ok), mat.quantile(.25).where(ok), mat.quantile(.75).where(ok)


def paired(a, b):
    def med(part):
        z = part.groupby("cycle").rms.agg(["size", "median"])
        return z.loc[z["size"] >= MIN_PER_SIDE, "median"]
    p = pd.concat([med(a), med(b)], axis=1, keys=["a", "b"]).dropna()
    delta = p.a - p.b
    n, pos = len(delta), int((delta > 0).sum())
    return dict(cycles=n, positive=pos, side_a=p.a.median(), side_b=p.b.median(), paired_difference=delta.median(),
                sign_p=binomtest(pos, n).pvalue if n else np.nan)


def analyze():
    res = WORK / "results"
    res.mkdir(parents=True, exist_ok=True)
    d = load()
    full = d[d.cycle.between(1, d.cycle.max() - 1)]
    day_side, night = full[full.x > 0], full[full.x <= 0]
    counts = dict(windows_all=len(d), dates=d.utc.dt.date.nunique(), windows_in_wake=int(d.in_wake.sum()),
                  complete_lunations=int(d.cycle.max() - 1), windows_complete_lunations=len(full),
                  windows_complete_in_wake=int(full.in_wake.sum()), dayside=len(day_side), nightside=len(night),
                  mp_supported_dayside=int(day_side.mp.notna().sum()), bs_supported_dayside=int(day_side.bs.notna().sum()))
    rows = []

    def phase_test(name, g):
        full_moon = g[g.phase.between(180 - PHASE_HALF_WIDTH, 180 + PHASE_HALF_WIDTH)]
        new_moon = g[(g.phase < PHASE_HALF_WIDTH) | (g.phase >= 360 - PHASE_HALF_WIDTH)]
        rows.append(dict(contrast="phase full-new", screen=name, **paired(full_moon, new_moon)))
    for name, g in [("all", full), ("strict_clock", full[full.clean]), ("lunar_dayside", day_side),
                    ("lunar_nightside", night), ("alt_lt_50km", full[full.alt < 50]),
                    ("alt_ge_80km", full[full.alt >= 80]), ("range_1", full[full["range"] == 1])]:
        phase_test(name, g)
    for key in ("mp", "bs"):
        base = day_side.dropna(subset=[key])
        screens = {"dayside": base, "strict_clock": base[base.clean], "dawn": base[base.Y < 0], "dusk": base[base.Y >= 0]}
        for shift in (-EDGE_BAND_RE, EDGE_BAND_RE):
            screens[f"edge_shift_{shift:+.0f}RE"] = base.assign(**{key: base[key] - shift})
        for name, g in screens.items():
            inside = g[(g[key] >= -EDGE_BAND_RE) & (g[key] < 0)]
            outside = g[(g[key] >= 0) & (g[key] < EDGE_BAND_RE)]
            rows.append(dict(contrast=f"{key} inside-outside", screen=name, **paired(inside, outside)))
    stats = pd.DataFrame(rows)
    stats.to_csv(res / "variability_recurrence_full.csv", index=False)
    pd.Series(counts).to_csv(res / "variability_counts_full.csv", header=["value"])

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    panels = [(axes[0], full, "phase", np.arange(0, 361, 15), "Lunar phase (degrees from new Moon)", "(a)"),
              (axes[1], day_side.dropna(subset=["mp"]), "mp", np.arange(-20, 21, 2),
               "Distance from Shue magnetopause ($R_E$)", "(b)"),
              (axes[2], day_side.dropna(subset=["bs"]), "bs", np.arange(-20, 21, 2),
               "Distance from mean bow shock ($R_E$)", "(c)")]
    for (ax, sub, key, bins, label, tag), color in zip(panels, PANEL_COLORS):
        x, med, q1, q3 = lunation_profile(sub, key, np.round(bins, 4))
        ax.plot(x, med, color=color, marker=".", ms=4)
        ax.fill_between(x, q1, q3, color=color, alpha=.2, lw=0)
        ax.set(xlabel=label, ylabel="60 s vector RMS (nT)")
        ax.set_title(tag, loc="left", fontweight="bold")
        if key == "phase":
            ax.set_xticks(np.arange(0, 361, 90))
        else:
            ax.axvline(0, color=".4", ls=":", lw=.8)
    for ext in ("pdf", "png"):
        fig.savefig(res / f"variability_position_phase.{ext}", dpi=240, bbox_inches="tight")
    print(pd.Series(counts).to_string(), stats.round(4).to_string(index=False), sep="\n", flush=True)


EDGE_RM = 0.05      # near-wake exterior: 0 <= distance from the shadow cylinder < 0.05 lunar radii
LAGS = (3, 9)       # samples (1/3 s and 1 s)
LAG_TOLERANCE_S = 0.025


def increments():
    """Median |B| increments at short lags for clean nightside minutes just outside the geometric wake."""
    res = WORK / "results"
    res.mkdir(parents=True, exist_ok=True)
    d = load()
    edge = d.rho_moon / R - 1
    sel = d[d.cycle.between(1, d.cycle.max() - 1) & (d.x < 0) & (edge >= 0) & (edge < EDGE_RM) & d.clean].copy()
    sel["sector"] = np.select([np.abs(sel.phase - 180) <= PHASE_HALF_WIDTH,
                               np.minimum(sel.phase, 360 - sel.phase) <= PHASE_HALF_WIDTH], ["full", "new"], "other")
    sel = sel[sel.sector != "other"].copy()
    for n in LAGS:
        sel[f"increment_{n}"] = np.nan
    for day, rows in sel.groupby(sel.utc.dt.normalize()):
        c = cdflib.CDF(next(PCAL.glob(day.strftime("%Y/lp_pcal_mag-9hz_%Y%m%d_v01.cdf"))))
        zero = cdflib.cdfepoch.compute_tt2000([day.year, day.month, day.day, 0, 0, 0, 0, 0, 0])
        t = c.varget("Epoch")
        order = np.argsort(t, kind="stable")
        sec = (t[order] - zero) / 1e9
        mag = np.linalg.norm(c.varget("B_SCD")[order].astype(float), axis=1)
        for i, utc in rows.utc.items():
            mid = (utc - day).total_seconds()
            lo, hi = sec.searchsorted(mid - 30), sec.searchsorted(mid + 30)
            s, v = sec[lo:hi], mag[lo:hi]
            for n in LAGS:
                use = np.abs((s[n:] - s[:-n]) - n / 9) < LAG_TOLERANCE_S
                sel.loc[i, f"increment_{n}"] = np.median(np.abs(v[n:] - v[:-n])[use]) if use.any() else np.nan
    sel.to_csv(res / "wake_edge_increments_full.csv.gz", index=False, float_format="%.6g")
    rows = []
    counts = sel.sector.value_counts()
    g = sel.groupby(["cycle", "sector"])
    for n in LAGS:
        med = g[f"increment_{n}"].median().where(g.size() >= MIN_PER_SIDE).unstack().dropna()
        rows.append(dict(lag_samples=n, minutes_full=int(counts.get("full", 0)), minutes_new=int(counts.get("new", 0)),
                         lunations=len(med), full=med.full.median(), new=med.new.median(),
                         full_lower=int((med.full < med.new).sum()), paired_difference=(med.full - med.new).median(),
                         sign_p=binomtest(int((med.full < med.new).sum()), len(med)).pvalue if len(med) else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(res / "wake_edge_increments_summary_full.csv", index=False)
    print(out.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    {"survey": survey, "analyze": analyze, "increments": increments}[os.environ.get("STAGE", "survey")]()

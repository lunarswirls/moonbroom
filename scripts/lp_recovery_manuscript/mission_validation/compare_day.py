"""Mission-wide five-second comparison of released 9 Hz pseudocalibrated MAG with the PDS archive.

Generalizes compare_mag_archive.py (identical window criteria) to every
released day. Writes one per-window CSV per day plus a per-day denominator table.
Run as a SLURM array; task i handles days i, i+N, ... (N = SLURM_ARRAY_TASK_COUNT).
"""
import os
import sys

import cdflib
import numpy as np
import pandas as pd

if __package__:
    from .paths import MB, PDS, WINDOWS as OUT, reference_file
else:
    from paths import MB, PDS, WINDOWS as OUT, reference_file

sys.path.insert(0, str(MB / "src"))
from moonbroom.archive_calibration import mag_sse_reference_to_scd  # noqa: E402

PCAL = MB / "output/pds_bundle/lp_mager_pseudocal/data/mag_9hz_pcal"
ATT = MB / "data/pds_level0/archive/lp_0019/geometry/attitude.tab"
KERNELS = [MB / "spice_kernels" / f for f in ("naif0012.tls", "de440s.bsp")]
SHIFT_LO, SHIFT_HI = 4_500_000_000, 500_000_000   # bank reference_time_offset_s = -2 s for all models
MIN_N, MAX_N, MAX_STEP = 41, 46, 225_000_000
FILL = 999.999
R_MOON = 1737.4
COLS = ["utc", "doy", "Bx_SEL", "By_SEL", "Bz_SEL", "Bx_SSE", "By_SSE", "Bz_SSE", "B_RMS",
        "X_SEL", "Y_SEL", "Z_SEL", "X_SSE", "Y_SSE", "Z_SSE", "ISUN"]

attitude = pd.read_csv(ATT, header=None, names=["utc", "rpm", "longitude_deg", "latitude_deg"])


def compare(cdf_path):
    day = cdf_path.name.split("_")[3]
    tab = reference_file(f"MA{day[2:]}.TAB")
    if not tab.exists():
        return dict(date=day, reference_windows=0, note="no archive file"), None
    ref = pd.read_csv(tab, sep=r"\s+", header=None, names=COLS)
    ref.utc = pd.to_datetime(ref.utc, utc=True)
    ref = ref.sort_values("utc").reset_index(drop=True)
    fill = (ref[["Bx_SSE", "By_SSE", "Bz_SSE"]] == FILL).any(axis=1).to_numpy()
    ref = mag_sse_reference_to_scd(ref, attitude, KERNELS, attitude_frame="ECLIPJ2000").reset_index(drop=True)
    c = cdflib.CDF(cdf_path)
    t = c.varget("Epoch"); order = np.argsort(t, kind="stable"); t = t[order]
    field = c.varget("B_SCD")[order].astype(float)
    valid = c.varget("calibration_valid")[order] == 1
    gain = c.varget("range")[order]
    model = c.varget("model_index")[order]
    qual = c.varget("quality_flags")[order]
    y, m, d = int(day[:4]), int(day[4:6]), int(day[6:])
    midnight = cdflib.cdfepoch.compute_tt2000([y, m, d, 0, 0, 0, 0, 0, 0])
    centers = midnight + (ref.utc - ref.utc.dt.normalize()).to_numpy(dtype="timedelta64[ns]").astype("int64")
    lo = t.searchsorted(centers - SHIFT_LO); hi = t.searchsorted(centers + SHIFT_HI)
    n = hi - lo
    reason = np.full(len(ref), "", dtype=object)
    pred = np.full((len(ref), 3), np.nan)
    rng = np.full(len(ref), -1); mdl = np.full(len(ref), -1); qany = np.zeros(len(ref), bool)
    for i in range(len(ref)):
        if fill[i]:
            reason[i] = "reference_fill"; continue
        if n[i] == 0:
            reason[i] = "no_native_samples"; continue
        if n[i] < MIN_N or n[i] > MAX_N:
            reason[i] = "sample_count"; continue
        s = slice(lo[i], hi[i])
        if not valid[s].all():
            reason[i] = "calibration_invalid"; continue
        if gain[s].min() != gain[s].max():
            reason[i] = "mixed_range"; continue
        dt = np.diff(t[s])
        if not (np.all(dt > 0) and dt.max() < MAX_STEP):
            reason[i] = "spacing"; continue
        reason[i] = "matched"
        pred[i] = field[s].mean(axis=0)
        rng[i] = gain[lo[i]]; mdl[i] = model[lo[i]] if np.all(model[s] == model[lo[i]]) else -2
        qany[i] = bool(np.any(qual[s] != 0))
    obs = ref[["reference_bx", "reference_by", "reference_bz"]].to_numpy()
    res = pred - obs
    w = pd.DataFrame(dict(utc=ref.utc, reason=reason, n=n, range=rng, model_index=mdl, quality_any=qany,
                          res_x=res[:, 0], res_y=res[:, 1], res_z=res[:, 2],
                          ref_x=obs[:, 0], ref_y=obs[:, 1], ref_z=obs[:, 2],
                          b_rms=ref.B_RMS, isun=ref.ISUN,
                          alt_km=np.sqrt(ref.X_SEL**2 + ref.Y_SEL**2 + ref.Z_SEL**2) - R_MOON,
                          x_sse=ref.X_SSE, y_sse=ref.Y_SSE, z_sse=ref.Z_SSE))
    summary = dict(date=day, reference_windows=len(ref), native_samples=len(t),
                   calibrated_samples=int(valid.sum()), note="")
    summary.update(w.reason.value_counts().to_dict())
    return summary, w


if __name__ == "__main__":
    days = sorted(PCAL.glob("*/lp_pcal_mag-9hz_*_v01.cdf"))
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)); ntask = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
    OUT.mkdir(exist_ok=True)
    for path in days[task::ntask]:
        day = path.name.split("_")[3]
        if (OUT / f"{day}.summary.csv").exists():
            continue
        summary, w = compare(path)
        if w is not None:
            w.to_csv(OUT / f"{day}.csv.gz", index=False, float_format="%.5g")
        pd.DataFrame([summary]).to_csv(OUT / f"{day}.summary.csv", index=False)
        print(day, summary, flush=True)

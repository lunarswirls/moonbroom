"""Direct five-second MAG comparison for the event and November validation dates."""
from recovery_paths import PROFILE_REFERENCE
import sys
import cdflib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from plot_mag_trends import DATA, COLORS, MOONBROOM, RESULTS, save
sys.path.insert(0, str(MOONBROOM / "src"))
from moonbroom.archive_calibration import mag_sse_reference_to_scd

PDS = PROFILE_REFERENCE
ATT = MOONBROOM / "data/pds_level0/archive/lp_0019/geometry/attitude.tab"
KERNELS = [MOONBROOM / "spice_kernels" / f for f in ("naif0012.tls", "de440s.bsp")]


def compare(day, selected_range):
    c = cdflib.CDF(next((DATA / "mag_9hz_pcal/1998").glob(f"lp*{day}*.cdf")))
    ref = pd.read_csv(PDS / f"ma{day[2:]}.tab", sep=r"\s+", header=None, usecols=[0, 5, 6, 7])
    ref.columns = ["utc", "Bx_SSE", "By_SSE", "Bz_SSE"]
    ref.utc = pd.to_datetime(ref.utc, utc=True)
    ref = ref.sort_values("utc")
    attitude = pd.read_csv(ATT, header=None, names=["utc", "rpm", "longitude_deg", "latitude_deg"])
    ref = mag_sse_reference_to_scd(ref, attitude, KERNELS, attitude_frame="ECLIPJ2000")
    t = c.varget("Epoch")
    order = np.argsort(t)
    t = t[order]
    field = c.varget("B_SCD")[order]
    valid = c.varget("calibration_valid")[order] == 1
    gain = c.varget("range")[order]
    midnight = cdflib.cdfepoch.compute_tt2000([1998, 11, int(day[-2:]), 0, 0, 0, 0, 0, 0])
    centers = midnight + (ref.utc - ref.utc.dt.normalize()).to_numpy(dtype="timedelta64[ns]").astype("int64")
    # November model banks prescribe a -2 s shift of the native averaging window.
    lo = t.searchsorted(centers - 4_500_000_000)
    hi = t.searchsorted(centers + 500_000_000)
    predicted = np.full((len(ref), 3), np.nan)
    for i in np.flatnonzero((hi-lo >= 41) & (hi-lo <= 46)):
        s = slice(lo[i], hi[i])
        if (valid[s].all() and gain[s].min() == gain[s].max()
                and (selected_range is None or gain[lo[i]] == selected_range)
                and np.all(np.diff(t[s]) > 0) and np.diff(t[s]).max() < 225_000_000):
            predicted[i] = field[s].mean(axis=0, dtype=float)
    observed = ref[["reference_b"+k for k in "xyz"]].to_numpy()
    observed[(ref[["Bx_SSE","By_SSE","Bz_SSE"]] == 999.999).any(axis=1)] = np.nan
    residual = predicted - observed
    good = np.isfinite(residual).all(axis=1)
    d = residual[good]
    row = dict(date=day, gain=selected_range or "all", reference_windows=len(ref), matched=len(d))
    for k, bias, rms in zip("xyz", d.mean(axis=0), np.sqrt((d*d).mean(axis=0))):
        row["bias_"+k] = bias
        row["rmse_"+k] = rms
    row["vector_rmse"] = np.sqrt((d*d).sum(axis=1).mean())
    return row, ref.utc, predicted, observed, residual


fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.5), sharex=True, layout="constrained")
rows = []
for day, gain in [("19981108", None), ("19981112", 1), ("19981114", 2)]:
    row, utc, predicted, observed, residual = compare(day, gain)
    rows.append(row)
    if gain is None:
        for arr, label, color in [(observed, "PDS five-second reference", COLORS[0]),
                                  (predicted, "Pseudocalibrated five-second mean", COLORS[1])]:
            axes[0].plot(utc, np.linalg.norm(arr, axis=1), ".", ms=.9, label=label, color=color)
        for k, color in enumerate(COLORS):
            axes[1].plot(utc, residual[:, k], ".", ms=.9, color=color, label="XYZ"[k])
        for ax in axes:
            for hour in (6, 9):
                ax.axvline(utc.iloc[0].normalize()+pd.Timedelta(hours=hour), color=".4", ls=":", lw=.7)
            ax.legend(ncol=3, fontsize=8, markerscale=4)
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axes[1].set_xlim(utc.iloc[0].normalize(), utc.iloc[0].normalize()+pd.Timedelta(days=1))
axes[0].set_ylabel("Field magnitude (nT)")
axes[1].set_ylabel("SCD residual (nT)")
axes[1].set_xlabel("8 November 1998 (UTC)")
save(fig, "mag_pds_comparison")
df = pd.DataFrame(rows)
df.to_csv(RESULTS / "mag_pds_comparison.csv", index=False)
print(df.to_string(index=False))

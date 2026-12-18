"""Locate the first shifted archive row on 1999-01-30 and test whether archive positions are shifted too."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cdflib, spiceypy as spice
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_day as C
p = next(C.PCAL.glob("*/lp_pcal_mag-9hz_19990130_v01.cdf"))
ref = pd.read_csv(C.PDS / "MA990130.TAB", sep=r"\s+", header=None, names=C.COLS); ref.utc = pd.to_datetime(ref.utc, utc=True)
ref = C.mag_sse_reference_to_scd(ref, C.attitude, C.KERNELS, attitude_frame="ECLIPJ2000").reset_index(drop=True)
c = cdflib.CDF(p); t = c.varget("Epoch"); o = np.argsort(t); t = t[o]
B = c.varget("B_SCD")[o].astype(float); v = (c.varget("calibration_valid")[o] == 1)
mid = cdflib.cdfepoch.compute_tt2000([1999, 1, 30, 0, 0, 0, 0, 0, 0])
cen = mid + (ref.utc - ref.utc.dt.normalize()).to_numpy("timedelta64[ns]").astype("int64")
obs = ref[["reference_bx", "reference_by", "reference_bz"]].to_numpy()
cs = np.vstack([np.zeros(3), np.cumsum(np.where(v[:, None], B, 0), 0)]); cv = np.r_[0, np.cumsum(v)]
def res(lag):
    lo = t.searchsorted(cen - 4_500_000_000 + int(lag*1e9)); hi = t.searchsorted(cen + 500_000_000 + int(lag*1e9))
    n = cv[hi]-cv[lo]; ok = (n >= 41) & (n == hi-lo); m = np.full((len(cen), 3), np.nan); m[ok] = (cs[hi]-cs[lo])[ok]/n[ok, None]
    return np.linalg.norm(m-obs, axis=1)
# refine lag on the afternoon
lags = np.arange(127.9, 128.9, 0.025); aft = (ref.utc >= "1999-01-30T12:30Z").to_numpy()
med = [np.nanmedian(res(L)[aft]) for L in lags]; best = lags[int(np.argmin(med))]
print("refined lag %.3f s, median %.4f nT" % (best, min(med)))
r0, r1 = res(0.0), res(best)
win = (ref.utc >= "1999-01-30T12:05Z") & (ref.utc <= "1999-01-30T12:10Z")
print(pd.DataFrame(dict(utc=ref.utc, res_lag0=r0, res_lagbest=r1, b_rms=ref.B_RMS))[win].round(3).to_string(index=False))
# positions: archive SEL position vs SPICE at label time and at label+lag
for k in ("naif0012.tls", "de440s.bsp", "lp_ask_981101-990331.bsp"): spice.furnsh(str(C.MB / "spice_kernels" / k))
def pos_err(sel_rows, shift):
    out = []
    for _, r in sel_rows.iterrows():
        et = spice.str2et((r.utc + pd.Timedelta(seconds=shift)).strftime("%Y-%m-%dT%H:%M:%S.%f"))
        pj = np.array(spice.spkpos("-25", et, "J2000", "NONE", "MOON")[0])
        # compare radius and SSE x (sunward) which are frame-robust: radius from SEL, SSE x from sun direction
        s = np.array(spice.spkpos("SUN", et, "J2000", "NONE", "MOON")[0]); s /= np.linalg.norm(s)
        out.append((np.linalg.norm(pj) - np.linalg.norm([r.X_SEL, r.Y_SEL, r.Z_SEL]), pj @ s - r.X_SSE))
    return np.array(out)
for label, sel in [("morning", ref[(ref.utc >= "1999-01-30T06:00Z")].head(200).iloc[::20]), ("afternoon", ref[(ref.utc >= "1999-01-30T15:00Z")].head(200).iloc[::20])]:
    for shift in (0.0, best):
        e = pos_err(sel, shift); print(label, "shift", shift, "median |dr| km %.2f  median |dX_SSE| km %.2f" % tuple(np.median(np.abs(e), 0)))

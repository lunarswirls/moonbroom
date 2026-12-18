"""Scan a time lag applied to the native 5-s windows on 1999-01-30 and report residual vs lag per interval."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cdflib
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
def means(lag_s):
    lo = t.searchsorted(cen - 4_500_000_000 + int(lag_s*1e9)); hi = t.searchsorted(cen + 500_000_000 + int(lag_s*1e9))
    n = cv[hi] - cv[lo]; ok = (n >= 41) & (n == hi - lo)
    out = np.full((len(cen), 3), np.nan); out[ok] = (cs[hi] - cs[lo])[ok] / n[ok, None]; return out
hours = ref.utc.dt.hour.to_numpy(); minute = ref.utc.dt.floor("30min")
import os; a,b,st=map(float,os.environ["LAGS"].split(",")); lags = np.arange(a, b+st/2, st)
res = {L: np.linalg.norm(means(L) - obs, axis=1) for L in lags}
df = pd.DataFrame(res); df["block"] = minute.values; df = df[df.block >= pd.Timestamp("1999-01-30 12:00")]
best = df.groupby("block").median().apply(lambda r: pd.Series(dict(best_lag=r.idxmin(), med_at_best=r.min(), med_at0=r.get(0.0, np.nan))), axis=1)
print(best.round(3).to_string())

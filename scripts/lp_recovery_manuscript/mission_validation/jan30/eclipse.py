"""Independent clock check on 1999-01-30: geometric lunar-shadow crossings (SPICE, LP SPK) vs
archive ISUN transitions and native sun-pulse-estimated transitions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, cdflib, spiceypy as spice
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_day as C
K = C.MB / "spice_kernels"
for k in ("naif0012.tls", "de440s.bsp", "lp_ask_981101-990331.bsp"):
    spice.furnsh(str(K / k))
ids = spice.spkobj(str(K / "lp_ask_981101-990331.bsp")); lp = int(ids[0]); print("LP NAIF id", lp)
R = 1737.4
def shadow(times):
    et = np.array([spice.str2et(t.strftime("%Y-%m-%dT%H:%M:%S.%f")) for t in times])
    p = np.array(spice.spkpos(str(lp), et, "J2000", "NONE", "MOON")[0])
    s = np.array(spice.spkpos("SUN", et, "J2000", "NONE", "MOON")[0]); s /= np.linalg.norm(s, axis=1)[:, None]
    along = (p*s).sum(1); perp = np.linalg.norm(p - along[:, None]*s, axis=1)
    return (along < 0) & (perp < R)
def edges(t, flag):
    f = np.asarray(flag, int); i = np.flatnonzero(np.diff(f) != 0)
    return pd.DataFrame(dict(utc=t[i+1], kind=np.where(f[i+1] == 1, "enter", "exit")))
grid = pd.date_range("1999-01-30", "1999-01-31", freq="1s", tz="UTC", inclusive="left")
geo = edges(grid, shadow(grid))
ref = pd.read_csv(C.reference_file("MA990130.TAB"), sep=r"\s+", header=None, names=C.COLS); ref.utc = pd.to_datetime(ref.utc, utc=True)
ref = ref[ref.ISUN.isin([0, 1])].reset_index(drop=True)
arc = edges(ref.utc, ref.ISUN)
c = cdflib.CDF(next(C.PCAL.glob("*/lp_pcal_mag-9hz_19990130_v01.cdf")))
t = pd.DatetimeIndex(cdflib.cdfepoch.to_datetime(c.varget("Epoch"))).tz_localize("UTC"); q = c.varget("quality_flags")
o = np.argsort(t.asi8); t = t[o]; est = ((q[o] >> 18) & 1)
# smooth: estimated sun pulse for >= 30 s marks eclipse in native data
s = pd.Series(est, index=t).rolling("30s").min()
nat = edges(t, s.to_numpy() >= 1)
def match(other, name):
    rows = []
    for _, g in geo.iterrows():
        o2 = other[other.kind == g.kind]
        if o2.empty: continue
        j = (o2.utc - g.utc).abs().idxmin(); d = (o2.utc[j] - g.utc).total_seconds()
        if abs(d) < 600: rows.append(dict(geo_utc=g.utc, kind=g.kind, **{name+"_minus_geo_s": d}))
    return pd.DataFrame(rows)
m = match(arc, "archive").merge(match(nat, "native"), on=["geo_utc", "kind"], how="outer").sort_values("geo_utc")
pd.set_option("display.width", 200); print(m.round(1).to_string(index=False))

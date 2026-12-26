"""Compare native and averaged profiles in the monthly Moonbroom calibration extracts."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.signal import find_peaks

root = Path.home() / "Projects/moon"
mission = root / "lp_calibration_recovery/mission"
image = Image.open(next(root.glob("Magnetic_model_surface_Ravat_2020/*total*.tif")))
field = np.asarray(image)
dx, dy, _ = image.tag_v2[33550]
assert image.tag_v2[33922][3:5] == (-180., 90.)
grid = np.arange(-65, 65.1, .25)


def gradient(s, b):
    mag = np.linalg.norm(b, axis=1)
    return abs(np.interp(grid+5, s, mag)-np.interp(grid-5, s, mag)).max()/10


def seconds(utc, day):
    return (pd.to_datetime(utc, utc=True, format="mixed")-day).dt.total_seconds().to_numpy()


def tracks(row):
    day = pd.Timestamp(row.date, tz="UTC")
    ref = root / "lpmag_l1b_5s_avg/raw" / day.strftime("ma%y%m%d.tab")
    data = pd.read_csv(ref, sep=r"\s+", header=None, usecols=[0, 9, 10, 11])
    t = seconds(data[0], day)
    xyz = data[[9, 10, 11]].to_numpy()
    r = np.linalg.norm(xyz, axis=1)
    lat = np.degrees(np.arcsin(xyz[:, 2]/r))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    model = field[((90-lat)/dy).astype(int), ((lon+180)/dx).astype(int)]
    cols = ["Bx_SCD", "By_SCD", "Bz_SCD"]
    raw = pd.read_csv(row.path, usecols=cols+["utc", "range", "calibration_valid"]).dropna()
    raw = raw[raw.calibration_valid].sort_values("utc")
    sec = seconds(raw.utc, day)
    for i in find_peaks(model, height=50, distance=25)[0]:
        if abs(lat[i]-7.5)<=5 and abs(lon[i]+59)<=5:
            continue
        if i < 13 or i+13 >= len(t):
            continue
        sl = slice(i-13, i+14)
        if np.max(abs(np.diff(t[sl])-5)) > .2 or np.median(r[sl])-1737.4 >= 40:
            continue
        start = 5*np.floor(t[i]/5)-50
        j, k = np.searchsorted(sec, [start, start+100])
        if k-j < 880 or raw["range"].iloc[j:k].nunique()!=1:
            continue
        times = sec[j:k]
        if np.diff(times).min()<=0 or np.diff(times).max()>=.225:
            continue
        groups = ((times-start)//5).astype(int)
        if np.max(abs(np.bincount(groups, minlength=20)-45))>1:
            continue
        path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz[sl], axis=0), axis=1))]
        s = np.interp(times, t[sl], path-path[13])
        b = raw[cols].iloc[j:k].to_numpy()
        means = pd.DataFrame(np.c_[s,b]).groupby(groups).mean().to_numpy()
        if means[0,0]>-70 or means[-1,0]<70:
            continue
        yield row.date, t[i], lat[i], lon[i], model[i], gradient(s,b), gradient(means[:,0],means[:,1:])


if __name__ == "__main__":
    reductions = []
    for row in pd.read_csv(mission/"native_mag_manifest.csv").itertuples():
        if row.date.startswith("1999") and row.role in ("training","validation"):
            for result in tracks(row):
                reductions.append(100*(1-result[-1]/result[-2]))
                print(result[0], *(round(float(v), 4) for v in result[1:]))
    print(len(reductions), np.percentile(reductions, [0,25,50,75,100]))

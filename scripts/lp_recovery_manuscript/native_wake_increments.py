"""Native scalar-field increments for nightside minutes near the shadow cylinder."""
import cdflib
import numpy as np
import pandas as pd
from plot_mag_trends import DATA, RESULTS

OUT = RESULTS
windows = pd.read_csv(OUT / "variability_windows.csv.gz", parse_dates=["utc"])
selected = windows[windows.cycle.between(1,18) & (windows.x<0)
                   & windows.wake.between(0,.05) & windows.clean].copy()
selected["sector"] = np.select([abs(selected.phase-180)<=15,
                                np.minimum(selected.phase,360-selected.phase)<=15],
                               ["full","new"],default="other")
selected = selected[selected.sector!="other"].copy()
for day, rows in selected.groupby(selected.utc.dt.normalize()):
    path = next((DATA/"mag_9hz_pcal").glob(day.strftime("%Y/lp*%Y%m%d*.cdf")))
    c = cdflib.CDF(path)
    zero = cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    t = (c.varget("Epoch")-zero)/1e9
    mag = np.linalg.norm(c.varget("B_SCD").astype(float),axis=1)
    for i, utc in rows.utc.items():
        mid = (utc-day).total_seconds()
        m = (t>=mid-30)&(t<mid+30)
        v, sec = mag[m], t[m]
        for n in (3,9):
            use = abs((sec[n:]-sec[:-n])-n/9)<.025
            selected.loc[i,f"increment_{n}"] = np.median(abs(v[n:]-v[:-n])[use])
selected.to_csv(OUT/"native_wake_increments.csv",index=False)
g = selected.groupby(["cycle","sector"])
med = g[["increment_3","increment_9"]].median().where(g.size()>=5)
for col in med:
    pairs = med[col].unstack().dropna()
    print(col,len(pairs),pairs.median().to_dict(),(pairs.full<pairs.new).sum(),(pairs.full-pairs.new).median())
print(selected.sector.value_counts())

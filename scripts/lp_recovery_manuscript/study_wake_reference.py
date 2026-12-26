"""Independent wake coverage check using calibrated archived five-second means."""
from recovery_paths import PROFILE_REFERENCE
import numpy as np
import pandas as pd
from study_variability import CACHE, DATA, OUT, R

native = pd.read_csv(CACHE,parse_dates=["utc"])
cycles = native.groupby("cycle").utc.min().to_numpy(dtype="datetime64[ns]")
rows = []
for path in sorted(PROFILE_REFERENCE.glob("ma*.tab")):
    d = pd.read_csv(path,sep=r"\s+",header=None,usecols=[0,5,6,7,12,13,14])
    t = pd.to_datetime(d[0],format="mixed",errors="coerce")
    d = d[(t.dt.minute%10==0)&(d[[5,6,7]].abs()<999.999).all(axis=1)&(d[[12,13,14]].abs()<4000).all(axis=1)].copy()
    d["minute"] = t[d.index].dt.floor("min")
    d["second"] = (t[d.index]-d.minute).dt.total_seconds()
    d = d.sort_values(["minute","second"])
    d["spacing"] = d.groupby("minute").second.diff()
    d["dist"] = np.hypot(d[13],d[14])/R-1
    g = d.groupby("minute")
    stats = pd.DataFrame({"n":g.size(),"stepmin":g.spacing.min(),"stepmax":g.spacing.max(),
                          "xmax":g[12].max(),"min":g.dist.min(),"max":g.dist.max(),
                          "rms":np.sqrt(g[[5,6,7]].var(ddof=0).sum(axis=1))})
    ok = (stats.n==12)&(stats.stepmin>=4.9)&(stats.stepmax<=5.1)&(stats.xmax<0)
    for side,mask in [("inside",(stats["min"]>=-.05)&(stats["max"]<0)),
                      ("outside",(stats["min"]>=0)&(stats["max"]<.05))]:
        part=stats.loc[ok&mask,["rms"]].copy()
        part["side"]=side
        part["cycle"]=cycles.searchsorted(part.index.to_numpy(dtype="datetime64[ns]"),side="right")-1
        rows.append(part)
d=pd.concat(rows)
d=d[d.cycle.between(1,len(cycles)-2)]
s=d.groupby(["cycle","side"]).rms.agg(["size","median"]).unstack()
s.to_csv(OUT/"wake_reference_by_lunation.csv")
paired=s["median"].where(s["size"]>=5).dropna()
print(s["size"].sum(),len(paired),paired.median(),(paired.inside-paired.outside).median(),(paired.inside>paired.outside).sum())

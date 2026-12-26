"""LP survey. Run from the repository with the amitis-tools Python environment."""
from recovery_paths import PROFILE_REFERENCE
import sys
import cdflib
import numpy as np
import pandas as pd
import spiceypy as spice
from scipy.stats import binomtest
from plot_mag_trends import DATA, MOONBROOM as MB, RESULTS, save, plt

sys.path.insert(0,str(MB/"src"))
from moonbroom.magnetotail import shue_tail_radius
R = 1737.4
RE = 6371.
OUT = RESULTS
CACHE = OUT / "variability_windows.csv.gz"


def survey():
    for k in ["naif0012.tls","de440s.bsp"]:
        spice.furnsh(str(MB/"spice_kernels"/k))
    tables = []
    for path in sorted((DATA/"mag_9hz_pcal").glob("*/lp*.cdf")):
        day = pd.Timestamp(path.stem.split("_")[-2])
        tab = PROFILE_REFERENCE/day.strftime("ma%y%m%d.tab")
        if not tab.exists():
            continue
        ref = pd.read_csv(tab,sep=r"\s+",header=None,usecols=[0,12,13,14])
        ref.columns = ["utc","x","y","z"]
        ref.utc = pd.to_datetime(ref.utc,format="mixed",errors="coerce")
        ref = ref.dropna().sort_values("utc")
        centers = day + pd.to_timedelta(np.arange(144)*600+30,unit="s")
        coords = pd.merge_asof(pd.DataFrame({"utc":centers}),ref,on="utc",direction="nearest",tolerance=pd.Timedelta(seconds=3))
        c = cdflib.CDF(path)
        t = c.varget("Epoch")
        zero = cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
        if np.any(np.diff(t)<0):
            order = np.argsort(t)
            t = t[order]
        else:
            order = slice(None)
        b, flags, valid, gain, model = [c.varget(k)[order] for k in ("B_SCD","quality_flags","calibration_valid","range","model_index")]
        starts = zero + np.arange(144,dtype=np.int64)*600_000_000_000
        rms = np.full(144,np.nan)
        clean = np.zeros(144,bool)
        for i,(l,h) in enumerate(zip(t.searchsorted(starts),t.searchsorted(starts+60_000_000_000))):
            sl = slice(l,h)
            if not (536<=h-l<=544 and valid[sl].all() and np.ptp(gain[sl])==0 and np.ptp(model[sl])==0):
                continue
            dt = np.diff(t[sl])
            mask = flags[sl]
            if dt.min()<=0 or dt.max()>250_000_000 or np.any(mask & ((1<<23)-1)):
                continue
            rms[i] = np.sqrt(b[sl].var(axis=0,dtype=float).sum())
            clean[i] = not np.any(mask)
        coords["rms"] = rms
        coords["clean"] = clean
        coords = coords.dropna()
        coords = coords[(coords[["x","y","z"]].abs()<4000).all(axis=1)].copy()
        if coords.empty:
            continue
        et = np.array([spice.str2et(str(u)) for u in coords.utc])
        moon,sun = [np.asarray(spice.spkpos(body,et,"ECLIPJ2000","NONE","EARTH")[0]) for body in ("MOON","SUN")]
        coords["phase"] = np.degrees(np.arctan2(moon[:,1],moon[:,0])-np.arctan2(sun[:,1],sun[:,0]))%360
        ex = sun/np.linalg.norm(sun,axis=1)[:,None]
        ey = np.cross([0,0,1],ex)
        ey /= np.linalg.norm(ey,axis=1)[:,None]
        ez = np.cross(ex,ey)
        # Reconstruct the Moon-centered SSE basis for the spacecraft displacement.
        sx = sun-moon
        sx /= np.linalg.norm(sx,axis=1)[:,None]
        sy = np.cross([0,0,1],sx)
        sy /= np.linalg.norm(sy,axis=1)[:,None]
        position = moon + sx*coords.x.to_numpy()[:,None]+sy*coords.y.to_numpy()[:,None]+np.cross(sx,sy)*coords.z.to_numpy()[:,None]
        for name,axis in zip(["X","Y","Z"],[ex,ey,ez]):
            coords[name] = (position*axis).sum(axis=1)/RE
        tables.append(coords)
    data = pd.concat(tables,ignore_index=True)
    data["cycle"] = np.r_[0,np.cumsum(np.diff(data.phase)<-180)]
    data["wake"] = np.hypot(data.y,data.z)/R-1
    data["alt"] = np.linalg.norm(data[["x","y","z"]],axis=1)-R
    wind = []
    for path in sorted((MB/"data/omni_hro_1min").glob("*.asc")):
        a = pd.read_csv(path,sep=r"\s+",header=None,usecols=[0,1,2,3,18,27])
        a.index = pd.Timestamp(int(a[0].iat[0]),1,1)+pd.to_timedelta(a[1]-1,unit="D")+pd.to_timedelta(a[2]*60+a[3],unit="min")
        wind.append(a[[18,27]])
    sw = pd.concat(wind).reindex(data.utc.dt.floor("min"))
    bz,p = sw[18].to_numpy(copy=True),sw[27].to_numpy(copy=True)
    p[(p>=99.99)|(p<=0)] = np.nan
    bz[np.abs(bz)>=9999] = np.nan
    rho = np.hypot(data.Y,data.Z)
    data["mp"] = rho-shue_tail_radius(data.X,p,bz)
    dx = data.X-3
    data["bs"] = (rho-np.sqrt((23.3-1.16*dx)**2-dx**2)).where(data.X<0)
    data.to_csv(CACHE,index=False)


def analyze():
    d = pd.read_csv(CACHE,parse_dates=["utc"])
    # Omit partial first and last cycles for all recurrence statistics.
    full = d[d.cycle.between(1,d.cycle.max()-1)]
    fig,axes = plt.subplots(2,2,figsize=(8,6),layout="constrained")
    rows = []
    for ax,(key,bins,label) in zip(axes.flat,[
            ("phase",np.arange(0,361,15),"Lunar phase (degrees from new Moon)"),
            ("wake",np.arange(-.30,.151,.025),"Distance from cylindrical wake edge ($R_M$)"),
            ("mp",np.arange(-20,21,2),"Distance from Shue magnetopause ($R_E$)"),
            ("bs",np.arange(-20,21,2),"Distance from mean bow shock ($R_E$)")]):
        sub = full[full.x<0] if key=="wake" else full
        if key in ("mp","bs"):
            sub = sub[sub.x>0]
        bins = np.round(bins,4)
        g = sub.groupby(["cycle",pd.cut(sub[key],bins)],observed=True).rms.agg(["size","median"])
        mat = g["median"].where(g["size"]>=5).unstack().reindex(columns=pd.IntervalIndex.from_breaks(bins))
        centers=(bins[1:]+bins[:-1])/2
        ok = mat.count()>=5
        ax.plot(centers,np.where(ok,mat.median(),np.nan),color="#146293",marker=".",ms=4)
        ax.fill_between(centers,mat.quantile(.25).where(ok),mat.quantile(.75).where(ok),alpha=.2)
        ax.set(xlabel=label,ylabel="60 s vector RMS (nT)")
        if key!="phase":
            ax.axvline(0,color=".4",ls=":",lw=.8)
        screens = {"primary": sub, "strict_clock": sub[sub.clean]}
        if key=="phase":
            screens.update(lunar_dayside=sub[sub.x>0], low_alt=sub[sub.alt<50],high_alt=sub[sub.alt>=80])
        if key in ("mp", "bs"):
            screens.update(dawn=sub[sub.Y<0], dusk=sub[sub.Y>=0])
        if key=="wake":
            screens.update(sunward_of_earth=sub[sub.X>0], low_alt=sub[sub.alt<50],
                           high_alt=sub[sub.alt>=80])
        if key in ("mp", "bs"):
            for shift in (-4, 4):
                screens[f"edge_shift_{shift:+}RE"] = sub.assign(**{key:sub[key]-shift})
        for mode,group in screens.items():
            if key=="phase":
                a = group[group.phase.between(165,195)]
                b = group[(group.phase<15)|(group.phase>=345)]
            else:
                w = .05 if key=="wake" else 4
                a = group[(group[key]>=-w)&(group[key]<0)]
                b = group[(group[key]>=0)&(group[key]<w)]
            def med(part):
                z = part.groupby("cycle").rms.agg(["size","median"])
                return z.loc[z["size"]>=5,"median"]
            paired = pd.concat([med(a),med(b)],axis=1,keys=["a","b"]).dropna()
            delta = paired.a-paired.b
            n = len(delta)
            pos = int((delta>0).sum())
            rows.append([key,mode,n,pos,paired.a.median(),paired.b.median(),delta.median(),binomtest(pos,n).pvalue if n else np.nan])
    save(fig,"variability_position_phase")
    # Show the sampled spatial support in addition to the one-dimensional contrasts.
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
    full = full.copy()
    full["sza"] = np.degrees(np.arccos(full.x/(full.alt+R)))
    for ax, frame, x, y, xb, yb, xl, yl in [
            (axes[0], full, "phase", "sza", np.arange(0,361,15), np.arange(0,181,15),
             "Lunar phase (degrees from new Moon)", "Solar zenith angle (deg)"),
            (axes[1], full[full.x>0], "X", "Y", np.arange(-70,71,5), np.arange(-70,71,5),
             "Geocentric solar-ecliptic X ($R_E$)", "Geocentric solar-ecliptic Y ($R_E$)")]:
        series = frame.groupby(["cycle", pd.cut(frame[x], xb), pd.cut(frame[y],yb)],
                               observed=True).rms.agg(["size","median"])
        cells = series["median"].where(series["size"]>=5).groupby(level=[1,2],observed=True).agg(["count","median"])
        grid = cells["median"].where(cells["count"]>=5).unstack().reindex(
            index=pd.IntervalIndex.from_breaks(xb), columns=pd.IntervalIndex.from_breaks(yb))
        mesh = ax.pcolormesh(xb, yb, grid.T, cmap="viridis", rasterized=True)
        fig.colorbar(mesh, ax=ax, label="Median vector RMS (nT)")
        ax.set(xlabel=xl,ylabel=yl)
    axes[1].set_aspect("equal")
    save(fig,"variability_spatial_maps")
    stats = pd.DataFrame(rows,columns="contrast screen cycles positive inside outside paired_difference sign_p".split())
    stats.to_csv(OUT/"variability_recurrence.csv",index=False)
    print(len(d),d.utc.dt.date.nunique(),d.cycle.max(),stats.to_string(index=False),flush=True)


if __name__=="__main__":
    if not CACHE.exists():
        survey()
    analyze()

"""Geometry-selected Reiner Gamma repeat passes. Run with the amitis-tools environment."""
import cdflib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from plot_mag_trends import plt
from recovery_paths import DATA, RESULTS, FIGURES, PROFILE_REFERENCE as REF

OUT = RESULTS
GRID = np.arange(-65,65.01,.25)
R = 1737.4
LAT, LON = 7.5, -59.


def geometry():
    for path in sorted(REF.glob("ma99*.tab")):
        d = pd.read_csv(path,sep=r"\s+",header=None,usecols=[0,9,10,11])
        pos = d[[9,10,11]].to_numpy()
        radius = np.linalg.norm(pos,axis=1)
        lat = np.degrees(np.arcsin(pos[:,2]/radius))
        lon = np.degrees(np.arctan2(pos[:,1],pos[:,0]))
        ix = np.flatnonzero((abs(lat-LAT)<4.5)&(abs(lon-LON)<2.5)&(radius-R<50))
        for group in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1):
            if len(group)<20 or lat[group].min()>LAT-3.5 or lat[group].max()<LAT+3.5:
                continue
            center = group[np.argmin(abs(lat[group]-LAT))]
            if abs(lon[center]-LON)>1 or np.median(radius[group])-R>=40:
                continue
            day = pd.Timestamp(d[0].iat[center]).normalize()
            t = (pd.to_datetime(d[0].iloc[group],format="mixed")-day).dt.total_seconds().to_numpy()
            if np.any(np.diff(t)>5.2) or np.any(np.diff(t)<=0):
                continue
            track = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos[group],axis=0),axis=1))]
            sign = np.sign(lat[group[-1]]-lat[group[0]])
            cross = np.interp(LAT,lat[group][::int(sign)],track[::int(sign)])
            yield day,t,sign*(track-cross),lon[center],np.median(radius[group])-R


def profile(day,t,s):
    c = cdflib.CDF(next((DATA/"mag_9hz_pcal").glob(day.strftime("%Y/lp*%Y%m%d*.cdf"))))
    epoch = c.varget("Epoch")
    zero = cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    sec = (epoch-zero)/1e9
    idx = np.flatnonzero((sec>=t[0])&(sec<=t[-1]))
    if len(idx)<2 or np.any(np.diff(idx)!=1):
        return
    sec = sec[idx]
    def get(key):
        return c.varget(key,startrec=int(idx[0]),endrec=int(idx[-1]))
    b,phase,valid,flags,gain,model = map(get,["B_SCD","spin_phase","calibration_valid","quality_flags","range","model_index"])
    dist = np.interp(sec,t,s)
    # Keep whole UTC-aligned bins, including a margin for the common gradient baseline.
    bins = np.floor(sec/5).astype(int)
    chunks = []
    for k in np.unique(bins):
        m = bins==k
        if abs(dist[m].mean())>96:
            continue
        if not (44<=m.sum()<=46 and valid[m].all() and np.all(flags[m]==0)
                and np.diff(sec[m]).min()>0 and np.diff(sec[m]).max()<.225):
            return
        chunks.append(np.flatnonzero(m))
    if len(chunks)<20:
        return
    keep=np.concatenate(chunks)
    if np.ptp(gain[keep]) or np.ptp(model[keep]) or np.diff(sec[keep]).max()>.225:
        return
    five_s=np.array([dist[m].mean() for m in chunks])
    five_b=np.array([np.linalg.norm(b[m].mean(axis=0,dtype=float)) for m in chunks])
    if five_s.min()>-85 or five_s.max()<85:
        return
    order=np.argsort(dist[keep])
    i=keep[order]
    j=np.argsort(five_s)
    return dist[i],np.linalg.norm(b[i],axis=1),phase[i],five_s[j],five_b[j],np.median(abs(np.diff(five_s))),b[i]


def measure(x,y,anchor=None):
    grid=np.arange(-85,85.01,.25)
    curve=np.interp(grid,x,y)
    # Identify the central maximum by prominence in a fixed geographic search interval.
    peaks,props=find_peaks(curve,prominence=0)
    eligible=np.flatnonzero(abs(grid[peaks]-(0 if anchor is None else anchor))< (45 if anchor is None else 10))
    if not len(eligible):
        return np.nan,np.nan
    i=eligible[np.argmax(props["prominences"][eligible])]
    width=peak_widths(curve,[peaks[i]],rel_height=.5)[0][0]*.25
    return grid[peaks[i]],width


def gradient(x, y):
    """Absolute centered difference of field magnitude over 10 km, in nT/km."""
    return abs(np.interp(GRID+5,x,y)-np.interp(GRID-5,x,y))/10


def plot_pass(axes, utc, lon, alt, x, y, u, v, g, h, field_limit=70):
    left, right = axes
    hemisphere = "W" if lon < 0 else "E"
    left.set_title(f"{utc:%d %b %Y %H:%M} UTC, {abs(lon):.1f}° {hemisphere}, {alt:.0f} km altitude",
                   loc="left", fontsize=9)
    left.plot(x,y,color="#1b638e",lw=.9,label="9 Hz")
    left.plot(u,v,"o-",color="#be5429",lw=1.35,ms=3,label="5 s vector mean")
    left.set_ylabel("|B| (nT)")
    left.set_xlim(-field_limit,field_limit)
    right.plot(GRID,g,color="#1b638e",lw=1)
    right.plot(GRID,h,color="#be5429",lw=1.4)
    reduction = 100*(1-h.max()/g.max())
    right.set_title(f"Peak gradient  {g.max():.3f} to {h.max():.3f} nT/km  ({reduction:.1f}% lower)",
                    loc="left", fontsize=9)
    right.set_xlim(-70,70)
    right.set_ylim(bottom=0)
    right.set_ylabel("Gradient (nT/km)")
    for ax in axes:
        ax.axvline(0,color=".55",lw=.8,ls=":")
        ax.grid(axis="y",color=".91",lw=.5)


def finish_profiles(fig, axes):
    for column in axes.T:
        fig.align_ylabels(column)
        column[-1].set_xlabel("Along-track distance (km)")
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5,.004), ncol=2, frameon=True, fancybox=True,
               fontsize=10, framealpha=1, edgecolor=".72")


def run():
    rows=[]
    profiles=[]
    for day,t,s,lon,alt in geometry():
        row=dict(utc=day+pd.Timedelta(seconds=float(np.interp(0,np.sort(s),t[np.argsort(s)]))),lon=lon,alt_km=alt,accepted=False)
        rows.append(row)
        p=profile(day,t,s)
        if p is None:
            continue
        x,y,phase,u,v,spacing,vectors=p
        g,h=gradient(x,y),gradient(u,v)
        pos,width5=measure(u,v)
        pos9,width9=measure(x,y,pos)
        row.update(accepted=True,spacing_km=spacing,gradient9=g.max(),gradient5=h.max(),gradient_location_km=GRID[g.argmax()],
                   peak9_km=pos9,peak5_km=pos,width9_km=width9,width5_km=width5,
                   peak_phase_deg=phase[np.argmin(abs(x-pos9))] if np.isfinite(pos9) else np.nan)
        # Shift the grouping origin through a five-second bin using the same good samples.
        # At stable cadence, 9 records approximate one second.
        slopes=[]
        for offset in (0,9,18,27,36):
            n=(len(x)-offset)//45*45
            # Reconstructing shifted vector averages requires retaining the original vectors.
            shifted_x=x[offset:offset+n].reshape(-1,45).mean(axis=1)
            shifted_b=np.linalg.norm(vectors[offset:offset+n].reshape(-1,45,3).mean(axis=1),axis=1)
            slopes.append(gradient(shifted_x,shifted_b).max())
        row["shifted_gradient_min"]=min(slopes)
        row["shifted_gradient_max"]=max(slopes)
        row["gradient_phase_deg"]=phase[np.argmin(abs(x-GRID[g.argmax()]))]
        profiles.append((row,p,g,h))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"reiner_repeat_pass.csv",index=False)
    print(df.to_string(index=False),flush=True)
    if not profiles:
        return
    height = 1.84*len(profiles)+.95
    fig,axes = plt.subplots(len(profiles),2,figsize=(10,height),sharex="col",squeeze=False)
    fig.subplots_adjust(left=.085,right=.98,top=1-.32/height,bottom=.97/height,hspace=.46,wspace=.22)
    for pair,(row,(x,y,_,u,v,_,_),g,h) in zip(axes,profiles):
        plot_pass(pair,row["utc"],row["lon"],row["alt_km"],x,y,u,v,g,h,field_limit=105)
    finish_profiles(fig,axes)
    for ext in ("pdf","png"):
        fig.savefig(FIGURES/f"reiner_repeat_pass.{ext}",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    run()

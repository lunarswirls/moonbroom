"""Run with Moonbroom scripts/lp_recovery_manuscript on PYTHONPATH and T9 mounted."""
from recovery_paths import ROOT
import numpy as np
import pandas as pd
from reiner_repeat_pass import REF, DATA, cdflib, plt

SITES = {"Gerasimovich": (-23.1, -123.7), "SPA": (-52.1, -179.3)}
GRID = np.arange(-25, 25.01, .25)


def geometry(sites=SITES, corrected=None):
    """Reiner Gamma geometry screen, with wrapped longitude at the antimeridian."""
    for path in sorted(REF.glob("ma99*.tab")):
        if corrected and path.name=="ma990130.tab":
            path = corrected
        d = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0, 9, 10, 11])
        pos = d[[9, 10, 11]].to_numpy()
        radius = np.linalg.norm(pos, axis=1)
        lat = np.degrees(np.arcsin(pos[:, 2]/radius))
        lon = np.degrees(np.arctan2(pos[:, 1], pos[:, 0]))
        for site, (y, x) in sites.items():
            dl = (lon-x+180)%360-180
            ix = np.flatnonzero((abs(lat-y)<4.5) & (abs(dl)<2.5) & (radius-1737.4<50))
            for group in np.split(ix, np.flatnonzero(np.diff(ix)>1)+1):
                if len(group)<20 or lat[group].min()>y-3.5 or lat[group].max()<y+3.5:
                    continue
                center = group[np.argmin(abs(lat[group]-y))]
                alt = np.median(radius[group])-1737.4
                if abs(dl[center])>1 or alt>=40:
                    continue
                day = pd.Timestamp(d[0].iat[center]).normalize()
                t = (pd.to_datetime(d[0].iloc[group], format="mixed")-day).dt.total_seconds().to_numpy()
                if np.any(np.diff(t)>5.2) or np.any(np.diff(t)<=0):
                    continue
                track = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos[group],axis=0),axis=1))]
                sign = int(np.sign(lat[group[-1]]-lat[group[0]]))
                cross = np.interp(y,lat[group][::sign],track[::sign])
                utc = day+pd.Timedelta(seconds=np.interp(cross,track,t))
                delta = np.interp(cross,track,dl[group])
                yield site, day, t, sign*(track-cross), utc, delta, alt


def gradient(x, b):
    assert x.min()<=-30 and x.max()>=30 and (np.diff(x)>0).all()
    return abs(np.interp(GRID+5,x,b)-np.interp(GRID-5,x,b))/10


def profile(day,t,s):
    """Use only the consecutive clean bins needed to bracket both outer differences."""
    c = cdflib.CDF(next((DATA/"mag_9hz_pcal").glob(day.strftime("%Y/lp*%Y%m%d*.cdf"))))
    midnight = cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    sec = (c.varget("Epoch")-midnight)/1e9
    idx = np.flatnonzero((sec>=t[0]) & (sec<=t[-1]))
    if len(idx)<2 or np.any(np.diff(idx)!=1):
        return
    sec = sec[idx]
    def get(key):
        return c.varget(key,startrec=int(idx[0]),endrec=int(idx[-1]))
    b,valid,flags,gain,model = map(get,["B_SCD","calibration_valid","quality_flags","range","model_index"])
    dist = np.interp(sec,t,s)
    bins = np.floor(sec/5).astype(int)
    chunks = [np.flatnonzero(bins==k) for k in np.unique(bins)]
    chunks.sort(key=lambda m: dist[m].mean())
    u = np.array([dist[m].mean() for m in chunks])
    lo = u.searchsorted(-30,side="right")-1
    hi = u.searchsorted(30)
    if lo<0 or hi>=len(u):
        return
    chunks = chunks[lo:hi+1]
    if any(not 44<=len(m)<=46 for m in chunks):
        return
    keep = np.sort(np.concatenate(chunks))
    if (not valid[keep].all() or flags[keep].any() or np.ptp(gain[keep])
            or np.ptp(model[keep]) or np.diff(sec[keep]).min()<=0
            or np.diff(sec[keep]).max()>=.225 or not np.isfinite(b[keep]).all()):
        return
    v = np.array([np.linalg.norm(b[m].mean(axis=0,dtype=float)) for m in chunks])
    order = keep[np.argsort(dist[keep])]
    return dist[order],np.linalg.norm(b[order].astype(float),axis=1),u[lo:hi+1],v


def collect():
    results = {site: [] for site in SITES}
    for site, day, t, s, utc, delta, alt in geometry():
        data = profile(day,t,s)
        print(site, utc, delta, alt, data is not None, flush=True)
        if data is None:
            continue
        x,y,u,v = data
        g,h = gradient(x,y),gradient(u,v)
        print(g.max(),h.max(),100*(1-h.max()/g.max()),flush=True)
        results[site].append((abs(delta),utc,alt,delta,x,y,u,v,g,h))
    return results


def plot(results):
    ger = min(results["Gerasimovich"], key=lambda row: row[0])
    spa = min(results["SPA"], key=lambda row: abs(row[2]-ger[2]))
    fig, axes = plt.subplots(2,2,figsize=(7.1,4.2),sharex=True)
    fig.subplots_adjust(left=.101,right=.985,top=.81,bottom=.115,wspace=.20,hspace=.26)
    for j,(site,row) in enumerate(zip(SITES,(ger,spa))):
        _,utc,alt,delta,x,y,u,v,g,h = row
        lat,lon = SITES[site]
        top, bottom = axes[:,j]
        name = "South Pole–Aitken" if j else site
        print(name,utc,lon+delta,alt,g.max(),h.max(),100*(1-h.max()/g.max()))
        top.set_title(f"({chr(97+j)}) {name}   |   {alt:.1f} km",loc="left",pad=16,weight="bold")
        top.text(0,1.035,f"{utc:%d %b %Y, %H:%M} UTC   ·   {abs(lat):.1f}°S, {abs(lon+delta):.1f}°W",
                 transform=top.transAxes,fontsize=8)
        top.plot(x,y,color="#1b638e",lw=1,label="9 Hz")
        top.plot(u,v,"o-",color="#be5429",lw=1.2,ms=3,label="5 s vector mean")
        top.set_xlim(-30,30)
        top.set_xticks(np.arange(-30,31,10))
        bottom.set_title(f"({chr(99+j)}) Peak gradient reduced by {100*(1-h.max()/g.max()):.1f}%",loc="left")
        bottom.plot(GRID,g,color="#1b638e",lw=1)
        bottom.plot(GRID,h,color="#be5429",lw=1.3)
        bottom.set_xlim(-30,30)
        bottom.set_ylim(0,np.ceil(max(ger[-2].max(),spa[-2].max())*10)/10)
        bottom.set_yticks(np.arange(0,bottom.get_ylim()[1]+.01,.1))
        bottom.set_xlabel("Along-track distance (km)")
        for ax in (top,bottom):
            ax.axvline(0,color=".55",ls=":",lw=.75,zorder=0)
            ax.grid(axis="y",color=".91",lw=.5)
            ax.tick_params(labelsize=8)
    axes[0,0].set_ylabel(r"$|\mathbf{B}|$ (nT)")
    axes[1,0].set_ylabel("Absolute gradient (nT/km)")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False)
    for ext in ("pdf","png"):
        fig.savefig(ROOT/"figures"/f"site_gradients.{ext}",dpi=350)
    plt.close(fig)


if __name__ == "__main__":
    plot(collect())

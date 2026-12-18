"""Count returning rotations in complete UTC-aligned five-second intervals."""
from collections import Counter
import cdflib
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from plot_mag_trends import DATA, OUT, RESULTS, plt, save

records = Counter()
phase_hist = np.zeros((2,12),int)
density = np.zeros((90,90),int)
repeat = []
example = None


def angle(a,b):
    return np.degrees(np.arccos(np.clip(np.einsum("...i,...i->...",a,b),-1,1)))


def scan(path):
    global example
    date = path.stem.split("_")[-2]
    c = cdflib.CDF(path)
    zero = cdflib.cdfepoch.compute_tt2000([int(date[:4]),int(date[4:6]),int(date[6:]),0,0,0,0,0,0])
    t = c.varget("Epoch")-zero
    order = np.argsort(t,kind="stable") if (np.diff(t)<0).any() else slice(None)
    t=t[order]
    if not len(t):
        return
    b,q,valid,gain,model,phase,period = [c.varget(k)[order] for k in
        ("B_SCD","quality_flags","calibration_valid","range","model_index","spin_phase","spin_period")]
    starts=np.r_[0,np.flatnonzero(np.diff(t//5_000_000_000))+1,len(t)]
    starts=starts[:-1][np.diff(starts)==45]
    for base in np.array_split(starts,max(1,len(starts)//1500)):
        ix=base[:,None]+np.arange(45)
        dt=np.diff(t[ix],axis=1)
        good=(valid[ix]==1).all(1)&(q[ix]==0).all(1)&(np.ptp(gain[ix],axis=1)==0)&(np.ptp(model[ix],axis=1)==0)
        good &= ((dt>=85_000_000)&(dt<=140_000_000)).all(1)
        good &= (np.abs(t[ix[:,9:]]-t[ix[:,:-9]]-1_000_000_000)<=25_000_000).all(1)
        ix=ix[good]
        if not len(ix):
            continue
        vec=b[ix].astype(float)
        mag=np.linalg.norm(vec,axis=2)
        good=np.isfinite(mag).all(1)&(mag.min(1)>0)
        ix,vec,mag=ix[good],vec[good],mag[good]
        if not len(ix):
            continue
        u=vec/mag[:,:,None]
        angles=angle(u[:,9:],u[:,:-9])
        k=angles.argmax(1)
        peak=angles.max(1)
        net=angle(u[:,0],u[:,-1])
        mid=np.median(mag,axis=1)
        stable=np.ptp(mag,axis=1)<=.1*mid
        candidate=stable&(peak>=30)&(net<=10)
        field=np.digitize(mid,[5,10,20])
        g=gain[ix[:,0]]
        for key,n in zip(*np.unique(np.stack([g,field,stable,candidate],axis=1),axis=0,return_counts=True)):
            records[(date,*key)]+=int(n)
        primary=stable&(mid>=5)
        density[:]+=np.histogram2d(peak[primary],net[primary],bins=90,range=((0,180),(0,180)))[0].astype(int)
        idx=ix[np.arange(len(ix)),k]
        for j,mask in enumerate([primary, candidate&(mid>=5)]):
            phase_hist[j]+=np.histogram(phase[idx[mask]]%360,np.linspace(0,360,13))[0]
        if example is None and (candidate&(mid>=5)).any():
            a=np.flatnonzero(candidate&(mid>=5))[0]
            example=(date,t[ix[a]]/1e9,vec[a],peak[a],net[a])
        # Compare same-lag direction changes one measured spin and half a spin later.
        for i in np.flatnonzero(candidate&(mid>=5)):
            a=idx[i]
            p=float(period[a])
            if not 3<p<8:
                continue
            shifts=np.rint(np.array([.5,1])*p*9).astype(int)
            last=a+shifts[-1]+9
            if last>=len(t):
                continue
            s=slice(a,last+1)
            if np.any(q[s]) or not valid[s].all() or np.ptp(gain[s]) or np.ptp(model[s]):
                continue
            offsets=np.r_[shifts,shifts+9]
            if np.max(abs((t[a+offsets]-t[a])/1e9-np.r_[p*np.array([.5,1]),p*np.array([.5,1])+1]))>.09:
                continue
            v=b[a+offsets].astype(float)
            norm=np.linalg.norm(v,axis=1)
            if norm.min()<=0:
                continue
            v/=norm[:,None]
            repeat.append(angle(v[:2],v[2:]))


def plot_census():
    date,t,v,peak,net=example
    fig=plt.figure(figsize=(8,5.2),layout="constrained")
    grid=fig.add_gridspec(2,2,width_ratios=[1.05,1])
    ax=fig.add_subplot(grid[:,0])
    bx=fig.add_subplot(grid[0,1])
    trajectory=fig.add_subplot(grid[1,1])
    unit=v/np.linalg.norm(v,axis=1)[:,None]
    # Project onto the plane tangent to the initial direction.
    e1=unit[np.argmin(unit@unit[0])]
    e1=e1-unit[0]*np.dot(e1,unit[0])
    e1/=np.linalg.norm(e1)
    e2=np.cross(unit[0],e1)
    trajectory.plot(unit@e1,unit@e2,color=".6",lw=.8)
    dots=trajectory.scatter(unit@e1,unit@e2,c=t-t[0],s=9,cmap="plasma")
    trajectory.set_aspect("equal",adjustable="datalim")
    trajectory.set(xlabel="Transverse direction 1",ylabel="Transverse direction 2")
    fig.colorbar(dots,ax=trajectory,label="Elapsed time (s)")
    mesh=ax.pcolormesh(np.arange(0,182,2),np.arange(0,182,2),np.ma.masked_equal(density.T,0),norm=LogNorm(),cmap="viridis",rasterized=True)
    fig.colorbar(mesh,ax=ax,label="Five-second windows")
    ax.plot([30,30,180],[0,10,10],color="firebrick",lw=1)
    ax.set(xlabel="Largest 1 s rotation (deg)",ylabel="First-to-last rotation (deg)")
    for i,k in enumerate("XYZ"):
        bx.plot(t-t[0],v[:,i],label=k)
    bx.plot(t-t[0],np.linalg.norm(v,axis=1),"k:",label="|B|")
    bx.set(xlabel="Elapsed time (s)",ylabel="SCD field (nT)",title=str(pd.Timestamp(date)+pd.Timedelta(seconds=float(t[0])))[:19]+" UTC")
    bx.legend(ncol=2,fontsize=8)
    save(fig,"native_returning_rotations")


if __name__=="__main__":
    for path in sorted((DATA/"mag_9hz_pcal").glob("*/lp*.cdf")):
        scan(path)
    df=pd.DataFrame([(*k,n) for k,n in records.items()],
        columns=["date","gain","field_bin","stable","candidate","windows"])
    df.to_csv(RESULTS/"rotation_census_daily.csv",index=False)
    print(df.groupby(["gain","field_bin","candidate"]).windows.sum().to_string())
    print("phase",phase_hist,"recurrence",len(repeat),(np.asarray(repeat)>=30).sum(axis=0),"example",example[0],example[1][0],flush=True)
    np.savez_compressed(RESULTS/"rotation_census_diagnostics.npz",density=density,
                        phase_hist=phase_hist,repeat=np.array(repeat),date=example[0],
                        t=example[1],v=example[2],peak=example[3],net=example[4])
    plot_census()

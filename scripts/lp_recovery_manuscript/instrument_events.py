"""LP MAG instrument diagnostics. See instrument_events.md for inputs and run commands."""
from recovery_paths import ROOT, BUNDLE, REFERENCE as REF
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import cdflib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

CACHE = ROOT/"build"/"instrument_cache"
EST = 1 << 18
SWITCH = (1 << 12) | (1 << 16)
norm = lambda x: np.linalg.norm(x, axis=-1)


def edges(day):
    """Cylindrical shadow boundary corroborated by the archive flag."""
    path = REF/f"ma{day[2:]}.tab"
    if day == "19990130":
        path = BUNDLE/"calibration/reference/lp_pcal_mag-5s-ref-corrected_19990130_v01.tab"
    if not path.exists():
        return []
    ref = pd.read_csv(path, sep=r"\s+", header=None, usecols=[0,12,13,14,15])
    sec = (pd.to_datetime(ref[0],format='mixed',utc=True) - pd.Timestamp(day,tz='UTC')).dt.total_seconds().to_numpy()
    x,y,z,flag = ref[[12,13,14,15]].to_numpy().T
    dist = np.hypot(y,z)-1737.4
    near = (x<0)&(abs(norm(np.c_[x,y,z])-1800)<250)
    ok = (np.diff(sec)>0)&(np.diff(sec)<5.3)
    result = []
    for direction in [1,-1]:
        a = np.where(ok & (np.diff(flag)==direction) & (flag[1:]<=1)&(flag[:-1]<=1)&(flag[1:]>=0)&(flag[:-1]>=0))[0]
        if not len(a):
            continue
        ft = (sec[a]+sec[a+1])/2
        for i in np.where(ok & near[:-1]&near[1:] & (np.diff((dist<0).astype(int))==direction))[0]:
            t = sec[i]-dist[i]*(sec[i+1]-sec[i])/(dist[i+1]-dist[i])
            dt = ft[np.argmin(abs(ft-t))]-t
            if abs(dt)<=30:
                result.append((t,direction,dt))
    return result


def clean_centers(bad,left,right):
    cs = np.r_[0,np.cumsum(bad,dtype=np.int32)]
    return np.flatnonzero(cs[left+right+1:]==cs[:-left-right-1])+left


def process(path):
    day=path.stem.split('_')[-2]
    models=cdflib.CDF(BUNDLE/"calibration/lp_pcal_mag-models_v01.cdf")
    coef=models.varget("effective_parameters")
    c=cdflib.CDF(path)
    zero=cdflib.cdfepoch.compute_tt2000([int(day[:4]),int(day[4:6]),int(day[6:]),0,0,0,0,0,0])
    t=(c.varget("Epoch")-zero)*1e-9
    r,q,v,m,p,b,x,o,idx=[c.varget(k) for k in ("range","quality_flags","calibration_valid","model_index","spin_phase","B_SCD","counts_signed","spin_offset_counts","source_sample_index")]
    dt=np.diff(t)
    gap=np.r_[True,(dt<.085)|(dt>.14)]
    flip=np.r_[False,r[1:]!=r[:-1]]
    bad=(v!=1)|((q & np.uint32(~EST & 0xffffffff))!=0)|(m<0)|(r<1)|(r>2)
    est=(q&EST)!=0
    phase=np.deg2rad(p.astype(float))
    def reconstruct(k):
        a,h,g,ox,oy,oz=coef[m[k]].T
        u=(x[k,0].astype(float)-o[k,0])+1j*(x[k,1].astype(float)-o[k,1])
        xy=((a+1j*h)*u+ox+1j*oy)*np.exp(1j*phase[k])
        return np.stack((xy.real,xy.imag,g*x[k,2]+oz),axis=-1)
    # Require five continuous seconds on each side. The sole masked point
    # must carry exactly the range-change and decoder-invalid flags.
    switch=flip&(q==SWITCH)&(v==0)&(idx==0)&(m>=0)&(r>=1)&(r<=2)
    candidate=clean_centers((bad&~switch)|gap|est,45,45)
    j=candidate[switch[candidate]]
    j=j[(m[j]==m[j+1])&(m[j]==m[j+45])&(m[j-1]==m[j-45])&(r[j-1]+r[j]==3)&(abs(o[j]).max(axis=1)<1e5)]
    if j.size:
        jj=j[:,None]+np.arange(-45,46)
        j=j[(flip[jj].sum(1)==1)&(m[jj[:,:45]]==m[j-1,None]).all(1)&(m[jj[:,45:]]==m[j,None]).all(1)]
    control=clean_centers(bad|gap|est|flip|np.r_[False,m[1:]!=m[:-1]],45,45)
    control=control[idx[control]==0]
    def features(k):
        # Match on post-event conditions, excluding the first second.
        z=b[k[:,None]+np.arange(10,45)].astype(float)
        amp=norm(z.mean(1))
        var=np.log(np.maximum(.005,np.median(norm(np.diff(z,axis=1)),axis=1)))
        return np.c_[t[k]/900,amp/2,var/.5,np.cos(phase[k]),np.sin(phase[k])]
    pairs=[]
    for model in np.unique(m[j]):
        jj=j[m[j]==model]
        cc=control[m[control]==model]
        if not len(cc):
            continue
        d,k=cKDTree(features(cc)).query(features(jj))
        pairs.extend(zip(jj[d<=2.5],cc[k[d<=2.5]],d[d<=2.5]))
    data=dict(totals=np.array([len(t),np.sum(flip&(r+np.roll(r,1)==3)&(r<=2)&(np.roll(r,1)<=2)),len(j),len(pairs)]))
    if pairs:
        k,l,d=map(np.array,zip(*pairs))
        check=np.r_[k-1,k+1,l]
        err=norm(reconstruct(check)-b[check]).max()
        assert err<.001,(day,err)
        bv=b[np.stack([k,l],axis=1)[:,:,None]+np.arange(-45,46)].copy()
        bv[:,0,45]=reconstruct(k)
        assert np.isfinite(bv).all() and np.max(np.abs(bv))<10000
        data.update(sw=np.c_[t[k],t[l],r[k],p[k],p[l],d,m[k],m[k-1],np.full(len(k),err)],bv=bv,
                    ph=p[np.stack([k,l],axis=1)[:,:,None]+np.arange(0,20)])
    # Fit the raw transverse counts at native cadence in nonoverlapping
    # 10 s bins. A linear despun field and a constant sensor offset are
    # jointly estimated, independently of the released 60 s local offsets.
    events=edges(day)
    data['totals']=np.r_[data['totals'],len(events)]
    eclipse=[]
    ordered=np.all(dt>0)
    for epoch,direction,delta in events:
        # Two comparison epochs +/-300 s, one sunlit and one shadowed.
        centers=epoch+np.array([0,-300,300])
        starts=np.searchsorted(t,centers) if ordered else [np.argmin(abs(t-c)) for c in centers]
        for group,(start,center) in enumerate(zip(starts,centers)):
            if start<1080 or start+1080>len(t) or abs(t[start]-center)>.15:
                continue
            sl=slice(start-1080,start+1080)
            if np.any(bad[sl]|gap[sl]|flip[sl]) or np.any(m[sl]!=m[start]):
                continue
            before,after=est[sl][:810].mean(),est[sl][-810:].mean()
            expected=(np.array([0,1]) if direction==1 else np.array([1,0]))
            if group:
                expected=np.repeat(expected[group-1],2)
            if max(abs(expected-[before,after]))>.05:
                continue
            tt=(t[sl]-t[start]).reshape(-1,90)
            if np.max(abs(tt-np.arange(-1080,1080).reshape(-1,90)/9))>.35:
                continue
            phi=phase[sl].reshape(-1,90)
            a,h=coef[m[start],:2]
            raw=(x[sl,0].astype(float)+1j*x[sl,1]).reshape(-1,90)*(a+1j*h)
            rot=np.exp(-1j*phi)
            design=np.stack([rot,rot*(tt-tt.mean(1,keepdims=True)),np.ones_like(rot)],axis=-1)
            adj=design.conj().transpose(0,2,1)
            fit=np.linalg.solve(adj@design,adj@raw[...,None])
            offset=fit[:,2,0]
            rms=np.sqrt(np.mean(abs(raw-(design@fit)[:,:,0])**2,axis=1))
            app=((o[sl,0]+1j*o[sl,1])*(a+1j*h)).reshape(-1,90).mean(1)
            # Sensitivity to restored pulse timing and the geometric suppression
            # of a constant spacecraft-fixed transverse offset during despinning.
            fixed=np.exp(-2j*np.pi*np.arange(90)/45)
            uniform=np.stack([fixed,fixed*(np.arange(90)-44.5)/9,np.ones(90)],axis=1)
            alt=raw@np.linalg.pinv(uniform)[2]
            leakage=abs(rot.reshape(-1,2,45).mean(2)).mean(1)
            eclipse.append((np.array([epoch,direction,delta,group,r[start],m[start],before,after]),
                            np.stack([offset.real,offset.imag,rms,app.real,app.imag,est[sl].reshape(-1,90).mean(1),alt.real,alt.imag,leakage],axis=-1)))
    if eclipse:
        data['ed'],data['ev']=map(np.stack,zip(*eclipse))
    np.savez(CACHE/f"{day}.npz",**data)
    return data['totals']


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    paths=sorted((BUNDLE/'data/mag_9hz_pcal').glob('*/lp*_v01.cdf'))
    if len(sys.argv)>1:
        paths=[path for path in paths if path.stem.split('_')[-2] in sys.argv[1:]]
    print('Processing',len(paths),'days',flush=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as pool:
        total=np.zeros(5,int)
        for i,counts in enumerate(pool.map(process,paths)):
            total+=counts
            if i%40==0 or i+1==len(paths):
                print(i+1,total,round(time.monotonic()-start,1),flush=True)

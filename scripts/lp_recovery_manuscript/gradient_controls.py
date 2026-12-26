"""Reproduce the survey peaks and select matched weak-field passes along the same orbit."""
from recovery_paths import ANALYSIS as OUT
import numpy as np
import pandas as pd
import cdflib
from PIL import Image
from reiner_repeat_pass import GRID, gradient, profile, DATA
from site_gradients import geometry

RASTER=next(DATA.parents[1].glob('Magnetic_model_surface_Ravat_2020/*total*.tif'))
CORRECTED=next((DATA.parent/'calibration/reference').glob('*19990130*.tab'))
from site_gradients import REF


def metrics(p):
    x,y,_,u,v,_,vec=p
    g,h=gradient(x,y),gradient(u,v)
    rolling=np.lib.stride_tricks.sliding_window_view(vec,9,axis=0).mean(axis=-1,dtype=float)
    a=gradient(x[4:-4],np.linalg.norm(rolling,axis=1))
    i=h.argmax()
    return dict(native=g.max(),mean5=h.max(),drop=100*(1-h.max()/g.max()),
                p95=100*(1-np.percentile(h,95)/np.percentile(g,95)),
                smooth=100*(1-h.max()/a.max()),same_native=g[i],same_mean=h[i],
                shift=abs(GRID[i]-GRID[g.argmax()]),loss=g.max()-h.max())


def orbit(day):
    path=CORRECTED if day==pd.Timestamp('1999-01-30') else REF/day.strftime('ma%y%m%d.tab')
    df=pd.read_csv(path,sep=r'\s+',header=None,usecols=[0,9,10,11])
    t=(pd.to_datetime(df[0],format='mixed')-day).dt.total_seconds().to_numpy()
    pos=df[[9,10,11]].to_numpy()
    c=cdflib.CDF(next((DATA/'mag_9hz_pcal').glob(day.strftime('%Y/lp*%Y%m%d*.cdf'))))
    zero=cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    clock=(c.varget('Epoch')-zero)*1e-9
    return t,pos,clock,c.varget('model_index'),c.varget('range')


def run():
    image=Image.open(RASTER)
    dx,dy,_=image.tag_v2[33550]
    field=np.asarray(image)
    def surface(pos):
        lat=np.rad2deg(np.arcsin(pos[:,2]/np.linalg.norm(pos,axis=1)))
        lon=np.rad2deg(np.arctan2(pos[:,1],pos[:,0]))
        return field[np.floor((90-lat)/dy).astype(int).clip(0,field.shape[0]-1),
                     np.floor((lon+180)/dx).astype(int)%field.shape[1]]
    allrows=pd.read_csv(OUT/'full_profile_crossings.csv',parse_dates=['utc'])
    rows=allrows[allrows.accepted].set_index(['site','utc'])
    sites={site:(g.lat_deg.iloc[0],g.lon_deg_e.iloc[0]) for site,g in rows.groupby('site')}
    result=[]
    current=None
    other_centers=list(rows.index.get_level_values("utc"))
    for name,day,t,s,utc,delta,alt in geometry(sites,CORRECTED):
        if (name,utc) not in rows.index:
            continue
        if current!=day:
            current=day
            ts,pos,clock,model,gain=orbit(day)
        p=profile(day,t,s)
        z=metrics(p)
        src=rows.loc[(name,utc)]
        np.testing.assert_allclose([z['native'],z['mean5']],[src.native_nT_km,src.mean5_nT_km],atol=1e-6,rtol=0)
        center=(utc-day).total_seconds()
        index=np.abs(clock-center).argmin()
        z.update(site=name,utc=utc,alt_km=alt,gain=gain[index],model=model[index])
        result.append(z)
        ix=np.flatnonzero(abs(ts-center)<490)
        if len(ix)<30:
            continue
        a,b=ts[ix],pos[ix]
        # Never extrapolate across a gap in the orbit, even between the two profiles.
        good=(np.diff(a)>0)&(np.diff(a)<=5.2)
        cuts=np.r_[0,np.flatnonzero(~good)+1,len(a)]
        j=np.argmin(abs(a-center))
        lo=cuts[cuts<=j][-1]
        hi=cuts[cuts>j][0]
        a,b=a[lo:hi],b[lo:hi]
        if len(a)<30:
            continue
        track=np.r_[0,np.linalg.norm(np.diff(b,axis=0),axis=1).cumsum()]
        track-=np.interp(center,a,track)
        # Compare equally spaced candidates in time order at each distance.
        for shift in (-240,240,-320,320,-400,400,-480,480,-560,560):
            d=track-shift
            if d.min()>-110 or d.max()<110:
                continue
            use=abs(d)<=125
            altc=np.median(np.linalg.norm(b[use],axis=1))-1737.4
            if abs(altc-alt)>5:
                continue
            tm=np.interp(0,d,a)
            ctl=day+pd.Timedelta(seconds=tm)
            if any(abs((ctl-ref).total_seconds())<130 for ref in other_centers):
                continue
            k=np.abs(clock-tm).argmin()
            if model[k]!=model[index] or gain[k]!=gain[index]:
                continue
            loc=np.column_stack([np.interp(np.arange(-70,71),d,col) for col in b.T])
            peak=surface(loc).max()
            if peak>10:
                continue
            control=profile(day,a[use],d[use])
            if control is None:
                continue
            other_centers.append(ctl)
            z.update(control_utc=ctl,offset_km=shift,
                     control_alt_km=altc,control_surface_nT=peak)
            z.update({'control_'+key:value for key,value in metrics(control).items()})
            break
        if len(result)%50==0:
            print(len(result),flush=True)
    data=pd.DataFrame(result)
    assert len(data)==len(rows) and not data.duplicated(['site','utc']).any()
    data.to_csv(OUT/'gradient_tests.csv',index=False,float_format='%.9g')

if __name__=='__main__':
    run()

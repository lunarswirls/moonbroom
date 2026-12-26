"""Check within-window field magnitude against PDS B_RMS on independent dates."""
from recovery_paths import ANALYSIS as HERE, BUNDLE, WINDOWS as W
from concurrent.futures import ProcessPoolExecutor
import os
from typing import NamedTuple
import pandas as pd
import numpy as np
import cdflib

DB = BUNDLE / 'data/mag_9hz_pcal'
CACHE=HERE.parent/'build/rms_checks'

def coefficients():
    c=cdflib.CDF(DB.parents[1]/'calibration/lp_pcal_mag-models_v01.cdf')
    table=pd.read_csv(HERE/'refit_audit.csv')
    table=table[table.accepted&~table.secondary].set_index(['cohort','gain'])
    original=c.varget('effective_parameters')[:,[0,1,2,5]]
    updated=np.full_like(original,np.nan)
    for i,(name,gain,ok) in enumerate(zip(c.varget('cohort'),c.varget('range'),c.varget('accepted'))):
        if not ok:continue
        row=table.loc[(name.strip(),gain)]
        np.testing.assert_allclose(original[i],row[['a_old','b_old','gz_old','oz_old']].to_numpy(float),atol=1e-10)
        updated[i]=row[['a','b','gz','oz']].to_numpy(float)
    return original,updated

class WindowData(NamedTuple):
    windows: pd.DataFrame
    cdf: cdflib.CDF
    order: np.ndarray
    t: np.ndarray
    s: np.ndarray
    good: np.ndarray
    gain: np.ndarray
    model: np.ndarray
    first: np.ndarray
    indices: np.ndarray


def window_data(date):
    """Match the 45 native samples shared by both RMS diagnostics."""
    day=str(date)
    w=pd.read_csv(W/(day+'.csv.gz'),usecols=['utc','range','n','reason','b_rms','quality_any'])
    w=w[(w.reason=='matched')&(w.n==45)&(w.quality_any==False)&(w.b_rms>=0)&(w.b_rms<999)&(w.range>0)]
    if not len(w):return None
    c=cdflib.CDF(next((DB/day[:4]).glob('*'+day+'*_v01.cdf')))
    t=c.varget('Epoch')
    s=pd.to_datetime(w.utc,utc=True,format='mixed').dt.tz_localize(None).to_numpy().astype('datetime64[ns]')
    zero=cdflib.cdfepoch.compute_tt2000([int(day[:4]),int(day[4:6]),int(day[6:]),0,0,0,0,0,0])
    lo=zero+(s-np.datetime64(day[:4]+'-'+day[4:6]+'-'+day[6:])).astype('int64')-4500000000
    order=np.argsort(t,kind='stable')
    t=t[order]
    first=t.searchsorted(lo)
    assert (t.searchsorted(lo+5000000000)-first==45).all()
    ix=first[:,None]+np.arange(45)
    q=c.varget('quality_flags')[order]
    good=(q==0)&(c.varget('calibration_valid')[order]==1)
    gain=c.varget('range')[order]
    model=c.varget('model_index')[order]
    assert good[ix].all() and (gain[ix]==w.range.to_numpy()[:,None]).all()
    return WindowData(w, c, order, t, s, good, gain, model, first, ix)


def process(date):
    data = window_data(date)
    if data is None:
        return 0
    day = str(date)
    w, c, order, t, s, good, gain, model, first, ix = data
    b=c.varget('B_SCD')[order].astype(float)
    mag=np.linalg.norm(b,axis=1)
    native=mag[ix].std(axis=1)
    result=pd.DataFrame(dict(day=date,gain=w.range.to_numpy(),arch=w.b_rms.to_numpy(),native=native))
    # A change in the transverse rotation preserves magnitude. Apply the gain ratio
    # and invert only the axial affine map so that phases and local offsets are fixed.
    bank,trial=coefficients()
    assert np.all(np.ptp(model[ix],axis=1)==0)
    old=bank[model[first]]
    new=trial[model[first]]
    assert np.isfinite(new).all()
    scale=np.hypot(*new[:,:2].T)/np.hypot(*old[:,:2].T)
    corrected=b[ix].copy()
    corrected[:,:,:2]*=scale[:,None,None]
    corrected[:,:,2]=(corrected[:,:,2]-old[:,None,3])*(
        new[:,None,2]/old[:,None,2])+new[:,None,3]
    result['trial']=np.linalg.norm(corrected,axis=2).std(axis=1)
    # No per-window optimization of lag. Shift by one sample in each direction on common support.
    ext=(first[:,None]+np.arange(-1,46)).clip(0,len(t)-1)
    dt=np.diff(t[ext],axis=1)*1e-9
    keep=good[ext].all(1)&(np.ptp(gain[ext],axis=1)==0)&(np.ptp(model[ext],axis=1)==0)&(dt.min(1)>.085)&(dt.max(1)<.14)
    for lag,name in [(-1,'early'),(1,'late')]:
        result.loc[keep,name]=mag[ix[keep]+lag].std(axis=1)
    # Estimate coherent terms on five neighboring bins on each side, excluding the target.
    phi=np.deg2rad(c.varget('spin_phase')[order[ix]].astype(float))
    x=np.stack((np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi),mag[ix]),axis=-1)
    x-=x.mean(axis=1,keepdims=True)
    gram=x.transpose(0,2,1)@x
    link=(np.diff(first)==45)&(np.diff(s).astype('int64')==5000000000)&(np.diff(gain[first])==0)&(np.diff(model[first])==0)
    link &= (np.diff(t)[first[:-1]+44]>0)&(np.diff(t)[first[:-1]+44]<225000000)
    if len(w)>=11:
        j=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(link,10).all(1))+5
        a=gram[j[:,None]+np.r_[-5:0,1:6]].sum(axis=1)
        coef=np.linalg.solve(a[:,:4,:4],a[:,:4,4:])
        fitted=(x[j,:,:4]@coef)[:,:,0]
        result.loc[j,'phase_residual']=(x[j,:,4]-fitted).std(axis=1)
    else:result['phase_residual']=np.nan
    result.to_pickle(CACHE/(day+'.pkl'))
    return len(w)

def summarize(dates):
    a=pd.concat([pd.read_pickle(CACHE/(str(day)+'.pkl')) for day in dates],ignore_index=True)
    rows=[]
    for g,y in a.groupby('gain'):
        for sample,d in [('all',y),('lag',y.dropna(subset=['early','late'])),('phase',y.dropna(subset=['phase_residual']))]:
            for key in dict(all=['native','sample_std','trial'],lag=['native','early','late'],phase=['native','phase_residual'])[sample]:
                obs=d.native*np.sqrt(45/44) if key=='sample_std' else d[key]
                delta=obs-d.arch
                daily=obs.groupby(d.day).median()-d.arch.groupby(d.day).median()
                rows.append(dict(gain=g,sample=sample,estimate=key,windows=len(d),days=len(daily),
                    archive=d.arch.median(),reconstructed=obs.median(),median_difference=delta.median(),
                    median_absolute_difference=delta.abs().median(),positive_pct=100*(delta>0).mean(),
                    spearman=obs.corr(d.arch,method='spearman'),days_higher=(daily>0).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/'archive_rms.csv',index=False,float_format='%.10g')
    print(result.round(5).to_string(index=False))
    rows=[]
    for g,y in a.groupby('gain'):
        print('absolute change in RMS under refit',g,(y.trial-y.native).abs().quantile([.5,.95,1]).to_dict())
        for sample,d in [('all',y),('phase',y.dropna(subset=['phase_residual']))]:
            edges=np.geomspace(.005,10,35)
            for interval,b in d.groupby(pd.cut(d.arch,edges),observed=True):
                if len(b)<100:continue
                row=dict(gain=g,sample=sample,n=len(b),arch=b.arch.median())
                for k in (['native'] if sample=='all' else ['native','phase_residual']):
                    values=b[k] if sample=='all' else b[k]-b.arch
                    row[k+'_q25'],row[k+'_median'],row[k+'_q75']=values.quantile([.25,.5,.75])
                rows.append(row)
    pd.DataFrame(rows).to_csv(HERE/'archive_rms_bins.csv',index=False,float_format='%.10g')

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    days=pd.read_csv(HERE/'validation_dates.csv')
    jobs=days[days.role=='independent'].date
    with ProcessPoolExecutor(int(os.getenv('LP_WORKERS','4'))) as pool:
        counts=list(pool.map(process,jobs))
    summarize(jobs[np.array(counts)>0])

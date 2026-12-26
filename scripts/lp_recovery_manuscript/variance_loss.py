"""Decompose vector variance in the original UTC minutes. Reuse geometry and eligibility."""
from concurrent.futures import ProcessPoolExecutor
import cdflib
import numpy as np
import pandas as pd
import spiceypy as spice
from recovery_paths import BUNDLE, REFERENCE as REF, ROOT
from variability import study_variability_full as survey

def reference(name):
    if name.upper()=='MA990130.TAB':
        return BUNDLE/'calibration/reference/lp_pcal_mag-5s-ref-corrected_19990130_v01.tab'
    return REF/name.lower()

def init():
    survey.reference_file=reference
    for kernel in survey.KERNELS:
        spice.furnsh(str(kernel))

def measure(path):
    w=survey.survey_day(path)
    if w is None or w.empty:
        return None
    day=w.utc.iloc[0].normalize()
    c=cdflib.CDF(path)
    t=c.varget('Epoch')
    order=np.argsort(t,kind='stable')
    b=c.varget('B_SCD')[order].astype(float)
    zero=cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    t=t[order]-zero
    left=((w.utc-day).dt.total_seconds().to_numpy().astype('int64')-30)*10**9
    idx=t.searchsorted(left[:,None]+np.arange(13,dtype='int64')*5000000000)
    n=np.diff(idx,axis=1)
    assert n.min()>0
    sums=np.vstack((np.zeros((1,3)),np.cumsum(np.where(np.isfinite(b)&(abs(b)<1e6),b,0),axis=0)))
    means=np.diff(sums[idx],axis=1)/n[:,:,None]
    mu=(means*n[:,:,None]).sum(1)/n.sum(1)[:,None]
    between=(((means-mu[:,None,:])**2).sum(2)*n).sum(1)/n.sum(1)
    total=w.rms.to_numpy()**2
    assert np.all(between<=total+1e-8) and np.all(total>0)
    w['rms5']=np.sqrt(between)
    w['lost_pct']=100*(1-between/total)
    return w[['utc','phase','rms','rms5','lost_pct','clean','range']]

def summarize(w):
    w=w.sort_values('utc').reset_index(drop=True)
    w['cycle']=np.r_[0,np.cumsum(np.diff(w.phase)<-180)]
    print(len(w),w.utc.dt.date.nunique(),flush=True)
    w=w[w.cycle.between(1,w.cycle.max()-1)].copy()
    print(len(w),w.cycle.nunique())
    assert len(w)==401648
    w['sector']=np.select([abs(w.phase-180)<=15,(w.phase<15)|(w.phase>=345)],['full','new'],'other')
    rows=[]
    for screen,mask in [('all',w.rms>0),('strict',w.clean),('range1',w.range==1)]:
        for sector in ['full','new','all']:
            z=w[mask & ((w.sector==sector) if sector!='all' else True)]
            g=z.groupby('cycle')
            a=g[['rms','rms5','lost_pct']].median()
            a['minutes']=g.size()
            a=a[a.minutes>=5].reset_index()
            a['sector']=sector
            a['screen']=screen
            rows.append(a)
            print(screen,sector,len(a),a.minutes.sum(),a[['rms','rms5','lost_pct']].median().to_dict())
    d=pd.concat(rows)
    d.to_csv(ROOT/'analysis/variance_lunations.csv',index=False,float_format='%.9g')
    for col in ['rms','rms5','lost_pct']:
        a=d[d.screen=='all'].pivot(index='cycle',columns='sector',values=col)
        print(col,(a.full<a.new).sum(),(a.full-a.new).median())
    z=w.groupby(['cycle',w.phase.floordiv(15)])[['rms','rms5','lost_pct']].median()
    z.to_csv(ROOT/'build/phase_bins.csv')

if __name__=='__main__':
    cache=ROOT/'build/variance_minutes.csv.gz'
    if not cache.exists():
        paths=sorted((BUNDLE/'data/mag_9hz_pcal').glob('*/lp*_v01.cdf'))
        parts=[]
        with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
            for i,part in enumerate(pool.map(measure,paths)):
                if part is not None:
                    parts.append(part)
                if i%50==0:
                    print(i,flush=True)
        pd.concat(parts).to_csv(cache,index=False)
    summarize(pd.read_csv(cache,parse_dates=['utc']))

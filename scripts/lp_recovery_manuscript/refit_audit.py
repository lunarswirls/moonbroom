"""Reproduce the LP MAG bank, audit window quality and refit without altering v01."""
from recovery_paths import ANALYSIS as HERE, MOONBROOM as MB, HISTORY as HIST, BUNDLE
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
import cdflib
from moonbroom.archive_calibration import (mag_sse_reference_to_scd, mag_fixed_reference_windows,
                                          fit_mag_archive_calibration)


GAP = HIST/'gap_recovery'
CACHE = HERE.parent/'build/refit'
BANK = pd.concat([pd.read_csv(x) for x in sorted((GAP/'models').glob('*.csv'))],ignore_index=True)
COL = ['a','b','gz','oz']
REF = ['reference_b'+x for x in 'xyz']
def historical(date):
    paths = [HIST/'cache'/date,GAP/'extra_cache'/date,GAP/'cache'/date]
    return next(d/'mag.pkl.gz' for d in paths if (d/'mag.pkl.gz').exists())

def extract(date):
    path = historical(date)
    raw = pd.read_pickle(path)  # Original local mission caches only.
    att = pd.read_csv(HIST.parent/'1999_03_01/inputs/ATTITUDE.TAB',header=None,
                      names=['utc','rpm','longitude_deg','latitude_deg'])
    kernels = [MB/'spice_kernels'/k for k in ['naif0012.tls','de440s.bsp']]
    fields = pd.read_csv(HIST/'inputs'/('MA'+date.replace('-','')[2:]+'.TAB'),
                         sep=r'\s+',header=None,usecols=[0,5,6,7])
    fields.columns = ['utc','Bx_SSE','By_SSE','Bz_SSE']
    ref = mag_sse_reference_to_scd(fields,
                                   att,kernels,attitude_frame='ECLIPJ2000')
    w = mag_fixed_reference_windows(raw,ref,time_offset_s=-2)
    w = w[w.window_valid].copy()
    ref[['utc',*REF]].to_pickle(CACHE/(date+'-ref.pkl'))
    w.to_pickle(CACHE/(date+'-original.pkl'))
    return date,len(w)

def subset(m,date):
    w = pd.read_pickle(CACHE/(date+'-original.pkl'))
    return w[(w.range==m.range)&(w.start_utc>=pd.Timestamp(m.valid_from))&
             (w.stop_utc<=pd.Timestamp(m.valid_to))].copy()

def fit(m,w):
    if len(w)<20:
        return None
    r = fit_mag_archive_calibration(w,valid_from=m.valid_from,valid_to=m.valid_to,
                                    source='v01 audit',fit_xy_offsets=False).iloc[0]
    assert r.n_windows==len(w)
    return r if r.fit_valid else None

def pred(m,w):
    return np.column_stack((m.a*w.raw_u-m.b*w.raw_v,m.b*w.raw_u+m.a*w.raw_v,m.gz*w.raw_z+m.oz))

def rmse(m,w):
    if m is None or not len(w):return np.nan
    return np.sqrt(np.mean(((pred(m,w)-w[REF].to_numpy())**2).sum(axis=1)))

def dates():
    return sorted(set(','.join(BANK.training_date).split(','))|set(BANK.validation_date)|set(BANK.secondary_validation_date.dropna()))

def flight(date):
    day=pd.Timestamp(date)
    c=cdflib.CDF(next((BUNDLE/'data/mag_9hz_pcal').glob(day.strftime('%Y/lp*%Y%m%d*_v01.cdf'))))
    z=cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0])
    t=c.varget('Epoch')-z
    order=np.argsort(t,kind='stable')
    t=t[order]
    def get(k):
        return c.varget(k)[order]
    gain=get('range')
    phase=np.deg2rad(get('spin_phase').astype(float))
    offset=get('spin_offset_counts').astype(float)
    q=get('quality_flags')
    status=get('calibration_status')
    raw=get('counts_signed').astype(float)
    raw[:,:2]-=offset
    good=np.isin(status,[0,21,23,24]) & (np.abs(raw)<1e6).all(1)&(abs(phase)<7)
    a=np.where(good,(raw[:,0]+1j*raw[:,1])*np.exp(1j*phase),0)
    w=pd.read_pickle(CACHE/(date+'-ref.pkl'))
    w['start_utc']=w.utc-pd.Timedelta(seconds=4.5)
    w['stop_utc']=w.utc+pd.Timedelta(seconds=.5)
    lo=(w.start_utc-day.tz_localize('UTC')).to_numpy().astype('timedelta64[ns]').astype('int64')
    i=t.searchsorted(lo)
    j=t.searchsorted(lo+5000000000)
    def total(v):
        s=np.r_[0,np.cumsum(v)]
        return s[j]-s[i]
    n=j-i
    w['n_samples']=n
    mixed=np.r_[0,np.cumsum(np.r_[False,np.diff(gain)!=0])]
    gap=np.r_[0,np.cumsum(np.r_[False,(np.diff(t)<=0)|(np.diff(t)>=225000000)])]
    start=np.minimum(i+1,j)
    w['range']=gain[np.minimum(i,len(gain)-1)]
    w['reference_id']=w.utc.astype(str)
    w['window_valid']=(n>=41)&(n<=46)&(mixed[j]==mixed[start])&(gap[j]==gap[start])&(total(~good)==0)&(i>0)&(j<len(t))&(w[REF].abs().max(axis=1)<900)
    w['strict']=w.window_valid&(total(q!=0)==0)
    w['noise']=total(status==1)
    w['model_valid']=total(status!=0)==0
    w['noise_only']=(w.noise==n)&(n>0)
    for name,v in [('raw_u',a.real),('raw_v',a.imag),('raw_z',raw[:,2])]:
        w[name]=total(np.where(good,v,0))/np.maximum(n,1)
    w['phase_cos']=w['phase_sin']=0.
    # Verify inversion of the fixed field conversion against the actual distributed vectors.
    for axis,values in enumerate(c.varget('B_SCD')[order].T):
        w['flight'+str(axis)]=total(np.where(status==0,values.astype(float),0))/np.maximum(n,1)
    w.to_pickle(CACHE/(date+'-released.pkl'))

def released(m,d):
    f=pd.read_pickle(CACHE/(d+'-released.pkl'))
    f=f[(f.start_utc>=pd.Timestamp(m.valid_from))&(f.stop_utc<=pd.Timestamp(m.valid_to))].copy()
    old=subset(m,d)
    f['window_s']=5.
    f['original']=f.start_utc.isin(old.start_utc)
    assert f.original.sum()==len(old)
    f['window_valid'] &= f.range.eq(m.range)
    f['strict'] &= f.window_valid
    if m.validation_pass:
        assert f.loc[f.window_valid,'model_valid'].all()
    return f

def make_day(date):
    extract(date)
    flight(date)

def compare(m,validation,secondary=False):
    # Rebuild the original solution first. Retain the published timing and date split.
    dates_t=m.training_date.split(',')
    train=pd.concat([subset(m,d) for d in dates_t])
    origval=subset(m,validation)
    origfit=fit(m,train)
    assert validation not in dates_t and len(train)==m.n_windows
    assert (origfit is not None)==bool(m.fit_valid)
    nv=m.n_secondary_validation if secondary else m.n_validation
    rv=m.secondary_validation_rmse_nt if secondary else m.validation_rmse_nt
    if origfit is not None:
        np.testing.assert_allclose([origfit[k] for k in COL],[getattr(m,k) for k in COL],rtol=0,atol=1e-8)
        assert len(origval)==nv
        if nv:np.testing.assert_allclose(rmse(m,origval),np.sqrt(3)*rv,atol=1e-7)
    t=pd.concat([released(m,d) for d in dates_t])
    t=t[t.original]
    v=released(m,validation)
    if m.validation_pass:
        for a in (t,v):
            use=a[a.window_valid]
            np.testing.assert_allclose(pred(m,use),use[['flight0','flight1','flight2']],rtol=0,atol=1e-5)
    row=dict(cohort=m.cohort,gain=m.range,training=m.training_date,validation=validation,
             secondary=secondary,accepted=m.validation_pass,original_train=len(train),
             original_validation=nv,original_rmse=np.sqrt(3)*rv,
             archive_noise_windows=int((v.original&v.noise_only).sum()),
             archive_noise_samples=int(v.loc[v.original,'noise'].sum()))
    for screen,prefix in [('window_valid',''),('strict','strict_')]:
        u=t[t[screen]]
        a=v[v[screen]]
        b=a[a.original]
        r=fit(m,u)
        diffs=dict(train=len(u),retained=len(b),full_day=len(a),subset_rmse=rmse(r,b),
                   full_rmse=rmse(r,a),v01_full_rmse=rmse(m,a) if m.validation_pass else np.nan,
                   passes=bool(r is not None and len(a)>=20 and rmse(r,a)<=np.sqrt(3)*.5))
        if r is not None:
            diffs.update({k:r[k] for k in COL})
            diffs.update({k+'_old':getattr(m,k) for k in COL})
            diffs.update(transverse_pct=100*(np.hypot(r.a,r.b)/np.hypot(m.a,m.b)-1),
                         axial_pct=100*(r.gz/m.gz-1),offset_change_nT=r.oz-m.oz,
                         angle_change_deg=np.angle((r.a+1j*r.b)/(m.a+1j*m.b),deg=True))
        row.update({prefix+k:v for k,v in diffs.items()})
    return row

def report():
    rows=[]
    for m in BANK.itertuples():
        rows.append(compare(m,m.validation_date))
        if pd.notna(m.secondary_validation_date):
            rows.append(compare(m,m.secondary_validation_date,True))
    z=pd.DataFrame(rows)
    z.to_csv(HERE/'refit_audit.csv',index=False,float_format='%.12g')
    y=z[z.accepted&~z.secondary]
    for k in ['original_train','train','original_validation','retained','passes','strict_passes']:
        print(k,y[k].sum())
    print('affected', (y.original_train!=y.train).sum(),(y.original_validation!=y.retained).sum())
    print(y[['transverse_pct','axial_pct','offset_change_nT','angle_change_deg','full_rmse']].abs().max())
    print('max RMSE change',abs(y.full_rmse-y.v01_full_rmse).max())
    print(z[~z.strict_passes|~z.passes|z.secondary][['cohort','gain','train','retained','full_day','full_rmse','strict_train','strict_full_day','strict_full_rmse']].to_string(index=False))

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(int(os.getenv('LP_WORKERS','4'))) as pool:
        list(pool.map(make_day,dates()))
    report()

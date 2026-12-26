"""Sensitivity of the original variance-loss survey to phase-locked field variations."""
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
import pandas as pd
import cdflib
from quiet_spectra import ROOT, DATA


def day(item):
    d, w = item
    c = cdflib.CDF(next(DATA.glob(d.strftime('%Y/lp*%Y%m%d*_v01.cdf'))))
    zero = cdflib.cdfepoch.compute_tt2000([d.year,d.month,d.day,0,0,0,0,0,0])
    t = c.varget('Epoch')-zero
    order = np.argsort(t,kind='stable')
    t = t[order]
    b = c.varget('B_SCD')[order].astype(float)
    phi = np.deg2rad(c.varget('spin_phase')[order].astype(float))
    left = ((w.utc-d).dt.total_seconds().to_numpy().astype('int64')-30)*10**9
    idx = t.searchsorted(left[:,None]+np.arange(13,dtype='int64')*5000000000)
    n = np.diff(idx,axis=1).ravel()
    length = idx[:,-1]-idx[:,0]
    assert (n>0).all() and (length>=536).all() and (length<=544).all()
    # Pack samples in time order. Remove each bin mean from both data and predictors.
    u = np.repeat(idx[:,0]-np.r_[0,length.cumsum()[:-1]],length)+np.arange(length.sum())
    phase = phi[u]
    y = np.column_stack((b[u],np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)))
    means = np.add.reduceat(y,np.r_[0,n.cumsum()[:-1]],axis=0)/n[:,None]
    y -= np.repeat(means,n,axis=0)
    z = np.zeros((len(w),length.max(),7))
    z[np.arange(length.max())<length[:,None]] = y
    g = z.transpose(0,2,1)@z
    ss = g[:,:3,:3].trace(axis1=1,axis2=2)
    total = length * w.rms.to_numpy()**2
    np.testing.assert_allclose(100*ss/total,w.lost_pct,atol=.0002,rtol=1e-5)
    for k in (1,2):
        j = 3+2*k
        xy = g[:,3:j,:3]
        coef = np.linalg.solve(g[:,3:j,3:j],xy)
        fit = (coef*xy).sum(axis=(1,2))
        assert np.all((fit>=0)&(fit<=ss))
        w[f'fraction{k}'] = 100*fit/ss
        w[f'remainder{k}'] = 100*(ss-fit)/total
    return w


if __name__ == '__main__':
    data = pd.read_csv(ROOT/'build/variance_minutes.csv.gz',parse_dates=['utc']).sort_values('utc')
    data['cycle'] = np.r_[0,np.cumsum(np.diff(data.phase)<-180)]
    data = data[data.cycle.between(1,18)]
    assert len(data)==401648
    with ProcessPoolExecutor(int(os.getenv('LP_WORKERS','4'))) as pool:
        out = list(pool.map(day,data.groupby(data.utc.dt.normalize())))
    z = pd.concat(out)
    assert (z.fraction1<=z.fraction2+1e-9).all()
    collected = []
    for group, w in [('all',z),('clean',z[z.clean]),('range1',z[z.range==1]),('range2',z[z.range==2])]:
        v = w.groupby('cycle')
        a = v[['lost_pct','fraction1','fraction2','remainder1','remainder2']].median()
        a['minutes'] = v.size()
        a = a[a.minutes>=5].copy()
        print(group, len(a), a.minutes.sum(),a.median().to_dict(),flush=True)
        a['sample'] = group
        collected.append(a.reset_index())
    pd.concat(collected).to_csv(ROOT/'analysis/spin_variance.csv',index=False,float_format='%.9g')

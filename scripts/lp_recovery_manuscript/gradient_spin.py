"""Sensitivity of the 10 km peak gradient to the first two spin harmonics."""
from recovery_paths import ANALYSIS as HERE, BUNDLE as root, REFERENCE as ref
import os
import numpy as np
import pandas as pd
import cdflib
from concurrent.futures import ProcessPoolExecutor
grid=np.arange(-65,65.01,.25)


def peak(x,y):
    return (abs(np.interp(grid+5,x,y)-np.interp(grid-5,x,y))/10).max()


def process(item):
    day,frame=item
    path=ref/day.strftime('ma%y%m%d.tab') if day!=pd.Timestamp('1999-01-30') else next((root/'calibration/reference').glob('*19990130*.tab'))
    df=pd.read_csv(path,sep=r'\s+',header=None,usecols=[0,9,10,11])
    ts=(pd.to_datetime(df[0],format='mixed')-day).dt.total_seconds().to_numpy()
    pos=df[[9,10,11]].to_numpy()
    track=np.r_[0,np.linalg.norm(np.diff(pos,axis=0),axis=1).cumsum()]
    c=cdflib.CDF(next((root/'data/mag_9hz_pcal').glob(day.strftime('%Y/lp*%Y%m%d*.cdf'))))
    t=(c.varget('Epoch')-cdflib.cdfepoch.compute_tt2000([day.year,day.month,day.day,0,0,0,0,0,0]))/1e9
    phi=np.deg2rad(c.varget('spin_phase').astype(float))
    b=c.varget('B_SCD')
    good=(c.varget('calibration_valid')==1)&(c.varget('quality_flags')==0)
    rows=[]
    errors = np.zeros(4)
    for q in frame.itertuples():
        out=[]
        for center,gn,gm in [(q.utc,q.native,q.mean5),(q.control_utc,q.control_native,q.control_mean5)]:
            if pd.isna(center):
                out.extend([np.nan]*4)
                continue
            sec=(center-day).value/1e9
            ix=np.where(abs(t-sec)<70)[0]
            x=np.interp(t[ix],ts,track)-np.interp(sec,ts,track)
            _,i,n=np.unique((t[ix]//5),return_index=True,return_counts=True)
            keep=abs(np.add.reduceat(x,i)/n)<=96
            ix=ix[np.repeat(keep,n)]
            x=x[np.repeat(keep,n)]
            n=n[keep]
            i=np.r_[0,n.cumsum()[:-1]]
            assert good[ix].all() and (n>=44).all() and (n<=46).all()
            v=b[ix].astype(float)

            def means(y):
                return np.add.reduceat(y,i,axis=0)/n[:,None]

            mean=peak(np.add.reduceat(x,i)/n,np.linalg.norm(means(v),axis=1))
            orig=peak(x,np.linalg.norm(b[ix],axis=1))
            ph=phi[ix]
            a=np.c_[np.sin(ph),np.cos(ph),np.sin(2*ph),np.cos(2*ph)]
            # Remove bin means from predictors as well as responses. Fit once per profile.
            a-=np.repeat(means(a),n,axis=0)
            clean=v-a@np.linalg.lstsq(a,v-np.repeat(means(v),n,axis=0),rcond=None)[0]
            np.testing.assert_allclose(means(clean),means(v),rtol=0,atol=1e-10)
            filt=peak(x,np.linalg.norm(clean,axis=1))
            k = 2 if out else 0
            errors[k:k+2] = np.maximum(errors[k:k+2], [abs(orig-gn), abs(mean-gm)])
            np.testing.assert_allclose([orig,mean],[gn,gm],rtol=0,atol=1e-7)
            out.extend([filt,mean,filt-mean,100*(1-mean/filt)])
        rows.append([q.site,q.utc,day,*out])
    return rows, errors


def bootstrap(values, groups):
    rng=np.random.default_rng(42)
    sets=[g.to_numpy() for _,g in values.groupby(groups)]
    picks=rng.integers(len(sets),size=(2000,len(sets)))
    draws=[np.median(np.concatenate([sets[i] for i in pick])) for pick in picks]
    return np.quantile(draws,[.025,.975])

if __name__=='__main__':
    a=pd.read_csv(HERE/'gradient_tests.csv',parse_dates=['utc','control_utc'])
    with ProcessPoolExecutor(int(os.getenv('LP_WORKERS','4'))) as pool:
        result=list(pool.map(process,a.groupby(a.utc.dt.normalize())))
    rows, errors = zip(*result)
    print("Maximum target and control peak errors (native, averaged)", np.max(errors, axis=0))
    d=pd.DataFrame(sum(rows,[]),columns=('site utc date filtered mean5 loss drop '
                                           'control_filtered control_mean5 control_loss control_drop').split())
    d=d.merge(a[['site','utc','drop','loss','control_drop','control_loss']],on=['site','utc'],
              suffixes=('_filtered','_original'),validate='one_to_one')
    survey=d[d.site.str.startswith('P')]
    matched=survey.dropna()
    assert len(d)==len(a) and len(survey)==398 and len(matched)==332
    d.to_csv(HERE/'gradient_spin.csv',index=False,float_format='%.10g')
    for k in ['Reiner Gamma','P021','P065','SPA','P']:
        y=d[d.site.str.startswith(k)]
        print(k,len(y),(y.loss_filtered>0).sum(),y.drop_original.median(),y.drop_filtered.median())
    print('survey',bootstrap(survey.drop_filtered,survey.date))
    z=matched.loss_filtered-matched.control_loss_filtered
    print('controls',len(z),(matched.control_loss_filtered>0).sum(),matched.control_drop_filtered.median())
    print('excess',(z>0).sum(),z.median(),bootstrap(z,matched.date),bootstrap(z,matched.site))

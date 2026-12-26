"""Screen direct low-energy LP ER coverage at the selected eclipse epochs."""
from concurrent.futures import ThreadPoolExecutor
import cdflib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from instrument_events import BUNDLE,ROOT
from instrument_summary import load


def has_low_energy(path):
    c=cdflib.CDF(path)
    energy=c.varget('energy')
    return np.any((energy>0)&(energy<15)&(c.varget('energy_valid')==1))


def evaluate():
    *_,ed,w=load()
    d=np.median(w[:,:,15:,1],axis=2)-np.median(w[:,:,:9,1],axis=2)
    ed['adjusted_Y_nT']=d[:,0]-d[:,1:].mean(1)
    paths=sorted((BUNDLE/'data/er_3d').glob('*/lp*.cdf'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        selected=[p for p,ok in zip(paths,pool.map(has_low_energy,paths)) if ok]
    print('screened',len(paths),'selected',len(selected))
    rows=[]
    for path in selected:
        day=path.stem.split('_')[-2]
        c=cdflib.CDF(path)
        zero=cdflib.cdfepoch.compute_tt2000([int(day[:4]),int(day[4:6]),int(day[6:]),0,0,0,0,0,0])
        t0=(c.varget('Epoch_start')-zero)*1e-9
        t1=(c.varget('Epoch_stop')-zero)*1e-9
        energy=c.varget('energy')
        channels=[14,13,10]
        ok=(c.varget('quality_flags')==0)&(c.varget('energy_valid')[:,channels]==1).all(1)
        ok &= np.isclose(energy[:,channels],[7.241,12.548,65.278],atol=.01).all(1)
        ok &= (c.varget('count_rate_valid')[:,channels]==1).all(axis=(1,2))
        rate=c.varget('count_rate')[:,channels].mean(axis=-1)
        for event in ed[ed.day==int(day)].itertuples():
            row=[day,event.s,int(event.direction),event.adjusted_Y_nT]
            for a,b in [(-120,-30),(30,120)]:
                use=ok&(t0>=event.s+a)&(t1<event.s+b)&(t0<t1)
                row.extend([use.sum(),*(np.median(rate[use],axis=0) if use.any() else [np.nan]*3)])
            rows.append(row)
    data=pd.DataFrame(rows,columns="date seconds entry_sign adjusted_Y_nT n_pre pre7 pre13 pre65 n_post post7 post13 post65".split())
    data.to_csv(ROOT/'analysis/eclipse_er_coverage.csv',index=False,float_format='%.10g')
    print('epochs on selected dates',len(data))
    for sign,group in data.dropna().groupby('entry_sign'):
        print('direction',sign,'events',len(group),'dates',group.date.nunique())
        print(group.groupby('date').adjusted_Y_nT.agg(['size','min','median','max']))
        for channel in ['7','13','65']:
            pre=group['pre'+channel]
            post=group['post'+channel]
            sun,shadow=(pre,post) if sign==1 else (post,pre)
            print(channel,'median sun/shadow',np.median(sun/shadow),
                  'more in sun',np.sum(sun>shadow),
                  'Spearman',spearmanr(post-pre,group.adjusted_Y_nT).statistic)


if __name__=='__main__':
    evaluate()

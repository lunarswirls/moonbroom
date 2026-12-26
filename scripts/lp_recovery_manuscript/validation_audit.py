"""Rebuild Table 1 and Figure 3 from corrected Moonbroom compare_day CSVs."""
from recovery_paths import ROOT, HISTORY as history, MOONBROOM as MB, WINDOWS as W
import numpy as np
import pandas as pd

OUT=ROOT/'analysis'
TMP=ROOT/'build/validation'
TMP.mkdir(parents=True,exist_ok=True)
bank=pd.read_csv(MB/'calibration/mag_models.csv')
def dates(*cols):
    return {d.replace('-','') for col in cols for group in bank[col].dropna() for d in group.split(',')}
train=dates('training_date')
validation=dates('validation_date','secondary_validation_date')
# Cohorts, screened candidates and the earlier pilot, including failed attempts.
screened={'19990301'}
for name in ['cohorts.csv','gap_recovery/all_additional_inputs.csv']:
    screened.update(pd.read_csv(history/name).date.str.replace('-',''))
assert len(screened)==69 and (train|validation)<=screened
print('assigned',len(train),len(validation),train&validation)

windows=[]
counts=[]
files=sorted(W.glob('*.csv.gz'))
assert len(files)==560
for path in files:
    day=path.name[:8]
    role='development' if day in train else 'validation' if day in validation else 'development' if day in screened else 'independent'
    w=pd.read_csv(path,usecols=['utc','reason','range','res_x','res_y','res_z','ref_x','ref_y','ref_z','isun','b_rms'])
    ok=w.reason.eq('matched').to_numpy()
    r=w['range'].to_numpy()
    v=np.linalg.norm(w[['res_x','res_y','res_z']],axis=1)
    assert np.isfinite(v[ok]).all()
    # Contiguous observed neighbors only. A missing neighbor has no measured range.
    dt=pd.to_datetime(w.utc,format='mixed',utc=True).diff().dt.total_seconds().to_numpy()[1:]
    adj=ok[1:]&ok[:-1]&(dt>0)&(dt<=5.3)
    edge=ok&~(np.r_[False,adj]&np.r_[adj,False])
    change=adj&(r[1:]!=r[:-1])
    cross=np.r_[False,change]|np.r_[change,False]
    adjrows=ok&(v>1)&~(np.r_[False,ok[:-1]&(v[:-1]>.5)]|np.r_[ok[1:]&(v[1:]>.5),False])
    isolated=ok&~edge&(v>1)&~(np.r_[False,adj&(v[:-1]>.5)]|np.r_[adj&(v[1:]>.5),False])
    counts.append((day,role,len(w),ok.sum(),(ok&(v>1)).sum(),isolated.sum(),edge.sum(),(edge&(v>1)).sum(),adjrows.sum(),cross.sum()))
    a=w.loc[ok,['range','res_x','res_y','res_z','isun','b_rms']].copy()
    a['norm']=v[ok]
    a['bref']=np.linalg.norm(w.loc[ok,['ref_x','ref_y','ref_z']],axis=1)
    a['day']=int(day)
    a['isolated']=isolated[ok]
    a['role']=pd.Categorical([role]*len(a),categories=['development','validation','independent'])
    windows.append(a)
days=pd.DataFrame(counts,columns='date role reference matched large isolated edge large_edge isolated_available_rows direct_gain_change'.split())
days.to_csv(OUT/'validation_dates.csv',index=False)
print(days.groupby('role').size(),days.sum(numeric_only=True))
df=pd.concat(windows,ignore_index=True)
del windows
assert len(df)==8454338 and days.reference.sum()==9220260
print('b_rms isolated and all',df.loc[df.isolated,'b_rms'].median(),df.b_rms.median())
def stats(g):
    v=g.norm.to_numpy()
    m,p,q=np.percentile(v,[50,95,99])
    comp=g[['res_x','res_y','res_z']].to_numpy()
    return dict(days=g.day.nunique(),windows=len(g),median=m,p95=p,vector_rmse=np.sqrt(np.mean(v**2)),
                trimmed=np.sqrt(np.mean(v[v<=q]**2)), **dict(zip(['x','y','z'],np.sqrt((comp**2).mean(axis=0)))),
                **dict(zip(['bias_x','bias_y','bias_z'],comp.mean(axis=0))))
daily=[]
table=[]
hist=[]
edges=np.r_[0,np.logspace(-4,2,241)]
for (r,role),g in df.groupby(['range','role'],observed=True):
    table.append(dict(range=r,role=role,**stats(g)))
    h=np.histogram(g.norm,edges)[0]
    assert h.sum()==len(g)
    hist.extend((r,role,b,n) for b,n in zip(edges[1:],h))
    for day,sub in g.groupby('day'):
        daily.append((day,r,role,len(sub),sub.norm.median(),np.sqrt(np.mean(sub.norm**2))))
table=pd.DataFrame(table)
table.to_csv(OUT/'validation_summary.csv',index=False,float_format='%.10g')
print(table.round(6).to_string(index=False))
daily=pd.DataFrame(daily,columns='date range role windows vector_median vector_rmse'.split())
daily.to_csv(TMP/'daily_range.csv',index=False)
pd.DataFrame(hist,columns='range role hi count'.split()).to_csv(TMP/'residual_histogram.csv',index=False)
for r in [1,2]:
    d=daily[(daily.range==r)&daily.role.eq('independent')]
    for subset in [d,d[d.windows>=500],d[d.windows<=100],d[d.windows>1000]]:
        print(r,len(subset),subset.vector_median.median(),subset.vector_rmse.median(),(subset.vector_rmse<.2).mean(),(subset.vector_rmse<.5).mean())
a=df[df.range.eq(1)&df.role.eq('independent')]
for key,bins in [('b_rms',[0,.05,.1,.2,.5,1,2,np.inf]),('bref',[0,2,5,10,20,50,np.inf])]:
    print(a.groupby(pd.cut(a[key],bins,right=False),observed=True).norm.median())
print(a.groupby('isun').norm.median())
print(daily[daily.date.isin([19980811,19990130,19990214])])
for key,g in daily[(daily.range==2)&(daily.windows>1000)].groupby('role'):
    print(key,len(g),g.vector_median.median())
models=bank[bank.validation_pass.eq(True)&bank.fit_valid].copy()
models['vector_fit']=models.validation_rmse_nt*np.sqrt(3.)
models['vector_day']=[daily[(daily.date==int(row.validation_date.replace('-','')))&(daily.range==row.range)].vector_rmse.item() for row in models.itertuples()]
print('larger',sum(models.vector_day>models.vector_fit),models.groupby('range').vector_fit.agg(['min','median','max']))
print('direct',df.loc[df.range.eq(1)&df.role.eq('independent')&df.day.ne(19990130),'norm'].pow(2).mean()**.5)
print('cohort summaries',models[['cohort','range','n_windows','condition','gain_x','gz','oz','vector_fit','vector_day']].groupby('range').median(numeric_only=True))

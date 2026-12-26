"""Reproduce the 30 January lag minimum and check eclipse timing against SPICE."""
import cdflib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spiceypy as spice
from instrument_events import BUNDLE, REF, ROOT
from mission_validation import compare_day as C

c=cdflib.CDF(next((BUNDLE/'data/mag_9hz_pcal/1999').glob('*19990130*.cdf')))
zero=cdflib.cdfepoch.compute_tt2000([1999,1,30,0,0,0,0,0,0])
time=c.varget('Epoch')
o=np.argsort(time,kind='stable')
t=(time[o]-zero)*1e-9
b=c.varget('B_SCD')[o].astype(float)
v=c.varget('calibration_valid')[o]==1
est=((c.varget('quality_flags')[o]>>18)&1).astype(int)
cum=np.vstack([np.zeros(3),np.where(v[:,None],b,0).cumsum(axis=0)])
valid=np.r_[0,np.cumsum(v)]

def read(path):
    ref=pd.read_csv(path,sep=r'\s+',header=None,names=C.COLS)
    ref.utc=pd.to_datetime(ref.utc,utc=True)
    ref=C.mag_sse_reference_to_scd(ref,C.attitude,C.KERNELS,attitude_frame='ECLIPJ2000')
    seconds=(ref.utc-pd.Timestamp('19990130',tz='UTC')).dt.total_seconds().to_numpy()
    return seconds,ref[['reference_bx','reference_by','reference_bz']].to_numpy(),ref.ISUN.to_numpy()

def means(centers):
    lo=t.searchsorted(centers-4.5)
    hi=t.searchsorted(centers+.5)
    n=hi-lo
    use=(n>=41)&(n<=46)&(valid[hi]-valid[lo]==n)
    out=np.full((len(n),3),np.nan)
    out[use]=(cum[hi[use]]-cum[lo[use]])/n[use,None]
    return out

sec,obs,flag=read(REF/'ma990130.tab')
fixed,obsfix,_=read(next((BUNDLE/'calibration/reference').glob('*19990130*.tab')))
assert len(sec)==16259 and len(fixed)==16232
pred=means(sec)
res=np.linalg.norm(pred-obs,axis=1)
resfix=np.linalg.norm(means(fixed)-obsfix,axis=1)
aft=sec>=45000
lags=np.unique(np.r_[np.arange(0,151),np.arange(126,131.01,.025).round(3)])
med=np.array([np.nanmedian(np.linalg.norm(means(sec[aft]+lag)-obs[aft],axis=1)) for lag in lags])
best=lags[np.argmin(med)]
print('lag, median, original',best,med.min(),med[0],flush=True)

for k in C.KERNELS+[C.MB/'spice_kernels/lp_ask_981101-990331.bsp']:
    spice.furnsh(str(k))
grid=np.arange(86400)
et=spice.str2et('1999-01-30T00:00:00')+grid
p=np.array(spice.spkpos('-25',et,'J2000','NONE','MOON')[0])
s=np.array(spice.spkpos('SUN',et,'J2000','NONE','MOON')[0])
s/=np.linalg.norm(s,axis=1)[:,None]
along=(p*s).sum(1)
shadow=((along<0)&(np.linalg.norm(p-along[:,None]*s,axis=1)<1737.4)).astype(int)
rows=[]
for sign in [1,-1]:
    edges=grid[1:][np.diff(shadow)==sign]
    arc=sec[1:][(np.diff(flag)==sign)&(np.diff(sec)<5.3)&(flag[1:]<=1)&(flag[:-1]<=1)]
    native=t[1:][(np.diff(est)==sign)&(np.diff(t)<.25)]
    for edge in edges:
        def nearest(events):
            j=events[np.argmin(abs(events-edge))]-edge
            return j if abs(j)<600 else np.nan
        rows.append((edge,sign,nearest(arc),nearest(native)))
check=pd.DataFrame(rows,columns=['seconds','entry_sign','archive_s','pulse_s']).sort_values('seconds')
print(check.round(1).to_string(index=False))
check.to_csv(ROOT/'analysis/timing_eclipses.csv',index=False,float_format='%.8g')
pd.DataFrame(dict(lag_s=lags,median_nT=med)).to_csv(ROOT/'analysis/timing_lag.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
blue,red='#155C8A','#BC4B1E'
fig,axs=plt.subplots(2,2,figsize=(8.5,5.25),layout='constrained')
a,d,e,f=axs.flat
sel=(sec>=12*3600)&(sec<12.5*3600)
a.plot(sec[sel]/60-720,pred[sel,0],color=blue,lw=1.2,label='9 Hz averaged')
a.plot(sec[sel]/60-720,obs[sel,0],color=red,ls='--',lw=1,label='Original archive')
a.set(xlabel='Minutes after 12:00 UTC',ylabel='Despun $B_X$ (nT)',xlim=(0,16))
a.axvline(8,color='.3',ls=':',lw=1)
a.legend(frameon=False,fontsize=8,loc='lower right',ncol=1,columnspacing=.7)
for x,y,col,label in [(sec,res,red,'Original'),(fixed,resfix,blue,'Corrected')]:
    block=x//300
    medians=pd.Series(y).groupby(block).median()
    d.plot((medians.index+.5)/12,medians,color=col,label=label,lw=1.2)
d.set(yscale='log',xlabel='Hour of day (UTC)',ylabel='Median residual (nT)',xlim=(0,24),xticks=np.arange(0,25,4))
d.axvline(12+8/60,color='.3',ls=':',lw=1)
d.legend(frameon=False,fontsize=8,loc='upper left')
e.plot(lags,med,color=blue,lw=1.3)
e.scatter([best],[med.min()],color=red,s=22,zorder=3)
e.annotate(f'{best:.3f} s',xy=(best,med.min()),xytext=(126.13,.017),arrowprops=dict(arrowstyle='->',lw=.8))
e.set(xlabel='Time added to original tags (s)',ylabel='Median residual (nT)',xlim=(126,131),yscale='log')
f.axhline(0,color='.65',lw=.8)
f.axhline(-128.4,color='.65',lw=.8,ls='--')
f.axvline(12+8/60,color='.3',ls=':',lw=1)
f.plot(check.seconds/3600,check.archive_s,'o',mfc='none',mec=red,ms=5,label='Archive flag')
f.plot(check.seconds/3600,check.pulse_s,'+',color=blue,ms=6,label='Sun-pulse status')
f.set(xlim=(0,24),xticks=np.arange(0,25,4),xlabel='Hour of day (UTC)',ylabel='Observed minus geometric (s)',ylim=(-155,40))
f.legend(frameon=False,fontsize=8,loc='center left')
for ax,title in zip(axs.flat,['(a) Field near rollover','(b) Five-minute residual medians','(c) Lag scan after 12:30 UTC','(d) Eclipse timing']):
    ax.set_title(title,loc='left',fontsize=10)
    ax.grid(axis='y',color='.90',lw=.5)
fig.savefig(ROOT/'figures/timing_19990130.pdf')

"""Generate frequency-response, variance and matched-control figures from analysis tables."""
from recovery_paths import ANALYSIS as HERE, FIGURES as FIG
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlesize':10,'axes.titlelocation':'left','pdf.fonttype':42,
                     'legend.fontsize':8,'legend.frameon':False})
blue,red,green='#155C8A','#BC4B1E','#007765'

def response():
    z=pd.read_csv(HERE/'frequency_response.csv')
    fig,axes=plt.subplots(2,2,figsize=(8.5,5.25),layout='constrained')
    a,b,c,d=axes.flat
    for ax in axes.flat:
        ax.grid(axis='y',color='.90',lw=.6)
    for name,color,label in [('counter',green,'Counter-rotating'),('linear',red,'Linear'),('co',blue,'Co-rotating')]:
        v=z[(z.polarization==name)&(z.range==1)&(z.phase_error_deg==0)&(z.amplitude_nT==1)]
        for ax in (a,b):
            ax.plot(v.frequency_Hz,v.gain,color=color,lw=1.35,label=label,
                    marker='.' if ax==b else None,ms=4)
        c.plot(v.frequency_Hz,v.ellipticity,color=color,lw=1.35,marker='.',ms=4)
    for ax in (a,b):
        ax.set(ylabel='Recovered amplitude / input',ylim=(-.05,1.08))
    a.set(xscale='log',xlim=(.005,4.5),title='(a) Processing response at 1 nT')
    a.set_xticks([.005,.02,.1,.2,1,4.5],labels=['0.005','0.02','0.1','0.2','1','4.5'])
    a.legend(loc='lower left')
    b.set(title='(b) Response near the spin frequency')
    c.set(title='(c) Polarization after processing',ylabel='Signed ellipticity',ylim=(-1.12,1.12))
    for ax in (b,c):
        ax.set_xlim(.175,.225)
        ax.axvline(.2,ls=':',lw=.85,color='.3')
    for amp,col in [(1,blue),(.1,green),(.03,red)]:
        v=z[(z.polarization=='co')&(z.phase_error_deg==0)&(z.amplitude_nT==amp)]
        for gain,ls in [(1,'-'),(2,'--')]:
            w=v[v.range==gain]
            d.plot(w.frequency_Hz,w.gain,color=col,lw=1,ls=ls,label=f'{amp} nT' if gain==1 else None)
    d.set(title='(d) Co-rotating signal at higher frequencies',xlim=(.3,4.5),ylabel='Recovered amplitude / input',ylim=(.973,1.033))
    d.legend(loc='upper left',ncol=3,columnspacing=1.1)
    for ax in axes.flat:
        ax.set_xlabel('Frequency (Hz)')
    fig.savefig(FIG/'frequency_response.pdf')
    plt.close(fig)


def eclipse_phase():
    pairs=pd.read_csv(HERE/'eclipse_phase_pairs.csv')
    profiles=pd.read_csv(HERE/'eclipse_phase_profiles.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(8.5,3.05),layout='constrained')
    a.axhline(0,color='.35',lw=.8)
    for label,marker,color,dx in [('Entry','o',blue,-.14),('Exit','s',red,.14)]:
        g=pairs[pairs['sample']==label]
        a.scatter(g.cycle+dx,g.difference,s=20,color=color,marker=marker,label=label,zorder=3)
    a.set(title='(a) Eclipse response by lunation',xlabel='Complete lunation',
          ylabel='Adjusted $Y$ offset change (nT)\nFull Moon minus new Moon',
          xticks=[1,3,6,9,12,15,18],xlim=(.4,18.6),ylim=(-.4,.3))
    for name,color,style,label in [('All minutes',blue,'o-','All accepted minutes'),
                                   ('Outside eclipse transitions',red,'s--','Eclipse transitions excluded')]:
        g=profiles[profiles['sample']==name].sort_values('phase_deg')
        # Repeat the sector centered on new Moon at the end of the phase axis.
        g=pd.concat([g,g.iloc[:1].assign(phase_deg=360)])
        if name=='All minutes':
            b.fill_between(g.phase_deg,g.q25,g.q75,color=color,alpha=.16,lw=0)
        b.plot(g.phase_deg,g['median'],style,color=color,lw=1.35,ms=4.5,
               mfc='none' if name!='All minutes' else color,label=label)
    b.set(title='(b) Field variability by lunar phase',xlabel='Lunar phase (degrees from new Moon)',
          ylabel='One-minute vector RMS (nT)',xticks=np.arange(0,361,60),xlim=(-5,365),ylim=(0,2))
    for ax in (a,b):
        ax.grid(axis='y',color='.90',lw=.6)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2 if ax==a else 1)
    fig.savefig(FIG/'eclipse_phase.pdf')
    plt.close(fig)


def variance():
    w=pd.read_csv(HERE/'variance_lunations.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(8.5,3.05),layout='constrained')
    for ax in (a,b):
        ax.grid(axis='y',color='.9')
        ax.set(xlabel='Complete lunation',xticks=[1,3,6,9,12,15,18],xlim=(.4,18.6))
    for name,col,lab in [('full',blue,'Full Moon'),('new',red,'New Moon')]:
        g=w[(w.sector==name)&(w.screen=='all')]
        r=w[(w.sector==name)&(w.screen=='range1')]
        for v,key,ls,desc in [(g,'rms','o-','9 Hz'),(g,'rms5','s--','5 s')]:
            a.plot(v.cycle,v[key],ls,color=col,ms=3,lw=1.15,label=f'{lab}, {desc}')
        for v,ls,desc in [(g,'o-','all'),(r,'s--','range 1')]:
            b.plot(v.cycle,v.lost_pct,ls,color=col,ms=3,lw=1.15,label=f'{lab}, {desc}')
    a.set(title='(a) Median one-minute variability',ylabel='Vector RMS (nT)',ylim=(0,None))
    b.set(title='(b) Variance removed by averaging',ylabel='Median fraction (%)',ylim=(0,80))
    for ax in (a,b):
        ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.21),columnspacing=1.1,handlelength=1.8)
    fig.savefig(FIG/'variance_loss.pdf')
    plt.close(fig)


def gradients():
    g=pd.read_csv(HERE/'gradient_tests.csv')
    g=g.loc[g.site.str.startswith('P')].copy()
    p=g.dropna(subset=['control_native']).copy()
    sites=pd.read_csv(HERE/'full_profile_sites.csv').set_index('site')
    sites=sites.loc[sites.index.str.startswith('P') & (sites.accepted>0)]
    assert len(g)==398 and len(sites)==67
    fig=plt.figure(figsize=(8.5,6.35),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1.1,1])
    a,b,c=fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    a.set(title='(a) Median reduction at each of 67 lunar magnetic anomalies',xlim=(-180,180),ylim=(-90,90),
          xlabel='East longitude (degrees)',ylabel='Latitude (degrees)',xticks=np.arange(-180,181,45),yticks=np.arange(-90,91,30))
    a.grid(color='.91',lw=.5)
    pts=a.scatter(sites.lon_deg_e,sites.lat_deg,s=50,c=sites.median_reduction_pct,cmap='viridis',
                  edgecolor='.16',lw=.5,zorder=3)
    fig.colorbar(pts,ax=a,pad=.02,label='Peak reduction (%)')
    for key,label,delta in [('P021','Abel',(28,-16)),('P065','Crozier',(22,20))]:
        r=sites.loc[key]
        a.annotate(label,(r.lon_deg_e,r.lat_deg),xytext=delta,textcoords='offset points',
                   arrowprops=dict(arrowstyle='-',lw=.8),bbox=dict(facecolor='white',edgecolor='none',pad=.5))
    for metric,col,lab in [('drop',blue,'Peak'),('p95',red,'95th percentile'),('smooth',green,'Peak after 9-sample smoothing')]:
        b.step(np.sort(g[metric]),np.arange(1,len(g)+1)/len(g),where='post',color=col,label=lab,lw=1.6)
    b.set(title='(b) All 398 crossings',xlabel='Gradient reduction (%)',ylabel='Cumulative fraction',ylim=(0,1.04))
    b.legend(loc='lower right')
    assert (p[['loss','control_loss']]>0).all().all()
    c.plot([.001,1.3],[.001,1.3],c='.35',ls='--',lw=1)
    c.scatter(p.control_loss,p.loss,color=blue,s=10,alpha=.55,edgecolors='none')
    c.set(xscale='log',yscale='log')
    c.set(title=f'(c) Absolute peak loss in {len(p)} pairs',xlabel='Weak-field control (nT/km)',ylabel='Anomaly (nT/km)',xlim=(.001,1.3),ylim=(.001,1.3))
    ticks=[.001,.01,.1,1]
    for axis in (c.xaxis,c.yaxis):
        axis.set_ticks(ticks,labels=[str(value) for value in ticks])
    for ax in (b,c):
        ax.grid(axis='y',color='.9',lw=.5)
    fig.savefig(FIG/'gradient_survey.pdf')
    plt.close(fig)
    # Report paired differences with resampling by date and, separately, by site.
    rows=[]
    for group in ('date','site'):
        for data,keys,label in [(p,['native','loss','drop','p95','smooth'],'paired'),
                                (g,['drop','p95','smooth'],'survey')]:
            values=data[keys].copy()
            if label=='paired':
                values-=data[['control_'+key for key in keys]].to_numpy()
            groups=[v.to_numpy() for _,v in values.groupby(data.utc.str[:10] if group=='date' else data.site)]
            rng=np.random.default_rng(20261226)
            draws=rng.integers(0,len(groups),size=(2000,len(groups)))
            bs=[np.median(np.concatenate([groups[i] for i in draw]),axis=0) for draw in draws]
            lower,upper=np.percentile(bs,[2.5,97.5],axis=0)
            for i,key in enumerate(keys):
                rows.append([label,group,len(groups),len(data),key,values[key].median(),lower[i],upper[i]])
    interval=pd.DataFrame(rows,columns='sample cluster clusters crossings metric median lower upper'.split())
    interval.to_csv(HERE/'gradient_intervals.csv',index=False,float_format='%.9g')
    print(interval.to_string(index=False))
    print(p[['p95','control_p95','smooth','control_smooth']].median())

if __name__=='__main__':
    response()
    eclipse_phase()
    variance()
    gradients()

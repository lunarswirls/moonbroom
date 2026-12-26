"""Replot the LP MAG spectral diagnostics from the small summary tables."""
from recovery_paths import ANALYSIS as HERE
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titlesize':10,'axes.titlelocation':'left','pdf.fonttype':42,
                     'legend.fontsize':8,'legend.frameon':False})
colors = ['#687274','#155C8A','#BC4B1E']
fig = plt.figure(figsize=(8.5,6.25),layout='constrained')
grid = fig.add_gridspec(2,2,height_ratios=[1.28,1],width_ratios=[.9,1.1])
a,b,c = fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
p = pd.read_csv(HERE/'spectral_psd.csv')
h = pd.read_csv(HERE/'spectral_harmonics.csv')
n = pd.read_csv(HERE/'spectral_field.csv')
for ax in (a,b,c):
    ax.grid(axis='y',color='.90',lw=.6)
    ax.set_axisbelow(True)
for g in [1,2,0]:
    z = p[p.gain==g]
    line = f'Range {g}' if g else 'Range 0 (two intervals)'
    if g:
        a.fill_between(z.freq_Hz,z.p25,z.p75,color=colors[g],alpha=.14,lw=0)
    a.plot(z.freq_Hz,z['median'],color=colors[g],lw=1.2 if g else .85,
           ls='-' if g else '--',label=line,zorder=3 if g else 2)
a.set(xscale='log',yscale='log',xlim=(1/60,4.5),ylim=(2e-5,35),
      xlabel='Frequency (Hz)',ylabel=r'Trace PSD (nT$^2$ Hz$^{-1}$)',
      title='(a) Quiet-interval magnetic spectra')
a.set_xticks([.02,.05,.1,.2,.4,.8,1.5,3,4.5],labels=['0.02','0.05','0.1','0.2','0.4','0.8','1.5','3','4.5'])
a.xaxis.set_minor_formatter(NullFormatter())
a.axvspan(3,4,color='#e7e2cd',alpha=.7,zorder=0)
a.text(3.43,.004,'3–4 Hz',fontsize=8,rotation=90,ha='center',va='center',color='#644f25')
for x,y,t in [(.2,14,r'$f_s$'),(.4,.42,r'$2f_s$')]:
    a.text(x,y,t,ha='center',va='bottom',fontsize=9)
a.legend(loc='upper right',ncol=1)
for g in [1,2]:
    r = h[(h.gain==g)&(h.k<=4)]
    quiet = r[r['sample']=='quiet']
    full = r[r['sample']=='all']
    x = quiet.k+(g-1.5)*.37
    b.bar(x,quiet.pct,width=.345,color=colors[g],label=f'Range {g}',alpha=.88)
    b.scatter(x,full.pct,marker='D',s=18,facecolors='white',edgecolors='.12',linewidths=.85,
              label='All intervals' if g==1 else None,zorder=3)
    v = n[(n.gain==g)&(n.windows>=100)]
    c.errorbar(v.median_field,v['median'],yerr=[v['median']-v.p25,v.p75-v['median']],
               color=colors[g],fmt='o' if g==1 else 's',ms=4,capsize=3,lw=1.1,label=f'Range {g}')
b.set(xlim=(.5,4.5),ylim=(0,105),xticks=[1,2,3,4],xlabel=r'Multiple of spin frequency $f_s$',
      ylabel='Intervals with excess power (%)',title='(b) Spectral peaks near spin harmonics')
b.legend(loc='upper right')
c.set(xlabel='Median field magnitude (nT)',ylabel=r'Noise estimate (pT Hz$^{-1/2}$)',
      title='(c) High-frequency background',xlim=(0,23),ylim=(3,31),xticks=[0,5,10,15,20])
c.legend(loc='upper right')
fig.savefig(HERE.parent/'figures/quiet_spectra.pdf')
fig.savefig(HERE.parent/'build/quiet_spectra.png',dpi=123)

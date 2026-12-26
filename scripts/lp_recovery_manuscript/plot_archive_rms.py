"""Plot the field-magnitude RMS comparison from the saved bin statistics."""
from recovery_paths import ANALYSIS as HERE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

data=pd.read_csv(HERE/'archive_rms_bins.csv')
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.titlesize':10,'axes.titlelocation':'left','pdf.fonttype':42,
                     'legend.fontsize':8,'legend.frameon':False})
fig,axes=plt.subplots(2,2,figsize=(8.5,5.75),sharex=True,sharey='row',layout='constrained')
blue,red='#155C8A','#BC4B1E'
for j,g in enumerate((1,2)):
    a,b=axes[:,j]
    for ax in (a,b):
        ax.set(xscale='log',xlim=(.009,9))
        ax.grid(axis='y',color='.90',lw=.6)
    a.set(yscale='log',ylim=(.009,10),title=f"({'ab'[j]})  Range {g}")
    a.plot([.01,9],[.01,9],ls=':',color='.25',label='Equal RMS')
    w=data[(data.gain==g)&(data['sample']=='all')]
    a.fill_between(w.arch,w.native_q25,w.native_q75,color=blue,alpha=.21,lw=0)
    a.plot(w.arch,w.native_median,'o-',color=blue,ms=3,lw=1.35,label='Released')
    a.legend(loc='upper left')
    b.set(title=f"({'cd'[j]})  Range {g}, matched neighbors",xlabel='Archived RMS (nT)',ylim=(-.165,.17))
    b.set_xticks([.01,.03,.1,.3,1,3],labels=['0.01','0.03','0.1','0.3','1','3'])
    b.axhline(0,color='.35',ls=':',lw=.9)
    w=data[(data.gain==g)&(data['sample']=='phase')]
    b.plot(w.arch,w.native_median,'o-',color=blue,ms=3,lw=1.35,label='Released')
    b.plot(w.arch,w.phase_residual_median,'s--',color=red,ms=3,lw=1.35,label='After harmonic subtraction')
    b.legend(loc='lower left')
axes[0,0].set_ylabel('Reconstructed RMS (nT)')
axes[1,0].set_ylabel('Median RMS difference (nT)')
fig.savefig(HERE.parent/'figures/archive_rms.pdf')

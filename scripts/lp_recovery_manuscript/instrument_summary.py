"""Summarize LP native transition diagnostics and generate the manuscript figure."""
from scipy.stats import spearmanr
import numpy as np
import pandas as pd
from instrument_events import CACHE, ROOT, norm


def load():
    switches, fields, phases, edges, offsets, totals = [], [], [], [], [], []
    for path in sorted(CACHE.glob('????????.npz')):
        day=int(path.stem)
        with np.load(path) as z:
            totals.append(z['totals'])
            if 'sw' in z:
                switches.append(np.c_[np.full(len(z['sw']),day),z['sw']])
                fields.append(z['bv'])
                phases.append(z['ph'])
            if 'ed' in z:
                edges.append(np.c_[np.full(len(z['ed']),day),z['ed']])
                temp=np.load(CACHE/f'temp_{day}.npy')
                offsets.append(np.concatenate([z['ev'],np.broadcast_to(temp[:,None,:],(len(temp),24,temp.shape[1]))],axis=2))
    print("Days, samples, changes, eligible, matched, geometric/flag edges:",len(totals),np.sum(totals,axis=0))
    sw=pd.DataFrame(np.vstack(switches),columns="day s control_s dest phase control_phase distance model old_model check".split())
    ed=pd.DataFrame(np.vstack(edges),columns="day s direction group_dt group gain model before after".split())
    e=ed.reset_index().pivot(index=['day','s','model'],columns='group',values='index').dropna().to_numpy(int)
    print("All eclipse windows:",ed.groupby(['direction','group','gain']).size())
    return sw,np.concatenate(fields).astype(float),np.concatenate(phases),ed.iloc[e[:,0]].reset_index(drop=True),np.concatenate(offsets)[e]


def interval(x,day):
    """Pointwise percentile CI for the pooled median, resampling whole UTC dates."""
    dates,k=np.unique(day,return_inverse=True)
    rng=np.random.default_rng(20261226)
    weights=rng.multinomial(len(dates),np.full(len(dates),1/len(dates)),size=2000).astype(np.int32)
    order=np.argsort(x)
    sorted_values=x[order]
    med=[]
    for block in np.array_split(weights,40):
        ranks=block[:,k[order]].cumsum(axis=1,dtype=np.int32)
        hi=(ranks<=ranks[:,[-1]]//2).sum(1)
        lo=(ranks<=(ranks[:,[-1]]-1)//2).sum(1)
        med.extend((sorted_values[hi]+sorted_values[lo])/2)
    return np.percentile(med,[2.5,97.5])


def spacecraft(v,phase):
    u=(v[...,0]+1j*v[...,1])*np.exp(-1j*np.deg2rad(phase.astype(float)))
    return np.stack([u.real,u.imag,v[...,2]],axis=-1)


def summarize():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator,FuncFormatter
    plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(7.35,6.85),layout='constrained')
    grid=fig.add_gridspec(3,2,height_ratios=[1,1,.76])
    axes=np.empty((2,2),dtype=object)
    for row in range(2):
        axes[row,0]=fig.add_subplot(grid[row,0])
        axes[row,1]=fig.add_subplot(grid[row,1],sharey=axes[row,0])
        axes[row,1].tick_params(labelleft=False)
    bottom=fig.add_subplot(grid[2,:])
    months=[]
    correlations=[]
    colors=['#146293','#be5429','#397858']
    sw,b,p,ed,w=load()
    assert len(list(CACHE.glob('????????.npz')))==566
    assert np.all(sw.check<.001) and np.isfinite(w[:,:,:,:9]).all()
    np.set_printoptions(precision=6,suppress=True)
    results=[]
    def record(group,quantity,x,day=None):
        low,high=interval(x,day) if day is not None else (np.nan,np.nan)
        results.append((group,quantity,len(x),np.median(x),low,high))
    for col,dest in enumerate((2,1)):
        mask=sw.dest==dest
        group=f"{3-dest} to {dest}"
        day=sw.day[mask].to_numpy()
        a=b[mask]
        # The forward diagnostic never reuses a preceding contaminated sample.
        diff=norm(np.diff(a[:,:,45:63],n=2,axis=2))
        middle=a[:,:,45]-(a[:,:,44]+a[:,:,46])/2
        step=(2*a[:,:,46]-a[:,:,47])-(2*a[:,:,44]-a[:,:,43])
        mid_sc=spacecraft(middle,p[mask,:,0])
        step_sc=spacecraft(step,p[mask,:,0])
        print(group,len(day),len(np.unique(day)),'max check error',sw.check[mask].max())
        for i,name in enumerate(('event','control')):
            record(group,name+'_midpoint_nT',norm(middle[:,i]),day)
            for k,axis in enumerate('XYZ'):
                record(group,name+'_abs_'+axis+'_nT',abs(mid_sc[:,i,k]))
                record(group,name+'_step_'+axis+'_nT',step_sc[:,i,k])
            for j in [0,1,2,10]:
                record(group,name+f'_D{j}_nT',diff[:,i,j])
            record(group,name+'_D1_minus_D10_nT',diff[:,i,1]-diff[:,i,10],day if i==0 else None)
        record(group,'D1_minus_matched_nT',diff[:,0,1]-diff[:,1,1],day)
        record(group,'D0_minus_matched_nT',diff[:,0,0]-diff[:,1,0],day)
        record(group,'D1_D10_double_difference_nT',diff[:,0,1]-diff[:,0,10]-diff[:,1,1]+diff[:,1,10],day)
        record(group,'mean45_impact_nT',norm(middle[:,0])/45)
        for n in (2,4,8,16):
            weights=np.linalg.pinv(np.c_[np.ones(n),np.arange(n)+1])[0]
            zstep=(a[:,:,46:46+n,2]-a[:,:,44:44-n:-1,2])@weights
            record(group,f'paired_step_Z_{n}_nT',zstep[:,0]-zstep[:,1],day if n==2 else None)
        for k in range(12):
            sel=(sw.phase[mask].to_numpy()//30)==k
            record(group,f'phase_{k*30:03d}_midpoint_nT',norm(middle[sel,0]))
        ax=axes[0,col]
        ax.set_title(f"({'ab'[col]})  Range {3-dest} to {dest}  ($n={len(day):,}$)",loc='left',fontsize=10)
        ax.set_yscale('log')
        ax.set_ylim(.24,3.8)
        ax.yaxis.set_major_locator(FixedLocator([.3,.5,1,2,3]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
        ax.minorticks_off()
        ax.plot(np.median(diff[:,0],axis=0),'o-',color=colors[0],ms=4,lw=1.5,label='Range change')
        ax.plot(np.median(diff[:,1],axis=0),'s--',color=colors[1],ms=3,lw=1.1,label='Matched frame')
        ax.set_xticks([0,1,3,5,7,9,11,13,15])
        ax.set_xlabel('Sample index in frame')
        ax.grid(axis='y',alpha=.25)
    axes[0,0].set_ylabel('Median prediction error (nT)')
    for col,direction in enumerate((1,-1)):
        mask=ed.direction==direction
        y=w[mask]
        day=ed.day[mask].to_numpy()
        group=['Entry','Exit'][col]
        print(group,len(day),len(np.unique(day)))
        record(group,'absolute_timing_difference_s',abs(ed.group_dt[mask].to_numpy()))
        record(group,'five_second_leakage_fraction',y[:,0,:,8].ravel())
        def change(cols):
            return np.median(y[:,:,15:,cols],axis=2)-np.median(y[:,:,:9,cols],axis=2)
        delta=change(slice(0,2))
        for k,axis in enumerate('XY'):
            for j,name in enumerate(('event','earlier','later')):
                record(group,name+'_'+axis+'_nT',delta[:,j,k])
            for gain in [1,2]:
                record(group,f'range{gain}_'+axis+'_nT',delta[ed.gain[mask].to_numpy()==gain,0,k])
            record(group,'contrast_'+axis+'_nT',delta[:,0,k]-delta[:,1:,k].mean(1),day)
            record(group,'uniform_'+axis+'_nT',change(slice(6,8))[:,0,k])
            record(group,'applied_'+axis+'_nT',change(slice(3,5))[:,0,k])
            record(group,'quiet_'+axis+'_nT',delta[np.median(y[:,0,:,2],axis=1)<.1,0,k])
        contrast=delta[:,0,1]-delta[:,1:,1].mean(1)
        thermal=y[:,:,0,9:11]
        assert np.isfinite(thermal).all()
        tempdiff=thermal[:,:,1]-thermal[:,:,0]
        tempnet=tempdiff[:,0]-tempdiff[:,1:].mean(1)
        record(group,'temperature_change_degC',tempdiff[:,0])
        record(group,'temperature_contrast_degC',tempnet)
        correlations.append((group,'temperature_degC',len(contrast),np.median(tempnet),spearmanr(contrast,tempnet).statistic))
        for index,name in [(11,'load_A'),(12,'solar_array_A'),(15,'battery_A'),(16,'structure_A')]:
            change_current=y[:,:,0,index+2]-y[:,:,0,index]
            net=change_current[:,0]-change_current[:,1:].mean(1)
            corr=spearmanr(contrast,net).statistic if np.ptp(net)>0 else np.nan
            correlations.append((group,name,len(net),np.median(net),corr))
        month=day.astype(int)//100
        for mo in sorted(set(month)):
            sel=month==mo
            g1=sel&(ed.gain[mask].to_numpy()==1)
            lo,hi=interval(contrast[sel],day[sel])
            months.append([group,mo,sel.sum(),len(set(day[sel])),np.median(contrast[sel]),lo,hi,
                           np.median(contrast[g1]),np.median(tempnet[sel])])
        ax=axes[1,col]
        t=np.arange(-115,120,10)
        ax.set_title(f"({'cd'[col]})  Eclipse {group.lower()}  ($n={len(day):,}$)",loc='left',fontsize=10)
        ax.axvline(0,color='.35',ls=':',lw=1)
        ax.axhline(0,color='.7',lw=.7)
        shift=y[:,:,:,1]-np.median(y[:,:,:9,1],axis=2)[:,:,None]
        for j,label in enumerate(['Crossing','Sunlit control','Shadow control']):
            i=[0,1,2][j] if direction==1 else [0,2,1][j]
            ax.plot(t,np.median(shift[:,i],axis=0),color=colors[j],ls=['-','--','-.'][j],lw=1.8 if j==0 else 1.3,label=label)
        ax.set_xlim(-120,120)
        ax.set_xticks([-120,-60,0,60,120])
        ax.set_xlabel('Time from epoch (s)')
        ax.grid(axis='y',alpha=.2)
    axes[1,0].set_ylabel('Median change in fitted\n$Y$ offset (nT)')
    axes[1,0].set_ylim(-.085,.125)
    pd.DataFrame(correlations,columns='group monitor n median_contrast spearman_Y'.split()).to_csv(
        ROOT/'analysis/eclipse_housekeeping.csv',index=False,float_format='%.8g')
    monthly=pd.DataFrame(months,columns='group month crossings dates y_nT ci025 ci975 range1_y_nT temperature_degC'.split())
    monthly.to_csv(ROOT/'analysis/eclipse_monthly.csv',index=False,float_format='%.8g')
    bottom.set_title('(e)  Monthly offset changes relative to controls',loc='left',fontsize=10)
    bottom.axhline(0,color='.55',lw=.8)
    bottom.axvline(11.5,color='.65',ls=':',lw=.8)
    for i,group in enumerate(['Entry','Exit']):
        frame=monthly[monthly.group==group]
        x=np.arange(len(frame))+(i-.5)*.24
        bottom.errorbar(x,frame.y_nT,yerr=[frame.y_nT-frame.ci025,frame.ci975-frame.y_nT],
                        fmt=['o','s'][i],ms=4,color=colors[i],lw=1,capsize=1.8,label=group)
    bottom.set_xticks(np.arange(0,19,2),['Jan\n1998','Mar','May','Jul','Sep','Nov','Jan\n1999','Mar','May','Jul'])
    bottom.set_ylabel('Adjusted change\nin $Y$ (nT)')
    bottom.set_yticks([-.3,-.15,0,.15,.3])
    bottom.set_ylim(-.39,.38)
    bottom.grid(axis='y',alpha=.2)
    for ax in (axes[0,1],axes[1,1],bottom):
        ax.legend(frameon=False,fontsize=8,loc='center left',bbox_to_anchor=(1,.5),
                  borderaxespad=1.2,borderpad=0)
    fig.savefig(ROOT/'figures/instrument_events.pdf',bbox_inches='tight')
    fig.savefig(ROOT/'build/instrument_events.png',dpi=180,bbox_inches='tight')
    summary=pd.DataFrame(results,columns=['group','metric','n','median','ci025','ci975'])
    summary.to_csv(ROOT/'analysis/instrument_summary.csv',index=False,float_format='%.8g')
    print(summary[~summary.metric.str.contains('phase')].to_string(index=False))


if __name__=='__main__':
    summarize()

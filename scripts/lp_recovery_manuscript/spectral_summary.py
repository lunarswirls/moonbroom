"""Summarize LP flight spectra. Run after quiet_spectra.py with the same environment."""
import numpy as np
import pandas as pd
from quiet_spectra import ROOT, CACHE, FREQ
OUT = ROOT/'analysis'
EDGES = [0,2,5,7.5,10,12.5,15,20,25,np.inf]
K = np.arange(1,21)


def ratio(trace, fs, orders):
    # Contrast a three-bin band with two three-bin flanks, leaving guard bins.
    j = np.rint(fs[:,None]*orders/FREQ[1]).astype(int)
    assert j.min()>5 and j.max()+5 < trace.shape[1]-1
    def band(offsets):
        return sum(trace[np.arange(len(fs))[:,None], j+k] for k in offsets)/len(offsets)
    return band([-1,0,1])/band([-5,-4,-3,3,4,5])


def noise(psd, fs, low=3, high=4, guard=2):
    ix = (FREQ>=low)&(FREQ<high)
    f = FREQ[ix]
    delta = abs(f-np.rint(f/fs[:,None])*fs[:,None])
    mask = delta > guard*FREQ[1]
    assert mask.sum(axis=1).min()>10
    mean = np.einsum('ijk,ij->ik',psd[:,ix,:],mask)/mask.sum(axis=1)[:,None]
    return np.sqrt(mean.mean(axis=1))*1000


def load_data():
    manifest = pd.read_csv(CACHE/'manifest.csv')
    frames, stats = [], []
    for day, n in manifest.itertuples(index=False):
        if not n:
            continue
        with np.load(CACHE/f'{day}.npz') as c:
            z = pd.DataFrame({k:c[k] for k in c.files if k!='psd'})
            assert len(z)==n
            p = c['psd'].astype(float)
        z['day'] = day
        fs = z.spin.to_numpy()
        z['noise'] = noise(p,fs)
        z['wide_mask'] = noise(p,fs,guard=3)
        z['lower_band'] = noise(p,fs,low=2.5,high=3.5)
        trace = p.sum(axis=2)
        # Integrated narrow-band vector RMS, including any ambient signal.
        for k in (1,2):
            bins = np.rint(k*fs/FREQ[1]).astype(int)[:,None]+np.arange(-1,2)
            axes = p[np.arange(n)[:,None],bins].sum(axis=1)*FREQ[1]
            z[f'rms{k}'] = np.sqrt(axes.sum(axis=1))
            z[f'axial{k}'] = axes[:,2]/axes.sum(axis=1)
        stats.append((trace.astype('float32'),ratio(trace,fs,K),ratio(trace,fs,K+.5)))
        frames.append(z)
    z = pd.concat(frames,ignore_index=True)
    z['quiet'] = z.rms <= z.groupby('gain').rms.transform('quantile',q=.25)
    z['field'] = pd.cut(z.mag,EDGES,right=False,labels=False)
    return (z, *(np.concatenate(v) for v in zip(*stats)))


def summarize(z, spec, ratios, control):
    assert np.isfinite(ratios).all() and np.isfinite(control).all()
    spectra, counts, tones, fields = [], [], [], []
    for g, all_g in z.groupby('gain'):
        quiet = all_g[all_g.quiet]
        m = np.quantile(spec[quiet.index],[.25,.5,.75],axis=0)
        spectra.append(pd.DataFrame(dict(gain=g,freq_Hz=FREQ[1:],p25=m[0,1:],
                                        median=m[1,1:],p75=m[2,1:])))
        for name, a in [('quiet',quiet),('all',all_g),
                        ('decile',all_g[all_g.rms<=all_g.rms.quantile(.1)]),
                        ('common',all_g[all_g.rms<=.5]),
                        ('low_jitter',quiet[quiet.err<=.002])]:
            if a.empty:
                continue
            r, off = ratios[a.index], control[a.index]
            x = dict(gain=g,sample=name,windows=len(a),dates=a.day.nunique(),
                     max_rms=a.rms.max(),spin_min=a.spin.min(),spin_max=a.spin.max(),
                     mag=a.mag.median(),p25=a.noise.quantile(.25),median=a.noise.median(),
                     p75=a.noise.quantile(.75),wide_mask=a.wide_mask.median(),
                     lower_band=a.lower_band.median(),day_median=a.groupby('day').noise.median().median())
            counts.append(x)
            for i,k in enumerate(K):
                tones.append(dict(gain=g,sample=name,k=k,windows=len(a),
                                  band_rms_nT=a[f'rms{k}'].median() if k<=2 else np.nan,
                                  axial_fraction=a[f'axial{k}'].median() if k<=2 else np.nan,
                                  median_ratio=np.median(r[:,i]),p95=np.quantile(r[:,i],.95),
                                  above4=(r[:,i]>=4).sum(),pct=100*(r[:,i]>=4).mean(),
                                  off_median=np.median(off[:,i]),off_above4=(off[:,i]>=4).sum(),
                                  off_pct=100*(off[:,i]>=4).mean()))
        for j, a in quiet.groupby('field'):
            fields.append(dict(gain=g,lo=EDGES[j],hi=EDGES[j+1],windows=len(a),dates=a.day.nunique(),
                               median_field=a.mag.median(),p25=a.noise.quantile(.25),
                               median=a.noise.median(),p75=a.noise.quantile(.75),
                               day_median=a.groupby('day').noise.median().median(),
                               wide_mask=a.wide_mask.median(),lower_band=a.lower_band.median()))
    for key, df in [('psd',pd.concat(spectra)),('summary',pd.DataFrame(counts)),
                    ('harmonics',pd.DataFrame(tones)),('field',pd.DataFrame(fields))]:
        df.to_csv(OUT/f'spectral_{key}.csv',index=False,float_format='%.9g')
    z.to_csv(CACHE/'blocks.csv.gz',index=False)
    print(pd.DataFrame(counts).round(4).to_string(index=False))
    print(pd.DataFrame(fields).round(3).to_string(index=False))
    print(pd.DataFrame(tones).query("sample=='quiet' and gain>0").round(3).to_string(index=False))


if __name__ == '__main__':
    summarize(*load_data())

"""Pair LP eclipse offset changes and minute variability by lunar phase and lunation."""
from recovery_paths import MOONBROOM
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import spiceypy as spice
from scipy.stats import binomtest
from instrument_events import ROOT, CACHE, edges

OUT=ROOT/'analysis'
TMP=ROOT/'build'


def crossing_times(day):
    return [(day,t,sign) for t,sign,dt in edges(day)]


def times():
    output=TMP/'geometric_eclipse_times.csv'
    if not output.exists():
        days=sorted(p.stem for p in CACHE.glob('????????.npz'))
        assert len(days)==566
        with ProcessPoolExecutor(max_workers=4) as pool:
            z=pd.DataFrame([x for chunk in pool.map(crossing_times,days) for x in chunk],
                           columns=['day','s','direction'])
        assert len(z)==10191
        z.to_csv(output,index=False)
    z=pd.read_csv(output)
    z['utc']=pd.to_datetime(z.day.astype(str),format='%Y%m%d')+pd.to_timedelta(z.s,unit='s')
    return z.sort_values('utc').reset_index(drop=True)


def fitted():
    records=[]
    for p in sorted(CACHE.glob('????????.npz')):
        with np.load(p) as data:
            if 'ed' not in data:
                continue
            frame=pd.DataFrame(data['ed'],columns='s direction dt group gain model before after'.split())
            frame['day']=int(p.stem)
            y=data['ev'][:,:,1]
            frame['change']=np.median(y[:,15:],axis=1)-np.median(y[:,:9],axis=1)
            records.append(frame)
    z=pd.concat(records).pivot(index=['day','s','model','direction','gain'],columns='group',values='change').dropna()
    z['delta_y']=z[0]-(z[1]+z[2])/2
    z=z.reset_index()
    assert len(z)==4275
    z['utc']=pd.to_datetime(z.day.astype(str),format='%Y%m%d')+pd.to_timedelta(z.s,unit='s')
    return z


def phases(t):
    for name in ['de440s.bsp','naif0012.tls']:
        spice.furnsh(str(MOONBROOM/'spice_kernels'/name))
    et=np.array([spice.str2et(s) for s in t.dt.strftime('%Y-%m-%dT%H:%M:%S.%f')])
    moon,sun=[np.asarray(spice.spkpos(body,et,'ECLIPJ2000','NONE','EARTH')[0]) for body in ('MOON','SUN')]
    return np.degrees(np.arctan2(moon[:,1],moon[:,0])-np.arctan2(sun[:,1],sun[:,0]))%360


def main():
    edge=times()
    e=fitted()
    assert len(edge)==10191
    assert e.utc.isin(edge.utc).all()
    e['phase']=phases(e.utc)
    w=pd.read_csv(TMP/'variance_minutes.csv.gz',parse_dates=['utc']).astype({'utc':'datetime64[ns]'}).sort_values('utc')
    # Assign events to the same cycles as the minute series, including near phase wraps.
    combined=pd.concat([w[['utc','phase']],e[['utc','phase']]],ignore_index=True).sort_values('utc')
    combined['cycle']=np.r_[0,np.cumsum(np.diff(combined.phase)<-180)]
    cycle=combined.sort_index().cycle.to_numpy()
    w['cycle'],e['cycle']=cycle[:len(w)],cycle[len(w):]
    w=w[w.cycle.between(1,18)].copy()
    e=e[e.cycle.between(1,18)].copy()
    assert len(w)==401648 and combined.cycle.max()==19
    # A minute must be wholly outside +/-120 s of each corroborated shadow transition.
    d=pd.merge_asof(w[['utc']],edge[['utc']].rename(columns={'utc':'edge'}),left_on='utc',right_on='edge',direction='nearest')
    far=w[(d.utc-d.edge).dt.total_seconds().abs().to_numpy()>150]
    samples=[('All minutes',w,'rms'),('Outside eclipse transitions',far,'rms')]
    for sign,label in [(1,'Entry'),(-1,'Exit')]:
        sub=e[e.direction==sign]
        samples.extend([(label,sub,'delta_y'),(label+' range 1',sub[sub.gain==1],'delta_y')])
    profiles=[]
    pairs=[]
    for name,data,key in samples:
        angle=np.floor(((data.phase+15)%360)/30).astype(int)*30
        bysector=data.groupby(['cycle',angle])[key].agg(['size','median'])
        bysector=bysector[bysector['size']>=5]
        for x,g in bysector.groupby(level=1):
            profiles.append([name,x,len(g),g['size'].sum(),*g['median'].quantile([.25,.5,.75])])
        pair=bysector['median'].unstack()[[180,0]].dropna()
        pair.columns=['full','new']
        pair['difference']=pair.full-pair.new
        pair['sample']=name
        pairs.append(pair.reset_index())
        print(name,len(data),len(pair),pair.median(numeric_only=True).to_dict(),(pair.difference<0).sum(),binomtest(int((pair.difference<0).sum()),len(pair)).pvalue)
    reference=pd.read_csv(OUT/'variance_lunations.csv')
    for sector in ('full','new'):
        med=reference[(reference.screen=='all')&(reference.sector==sector)].sort_values('cycle')
        np.testing.assert_allclose(pairs[0][sector],med.rms,atol=1e-8,rtol=0)
    p=pd.DataFrame(profiles,columns='sample phase_deg cycles n q25 median q75'.split())
    print(p.to_string(index=False))
    pd.concat(pairs).to_csv(OUT/'eclipse_phase_pairs.csv',index=False,float_format='%.9g')
    p.to_csv(OUT/'eclipse_phase_profiles.csv',index=False,float_format='%.9g')


if __name__=='__main__':
    main()

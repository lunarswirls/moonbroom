"""Match MAG digital subcom temperature and spacecraft current monitors to native LP eclipse epochs."""
from recovery_paths import LEVEL0 as archive
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cdflib
from instrument_events import BUNDLE,CACHE

sources=defaultdict(list)
for path in archive.glob('lp_*/merged/*/[mM]*.[bB]'):
    sources[path.name.lower()].append(path)


def process(path):
    day=path.stem
    with np.load(path) as z:
        if 'ed' not in z:
            return 0
        events=z['ed']
    c=cdflib.CDF(BUNDLE/f'data/mag_9hz_pcal/{day[:4]}/lp_pcal_mag-9hz_{day}_v01.cdf')
    zero=cdflib.cdfepoch.compute_tt2000([int(day[:4]),int(day[4:6]),int(day[6:]),0,0,0,0,0,0])
    idx=c.varget('source_sample_index')
    i=np.where((idx==0)&(c.varget('calibration_valid')==1))[0]
    files=c.varget('source_file_index')[i]
    rec=c.varget('source_record_index')[i]
    names=c.varget('source_file_name')
    t=(c.varget('Epoch')[i]-zero)*1e-9
    counts=c.varget('counts_signed')[i]
    gain=c.varget('range')[i]
    parts=[]
    currents=[]
    for f in np.unique(files):
        candidates=sources[names[f].strip().lower()]
        if len(candidates)!=1:
            continue
        selected=files==f
        src=candidates[0]
        n=src.stat().st_size//472
        data=np.memmap(src,dtype='u1',mode='r',shape=(n,472))[rec[selected]]
        # Verify zero-based source links against the packed sample and range.
        assert np.all((data[:,290].astype(int)|((data[:,291].astype(int)&15)<<8))-2048==counts[selected,0]),(day,src)
        assert np.all((data[:,289]&7)==gain[selected]),(day,src)
        mf=(data[:,8].astype(int)-1)%16
        # Engineering words 36/37 use the spacecraft minor frame, whereas
        # the MAG/ER packet reports the preceding frame number.
        for slot in [0,1]:
            chosen=(data[:,8]%8==slot)
            tc=t[selected][chosen]+4-1/36
            load=data[chosen,45]*.058-9.57*slot
            array=data[chosen,46]*(.05 if slot else .0593)-6.25*slot
            currents.append(np.c_[tc,np.full(len(tc),slot),load,array])
        good=(mf==6)&(data[:,289]>>4==6)
        # One 32 s major frame. Word 6 carries digital subcom byte 12.
        # Timestamp is major-frame start, not the transmission of word 6.
        value=data[good,287].astype(float)-128
        temp=9.46+value*(.332+value*(5.98e-5+4.4e-6*value))
        parts.append(np.c_[t[selected][good]+4-1/36-12,temp])
    samples=np.vstack(parts) if parts else np.empty((0,2))
    power=np.vstack(currents) if currents else np.empty((0,4))
    info=[]
    for epoch,direction,dt,group,*_ in events:
        center=epoch+[0,-300,300][int(group)]
        a=samples[:,0]-center
        before=samples[(a>=-120)&(a<-30),1]
        after=samples[(a>=30)&(a<120),1]
        row=[np.median(before) if len(before)>=2 else np.nan,np.median(after) if len(after)>=2 else np.nan]
        for slot in [0,1]:
            times=power[:,0]-center
            for lo,hi in [(-120,-30),(30,120)]:
                series=power[(power[:,1]==slot)&(times>=lo)&(times<hi),2:]
                row.extend(np.median(series,axis=0) if len(series)>=3 else [np.nan,np.nan])
        info.append(row)
    np.save(CACHE/f'temp_{day}.npy',np.array(info))
    return len(info)


if __name__=='__main__':
    print('indexed',len(sources),'sources',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        print(sum(pool.map(process,sorted(CACHE.glob('????????.npz')))))

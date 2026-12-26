"""Flight spectra of quality-selected LP MAG data. Run extraction before spectral_summary.py."""
from recovery_paths import ROOT, DATA as BUNDLE_DATA
from concurrent.futures import ProcessPoolExecutor
import os
import cdflib
import numpy as np
from scipy.signal import welch

DATA = BUNDLE_DATA / "mag_9hz_pcal"
CACHE = ROOT/"build"/"spectra_v01"
FS, N, L = 9, 1080, 540
FREQ = np.fft.rfftfreq(L, 1/FS)


def compute(b):
    """Three half-overlapping, linearly detrended Hann records. Input [block,time,axis]."""
    f, p = welch(b, fs=FS, window='hann', nperseg=L, noverlap=L//2, axis=1,
                 detrend='linear', scaling='density', return_onesided=True)
    np.testing.assert_allclose(f, FREQ)
    return p


def day(path):
    c = cdflib.CDF(path)
    t = c.varget("Epoch")
    good = (c.varget("calibration_valid")==1) & (c.varget("quality_flags")==0)
    if not good.any():
        return 0
    gain, model, spin = [c.varget(k) for k in ("range","model_index","spin_period")]
    dt = np.diff(t) * 1e-9
    link = (good[1:] & good[:-1] & (np.diff(gain)==0) & (np.diff(model)==0)
            & (dt >= .105) & (dt <= .117))
    starts = np.flatnonzero(link & ~np.r_[False,link[:-1]])
    stops = 2+np.flatnonzero(link & ~np.r_[link[1:],False])
    n = (stops-starts)//N
    if not n.sum():
        return 0
    first = np.repeat(starts,n) + N*(np.arange(n.sum())-np.repeat(n.cumsum()-n,n))
    ix = first[:,None] + np.arange(N)
    # No interpolation across missing data or between clock segments.
    err = np.max(abs((t[ix]-t[first,None])*1e-9 - np.arange(N)/FS),axis=1)
    use = err <= .020
    ix, first = ix[use], first[use]
    if not len(ix):
        return 0
    assert good[ix].all() and not np.ptp(gain[ix],axis=1).any() and not np.ptp(model[ix],axis=1).any()
    b = c.varget("B_SCD")[ix].astype(float)
    assert np.isfinite(b).all() and np.max(np.abs(b)) < 1e4
    periods = spin[ix].astype(float)
    assert np.all((periods>0) & (periods<10))
    fs = 1/np.median(periods,axis=1)
    five = b.reshape(len(ix),24,45,3).mean(axis=2)
    rms = np.sqrt(five.var(axis=1).sum(axis=1))
    mag = np.median(np.linalg.norm(b,axis=2),axis=1)
    p = compute(b)
    np.savez(CACHE/(path.stem.split('_')[3]+'.npz'), first=first, epoch=t[first],
             gain=gain[first], model=model[first], rms=rms, mag=mag, spin=fs,
             drift=np.ptp(1/periods,axis=1), err=err[use], psd=p.astype('float32'))
    return len(first)


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    paths = sorted(DATA.glob('*/lp*_v01.cdf'))
    assert len(paths)==566
    # The manifest lists only successful extractions from this run.
    with ProcessPoolExecutor(int(os.getenv('LP_WORKERS','4'))) as pool:
        counts = []
        for i,k in enumerate(pool.map(day,paths)):
            counts.append(k)
            if i%40==0:
                print(i+1, sum(counts),flush=True)
    (CACHE/'manifest.csv').write_text('date,blocks\n'+''.join(
        f"{p.stem.split('_')[3]},{n}\n" for p,n in zip(paths,counts)))
    print('Days, blocks:',np.count_nonzero(counts),sum(counts))

"""Paired synthetic injections through Moonbroom's production MAG offset and vector routines.

Use the Moonbroom checkout on PYTHONPATH or an editable installation.
Integer Fourier bins in 600 s avoid leakage between the two injected senses.
"""
from recovery_paths import ANALYSIS as OUT
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import numpy as np
import pandas as pd
from synthetic_mag import bank, simulate, fit, phase, t
from moonbroom.native_mag import fit_mag_spin_offsets, calibrate_mag_9hz

# Logarithmic background, closely sampled first two spin harmonics, selected frequencies.
BINS = np.unique(np.r_[np.rint(np.geomspace(3,2699,57)), np.arange(96,145),
                      np.arange(230,251,2), [30,60,90,150,180,300,600,1200,1800,2400,2640]]).astype(int)


def sweep(job):
    gain, error, amplitude, pol, bins = job
    model, coeff, template = MODELS[gain]
    raw = template.copy()
    raw['spin_phase_deg'] += error
    xy = 5+3j + 2*np.exp(2j*np.pi*t/120)
    noise = np.random.default_rng(12).standard_normal((len(t),3))[:,:2]

    def recover(injection):
        uv = (xy+injection)*np.exp(-1j*phase)/(model.a+1j*model.b) + 10-15j
        counts = np.rint(np.column_stack([uv.real,uv.imag])+noise).astype(int)
        assert np.max(abs(counts)) < 2047
        raw['bx_signed'],raw['by_signed'] = counts.T
        field = calibrate_mag_9hz(raw,coeff,offsets=fit_mag_spin_offsets(raw))
        assert field.calibration_valid.all()
        return field.Bx_SCD.to_numpy()+1j*field.By_SCD.to_numpy()

    baseline = recover(0)
    rows = []
    for k in bins:
        f = k/600
        e = np.exp(2j*np.pi*f*t)
        signal = amplitude * {'co':e, 'counter':e.conj(), 'linear':e.real}[pol]
        observed = recover(signal)-baseline
        plus = np.mean(observed*e.conj())/amplitude
        minus = np.mean(observed*e)/amplitude
        target = {'co':plus, 'counter':minus.conjugate(), 'linear':plus+minus.conjugate()}[pol]
        # Phase is temporal, signed ellipticity is positive for co-rotation.
        total = abs(plus)+abs(minus)
        rows.append((gain,amplitude,error,pol,k,f,abs(target),
                     np.angle(target,deg=True) if abs(target)>=.05 else np.nan,
                     abs(plus),abs(minus),(abs(plus)-abs(minus))/total if total>=.05 else np.nan,
                     np.sqrt(np.mean(abs(observed-signal)**2))))
    return rows


def setup():
    global MODELS
    MODELS={}
    for m in bank[bank.cohort=='1998_11'].itertuples():
        MODELS[m.range]=(m,fit(m),simulate(m,12,.5,12)[0])


if __name__ == '__main__':
    jobs = [(g,delta,a,p,section)
            for g,p in product([1,2],['co','counter','linear'])
            for delta,a in [(0,1.),(0,.1),(0,.03),(1,1.),(8,1.)]
            for section in np.array_split(BINS,4)]
    results = []
    with ProcessPoolExecutor(max_workers=4,initializer=setup) as pool:
        for i,chunk in enumerate(pool.map(sweep,jobs)):
            results.extend(chunk)
            if i%10==0:
                print(i,len(results),flush=True)
    data = pd.DataFrame(results,columns='range amplitude_nT phase_error_deg polarization bin frequency_Hz gain phase_deg co_gain counter_gain ellipticity rms_error_nT'.split())
    assert len(data)==30*len(BINS) and data.gain.notna().all()
    data.to_csv(OUT/'frequency_response.csv',index=False,float_format='%.10g')
    print(len(data),len(BINS))

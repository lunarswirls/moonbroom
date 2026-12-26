"""Run with Moonbroom on PYTHONPATH and its November 1998 coefficient bank."""
from recovery_paths import MOONBROOM
import numpy as np
import pandas as pd
from moonbroom.mager import decode_realtime_mag_frames
from moonbroom.native_mag import fit_mag_spin_offsets, correct_mag_spin_offsets, calibrate_mag_9hz
from moonbroom.archive_calibration import mag_fixed_reference_windows, fit_mag_archive_calibration

bank = pd.read_csv(MOONBROOM/"calibration/mag_models.csv")
t = (np.arange(5400)+.25)/9
phase = 2*np.pi*t/5


def simulate(model, day, frequency, seed):
    start = pd.Timestamp(f"1998-11-{day}", tz="UTC")
    xy = 5+3j + 2*np.exp(2j*np.pi*t/120) + np.exp(2j*np.pi*frequency*t)
    z = 2+np.sin(2*np.pi*t/60)
    truth = np.column_stack([xy.real, xy.imag, z])
    uv = xy*np.exp(-1j*phase)/(model.a+1j*model.b) + 10-15j
    counts = np.column_stack([uv.real, uv.imag, (z-model.oz)/model.gz])
    counts = np.rint(counts+np.random.default_rng(seed).standard_normal(counts.shape)).astype(int)
    assert abs(counts).max()<2047
    a, b = (counts.reshape(-1,2)+2048).T
    packed = np.column_stack([a & 255, (a>>8) | ((b&15)<<4), b>>4]).astype("uint8").reshape(-1,81)
    frame = np.arange(len(packed))
    payload = np.zeros((len(frame),168), dtype="uint8")
    payload[:,3] = 16*(frame%16)+model.range
    payload[:,4:85] = packed
    frames = pd.DataFrame(dict(header_valid=True, mag_er=list(map(bytes,payload)), vcdu=frame+1,
                               frame_clock_s=2*frame+4, frame_utc=start+pd.to_timedelta(2*frame+4,unit="s"),
                               record_index=frame, source_file="synthetic"))
    raw = decode_realtime_mag_frames(frames)
    np.testing.assert_array_equal(raw[["bx_signed","by_signed","bz_signed"]], counts)
    np.testing.assert_allclose(raw.clock_s,t)
    raw["spin_phase_valid"] = True
    raw["spin_phase_deg"] = np.degrees(phase)%360
    return raw, truth, start


def fit(model):
    raw, truth, start = simulate(model,10,.5,10)
    corrected = correct_mag_spin_offsets(raw,fit_mag_spin_offsets(raw))
    refs = pd.DataFrame(truth.reshape(-1,45,3).mean(axis=1),columns=["reference_b"+a for a in "xyz"])
    refs["utc"] = start+pd.to_timedelta(np.arange(120)*5+4.5,unit="s")
    windows = mag_fixed_reference_windows(corrected,refs,time_offset_s=-2)
    result = fit_mag_archive_calibration(windows,valid_from=model.valid_from,valid_to=model.valid_to,
                                         source="synthetic",fit_xy_offsets=False)
    assert result.fit_valid.all() and len(result)==1
    print("training windows",result.n_windows.iloc[0])
    return result


def rms(x):
    return np.sqrt(np.mean(np.sum(x*x,axis=1)))


if __name__ == "__main__":
    for model in bank[bank.cohort=="1998_11"].itertuples():
        coeff = fit(model)
        for freq, shift in [(.5,0),(.5,1/9),(.2,0),(-.2,0)]:
            raw, truth, _ = simulate(model,12,freq,12)
            raw["spin_phase_deg"] += 360*shift/5
            out = calibrate_mag_9hz(raw,coeff,offsets=fit_mag_spin_offsets(raw))
            assert out.calibration_valid.all()
            residual = out[["Bx_SCD","By_SCD","Bz_SCD"]].to_numpy()-truth
            print(model.range,freq,shift,rms(residual),rms(residual.reshape(-1,45,3).mean(axis=1)))

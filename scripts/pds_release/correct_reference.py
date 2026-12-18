"""Build the manually time-corrected PDS five-second MAG reference file shipped in the calibration collection.

Run once before stage 3 (any node; it downloads three small files from PDS PPI and needs the SPICE kernels in
spice_kernels/). Stage 3 copies the result into calibration/reference/ with its own PDS4 label.

Defect, found in mission-wide validation of the 9 Hz recovery: in lp-mag-calibrated/data-lunarcrds MA990130.TAB,
rows from 12:06:57.5 UTC to the end of the file follow the 24-bit telemetry frame-counter rollover
(1999-01-30T12:08 UTC) and are time-tagged 128.375 s early. Evidence: a lag scan of the archive against the
recovered 9 Hz field (best lag 128.375 s, median five-second residual 0.008 nT afterwards) and the archive's own
ISUN flag, whose lunar-shadow transitions lead SPICE geometry by 122-134 s after the rollover and agree within
19 s before it. MA990131.TAB is correctly timed.

Correction:
  * rows with original Time >= 12:06:57.5: Time and Decimal Day + 128.4 s (the Time field resolves 0.1 s);
  * the first shifted row (12:06:57.5) straddles the jump and is removed;
  * shifted rows whose corrected time falls on 1999-01-31 duplicate MA990131.TAB rows and are removed
    (checked: their fields agree with MA990131.TAB);
  * X/Y/Z_SEL and X/Y/Z_SSE of shifted rows were computed by the archive for the wrong time; they are linearly
    interpolated from the archive's own position table (original time tags, which are self-consistent for
    position) at the corrected time, or, where that table has a gap longer than 10 s, taken as SPICE
    (lp_ask SPK; SEL = IAU_MOON with pck00011; SSE x to Sun, z toward ecliptic north) plus the
    archive-minus-SPICE offset interpolated between the bracketing archive rows;
  * field components, B_RMS and ISUN belong to the measurement and are unchanged (the SEL/SSE frames rotate by
    less than 0.03 degrees in 128 s).
"""

import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
import spiceypy as spice

from release_settings import REPO, REFERENCE_DIR

# --- settings ---------------------------------------------------------------------------------------------
ARCHIVE_URL = "https://pds-ppi.igpp.ucla.edu/data/lp-mag-calibrated/data-lunarcrds/1999/001_031JAN/"
SOURCES = ["MA990130.TAB", "MA990130.xml", "MA990131.TAB"]
SHIFT_S = 128.4                 # applied; the Time field has 0.1 s resolution
FITTED_SHIFT_S = 128.375        # lag-scan estimate (0.025 s steps)
FIRST_SHIFTED = pd.Timestamp("1999-01-30T12:06:57.5", tz="UTC")   # also the straddling row, removed
DAY0, DAY1 = pd.Timestamp("1999-01-30", tz="UTC"), pd.Timestamp("1999-01-31", tz="UTC")
MAX_BRACKET_S = 10.0
OVERFLOW_TOLERANCE = pd.Timedelta("2.6s")
KERNELS = [REPO / "spice_kernels" / k for k in
           ("naif0012.tls", "de440s.bsp", "lp_ask_981101-990331.bsp", "pck00011.tpc")]
FIELDS = [("Time", 1, 21), ("Decimal Day", 24, 10), ("Bx_SEL", 35, 8), ("By_SEL", 44, 7), ("Bz_SEL", 52, 7),
          ("Bx_SSE", 60, 8), ("By_SSE", 69, 7), ("Bz_SSE", 77, 7), ("B_RMS", 86, 7), ("X_SEL", 94, 9),
          ("Y_SEL", 104, 8), ("Z_SEL", 113, 8), ("X_SSE", 122, 9), ("Y_SSE", 132, 8), ("Z_SSE", 141, 8),
          ("ISUN", 151, 1)]
POS = ["X_SEL", "Y_SEL", "Z_SEL", "X_SSE", "Y_SSE", "Z_SSE"]

# --- inputs -------------------------------------------------------------------------------------------------
source_dir = REFERENCE_DIR / "source"
source_dir.mkdir(parents=True, exist_ok=True)
hashes = {}
for name in SOURCES:
    path = source_dir / name
    if not path.exists():
        with urllib.request.urlopen(ARCHIVE_URL + name, timeout=300) as response:
            path.write_bytes(response.read())
    hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
for kernel in KERNELS:
    spice.furnsh(str(kernel))


def read(path):
    lines = [line.decode() for line in path.read_bytes().split(b"\r\n") if line]
    table = pd.DataFrame([{n: line[a-1:a-1+w] for n, a, w in FIELDS} for line in lines])
    table["utc"] = pd.to_datetime(table.Time.str.strip(), utc=True).astype("datetime64[ns, UTC]")
    for name in POS + ["Bx_SSE", "By_SSE", "Bz_SSE"]:
        table[name] = table[name].astype(float)
    return lines, table


def put(line, name, text):
    start, width = next((a, w) for n, a, w in FIELDS if n == name)
    assert len(text) == width, (name, text)
    return line[:start-1] + text + line[start-1+width:]


def spice_position(seconds):
    """LP position (km) in SEL and SSE at ``seconds`` after 1999-01-30T00:00 UTC."""
    et = spice.str2et("1999-01-30T00:00:00") + seconds
    sel = np.array(spice.spkpos("-25", et, "IAU_MOON", "NONE", "MOON")[0])
    ecliptic = np.array(spice.spkpos("-25", et, "ECLIPJ2000", "NONE", "MOON")[0])
    x = np.array(spice.spkpos("SUN", et, "ECLIPJ2000", "NONE", "MOON")[0])
    x /= np.linalg.norm(x)
    y = np.cross([0.0, 0.0, 1.0], x)
    y /= np.linalg.norm(y)
    return np.r_[sel, x @ ecliptic, y @ ecliptic, np.cross(x, y) @ ecliptic]


lines, day = read(source_dir / "MA990130.TAB")
_, next_day = read(source_dir / "MA990131.TAB")

# --- correction -----------------------------------------------------------------------------------------------
ephemeris = pd.concat([day, next_day], ignore_index=True)   # positions match their own (original) time tags
eph_s = (ephemeris.utc - DAY0).dt.total_seconds().to_numpy()
eph_pos = ephemeris[POS].to_numpy()
shifted = (day.utc >= FIRST_SHIFTED).to_numpy()
corrected = day.utc + pd.to_timedelta(np.where(shifted, SHIFT_S, 0.0), unit="s")
overflow = shifted & (corrected >= DAY1).to_numpy()
drop = (day.utc == FIRST_SHIFTED).to_numpy() | overflow

spilled = day[overflow].assign(corrected=corrected[overflow])
pairs = pd.merge_asof(spilled.sort_values("corrected"),
                      next_day[["utc", "Bx_SSE", "By_SSE", "Bz_SSE"]].rename(columns={"utc": "next_utc"}),
                      left_on="corrected", right_on="next_utc", direction="nearest",
                      tolerance=OVERFLOW_TOLERANCE, suffixes=("", "_next"))
overflow_dB = np.sqrt(sum((pairs[f"B{k}_SSE"] - pairs[f"B{k}_SSE_next"])**2 for k in "xyz"))
if overflow_dB.isna().any():
    raise SystemExit("an overflow row has no MA990131.TAB counterpart")

out, spice_filled, interp_check = [], 0, []
for i, line in enumerate(lines):
    if drop[i]:
        continue
    if shifted[i]:
        when = corrected.iloc[i]
        seconds = (when - DAY0).total_seconds()
        line = put(line, "Time", when.strftime("%Y-%m-%dT%H:%M:%S.") + str(when.microsecond // 100000))
        line = put(line, "Decimal Day", f"{30 + seconds / 86400:10.6f}")
        j = int(np.searchsorted(eph_s, seconds))
        f = (seconds - eph_s[j-1]) / (eph_s[j] - eph_s[j-1])
        linear = (1 - f) * eph_pos[j-1] + f * eph_pos[j]
        offset = ((1 - f) * (eph_pos[j-1] - spice_position(eph_s[j-1]))
                  + f * (eph_pos[j] - spice_position(eph_s[j])))
        anchored = spice_position(seconds) + offset
        bracketed = eph_s[j] - eph_s[j-1] <= MAX_BRACKET_S
        if bracketed:
            interp_check.append(np.abs(anchored - linear).max())
        spice_filled += not bracketed
        for name, value in zip(POS, linear if bracketed else anchored):
            width = next(w for n, a, w in FIELDS if n == name)
            line = put(line, name, f"{value:{width}.2f}")
    out.append(line)

# --- outputs --------------------------------------------------------------------------------------------------
table_path = REFERENCE_DIR / "MA990130_corrected.TAB"
table_path.write_bytes(("\r\n".join(out) + "\r\n").encode())
times = sorted(line[:21].strip() for line in out)
report = dict(
    source_url=ARCHIVE_URL, source_sha256=hashes, source_lidvid="urn:nasa:pds:lp-mag-calibrated:data-lunarcrds:ma990130::1.0",
    shift_s=SHIFT_S, fitted_shift_s=FITTED_SHIFT_S, first_shifted_original_time=FIRST_SHIFTED.isoformat(),
    rows_in=len(lines), rows_shifted=int(shifted.sum()), rows_removed_straddle=1,
    rows_removed_overflow=int(overflow.sum()), overflow_median_dB_vs_MA990131_nT=float(overflow_dB.median()),
    positions_spice_anchored=int(spice_filled), anchored_vs_interpolated_max_km=float(max(interp_check)),
    rows_out=len(out), start=times[0] + "Z", stop=times[-1] + "Z",
    sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),
    kernels={k.name: hashlib.sha256(k.read_bytes()).hexdigest() for k in KERNELS if k.stat().st_size < 2**24})
(REFERENCE_DIR / "MA990130_corrected.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

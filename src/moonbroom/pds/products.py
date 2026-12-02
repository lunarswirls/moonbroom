"""Product definitions for the LP MAG/ER pseudocalibration PDS4 release.

Two steps per science product:

``reduce_*``  one shard's csv.gz tables -> compact typed numpy arrays, one row
              per CDF record, plus the UTC day each record belongs to.
``*_variables``  one day's concatenated arrays -> ISTP zVariables (cdf.variable).

The same variable dictionaries carry ISTP attributes for the CDF and are read
back by ``labels.py`` for the PDS4 Array descriptions and by the SIS generator,
so the three can never disagree.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import cdf as C

# --------------------------------------------------------------------------
# vocabularies
# --------------------------------------------------------------------------

# native_mag.py mag_calibration_diagnostics() vocabulary; code = list index
CALIBRATION_STATUS = [
    "calibrated", "archive_noisy", "archive_gap", "mager_command_transition", "maneuver_candidate",
    "post_maneuver_settling", "diagnostic_mode", "adc_limit", "frame_mismatch", "range_transition",
    "other_telemetry_quality", "hardware_state_transition", "hardware_state_unavailable",
    "raw_counts_unavailable", "utc_unavailable", "spin_phase_unavailable", "local_offset_unavailable",
    "mode_not_trained", "range_not_trained", "outside_model_scope", "hardware_state_outside_model_scope",
    "training_insufficient", "training_unidentified", "validation_insufficient", "validation_error", "other",
]

# bit, name, source column, set-when-column-is-False, description
QUALITY_BITS = [
    (0, "archive_noisy", "archive_noisy", False, "PDS archive outage/noise interval flags this frame"),
    (1, "archive_gap", "archive_gap", False, "PDS archive gap interval covers this frame"),
    (2, "archive_unplaceable", "archive_unplaceable_interval", False, "archive quality interval could not be placed in time"),
    (3, "archive_quality_invalid", "archive_quality_valid", True, "archive quality assessment is not valid"),
    (4, "archive_quality_unassessed", "archive_quality_assessed", True, "archive quality was not assessed"),
    (5, "maneuver_candidate", "maneuver_candidate", False, "inside a candidate spacecraft maneuver interval"),
    (6, "maneuver_timing_uncertain", "maneuver_timing_uncertain", False, "maneuver interval timing is uncertain"),
    (7, "post_maneuver_settling", "post_maneuver_settling", False, "inside the post-maneuver settling interval"),
    (8, "maneuver_unassessed", "maneuver_quality_assessed", True, "maneuver screening was not assessed"),
    (9, "command_transition", "mager_command_transition", False, "MAG/ER command takes effect in this interval"),
    (10, "hardware_transition", "mag_hardware_transition", False, "observed MAG hardware-state change interval"),
    (11, "hardware_state_unknown", "mag_hardware_state_valid", True, "MAG hardware state (side/boom/software/reset) unknown"),
    (12, "range_changed", "range_changed", False, "MAG range changed at this sample"),
    (13, "adc_at_limit", "adc_at_limit", False, "a MAG ADC value is at its limit"),
    (14, "diagnostic_mode", "calibration_mode", False, "MAG in diagnostic/calibration mode"),
    (15, "frame_mismatch", "mag_frame_matches", True, "MAG frame counter does not match the telemetry frame"),
    (16, "telemetry_invalid", "science_valid_original", True, "decoder telemetry validity check failed"),
    (17, "spin_phase_invalid", "spin_phase_valid", True, "spin phase unavailable or unsupported"),
    (18, "sunpulse_estimated", "sunpulse_estimated", False, "spin phase uses an estimated (not measured) sun pulse"),
    (19, "spin_offset_unavailable", "spin_offset_valid", True, "no supported local spin-offset fit"),
    (20, "attitude_quality_invalid", "attitude_quality_valid", True, "attitude/spin-rate support is unavailable or stale"),
    (21, "science_quality_invalid", "science_quality_valid", True, "combined science-quality screen failed"),
    (22, "science_quality_unassessed", "science_quality_assessed", True, "science quality was not assessed"),
    (23, "utc_leap_second", "utc_leap_second", False, "time falls in the 1998-12-31T23:59:60 leap second"),
    (24, "collection_utc_unavailable", "utc_valid", True, "collection UTC unavailable (burst: time is playback)"),
    (25, "accumulation_incomplete", "complete", True, "ER accumulation missing packets"),
    (26, "energy_change_in_accumulation", "energy_change_within_accumulation", False, "ER sweep table changed during accumulation"),
    (27, "saturation_possible", "saturation_possible", False, "an ER cell may be saturated"),
    (28, "utc_irregular", "_utc_irregular", False,
     "UTC may be wrong: a bracketing telemetry frame's archive ERT-derived time departs from the local "
     "clock-to-UTC trend by more than 20 ms (archive ERT tag glitch)"),
]
BIT = {name: (bit, column, invert, text) for bit, name, column, invert, text in QUALITY_BITS}

MAG9_BITS = [b for b in BIT if BIT[b][0] <= 23] + ["utc_irregular"]
BURST_BITS = MAG9_BITS + ["collection_utc_unavailable"]
ER_BITS = ["archive_noisy", "archive_gap", "archive_quality_invalid", "archive_quality_unassessed",
           "maneuver_candidate", "maneuver_timing_uncertain", "post_maneuver_settling", "maneuver_unassessed",
           "command_transition", "telemetry_invalid", "attitude_quality_invalid", "science_quality_invalid",
           "science_quality_unassessed", "utc_leap_second", "accumulation_incomplete",
           "energy_change_in_accumulation", "saturation_possible", "utc_irregular"]
ER_BIT_COLUMNS = {"telemetry_invalid": "science_valid", "utc_leap_second": "start_utc_leap_second"}


def bool_column(frame, column, default=False):
    if column not in frame:
        return np.full(len(frame), default)
    values = frame[column]
    if values.dtype == bool:
        return values.to_numpy()
    mapped = values.map({True: True, False: False, "True": True, "False": False, 1: True, 0: False,
                         1.0: True, 0.0: False})
    return mapped.fillna(default).astype(bool).to_numpy()


def quality_mask(frame, names, *, columns=None, reduce_by=None):
    """uint32 bitmask; a missing 'valid' column counts as not valid (flag set)."""
    columns = columns or {}
    mask = np.zeros(len(frame), dtype=np.uint32)
    for name in names:
        bit, column, invert, _ = BIT[name]
        column = columns.get(name, column)
        values = bool_column(frame, column, default=not invert)
        flag = ~values if invert else values
        mask |= flag.astype(np.uint32) << np.uint32(bit)
    if reduce_by is not None:
        return pd.Series(mask).groupby(reduce_by, sort=True).agg(np.bitwise_or.reduce).to_numpy(np.uint32)
    return mask


def bits_note(names):
    return "; ".join(f"bit {BIT[n][0]} {n}: {BIT[n][3]}" for n in names)


def status_codes(values):
    lookup = {name: i for i, name in enumerate(CALIBRATION_STATUS)}
    series = pd.Series(values, dtype=object).fillna("other")
    unknown = set(series.unique()) - set(lookup)
    if unknown:
        raise ValueError(f"Unknown calibration_failure_reason values: {sorted(unknown)}")
    return series.map(lookup).to_numpy(np.uint8)


# --------------------------------------------------------------------------
# time helpers
# --------------------------------------------------------------------------

def tt2000_day(values):
    """TT2000 -> 'YYYYMMDD' of the UTC day (leap second belongs to 1998-12-31)."""
    values = np.asarray(values, dtype=np.int64)
    before = values < C._LEAP_1999_TT2000 - 1_000_000_000
    unix = values + C._J2000_UNIX_NS + before.astype(np.int64) * 1_000_000_000
    days = (unix // 86_400_000_000_000).astype("datetime64[D]")
    return np.char.replace(days.astype(str), "-", "")


def _clock_to_tt(clock, ref_clock, ref_tt, *, margin_s=0.0):
    """Spacecraft clock -> TT2000 from reference samples.

    Interpolates inside the reference span and extrapolates linearly (end-point
    rate over the last/first 60 s) up to ``margin_s`` beyond it; fill elsewhere.
    """
    out = np.full(len(clock), C.FILL[C.CDF_TIME_TT2000], dtype=np.int64)
    ok = np.isfinite(ref_clock) & (ref_tt != C.FILL[C.CDF_TIME_TT2000])
    if ok.sum() < 2:
        return out
    order = np.argsort(ref_clock[ok], kind="stable")
    x, y = ref_clock[ok][order], ref_tt[ok][order]
    rel = (y - y[0]).astype(float)
    finite = np.isfinite(clock)
    inside = finite & (clock >= x[0]) & (clock <= x[-1])
    out[inside] = np.round(np.interp(clock[inside], x, rel)).astype(np.int64) + y[0]
    for side in ("low", "high"):
        sel = finite & ((clock < x[0]) & (clock >= x[0] - margin_s) if side == "low"
                        else (clock > x[-1]) & (clock <= x[-1] + margin_s))
        if not sel.any():
            continue
        end = x <= x[0] + 60 if side == "low" else x >= x[-1] - 60
        if end.sum() < 2 or np.ptp(x[end]) <= 0:
            continue
        slope = np.polyfit(x[end], rel[end], 1)[0]
        anchor = 0 if side == "low" else -1
        out[sel] = np.round(rel[anchor] + (clock[sel] - x[anchor]) * slope).astype(np.int64) + y[0]
    return out


UTC_IRREGULAR_NS = 20_000_000   # frame offset departure from the running median that marks a glitch
UTC_TREND_FRAMES = 15           # running-median window (frames, about 30 s)


def frame_timing(shard, stats):
    """Owned telemetry frames with their UTC-minus-clock offset and a glitch mask.

    Frame UTC comes from the archive ERT tag minus light time and data-system
    delay; sample UTC is interpolated between frames by clock. An isolated bad
    ERT tag therefore shifts one frame and stretches/squeezes the samples
    around it. Frames whose offset departs from the running median of their
    neighbours by more than UTC_IRREGULAR_NS are marked.
    """
    frames = _read(Path(shard) / "frames.csv.gz", ["source_file", "record_index", "frame_clock_s", "frame_utc_iso"])
    if frames is None:
        raise FileNotFoundError(f"{shard}: frames.csv.gz is required for timing checks")
    frames["_bad_frame"] = False
    ok = frames["frame_utc_iso"].notna().to_numpy() & np.isfinite(frames["frame_clock_s"].to_numpy(float))
    if ok.sum() >= 3:
        f = frames.loc[ok].sort_values("frame_clock_s")
        offset = (C.utc_iso_to_tt2000(f["frame_utc_iso"]).astype(np.float64) - f["frame_clock_s"].to_numpy(float) * 1e9)
        trend = pd.Series(offset).rolling(UTC_TREND_FRAMES, center=True, min_periods=3).median().to_numpy()
        frames.loc[f.index, "_bad_frame"] = np.abs(offset - trend) > UTC_IRREGULAR_NS
    stats["frames_utc_irregular"] = stats.get("frames_utc_irregular", 0) + int(frames["_bad_frame"].sum())
    timed = frames.loc[ok].sort_values("frame_clock_s")
    return dict(frames=frames, clock=timed["frame_clock_s"].to_numpy(float), bad=timed["_bad_frame"].to_numpy(bool))


def utc_irregular(clock, timing):
    """True where the frame interval used to time ``clock`` has a marked frame at either end."""
    clock = np.asarray(clock, float)
    out = np.zeros(len(clock), bool)
    if not timing["bad"].any() or len(timing["clock"]) == 0:
        return out
    right = np.clip(np.searchsorted(timing["clock"], clock, side="right"), 0, len(timing["clock"]) - 1)
    left = np.clip(right - 1, 0, len(timing["clock"]) - 1)
    out = timing["bad"][left] | timing["bad"][right]
    return out & np.isfinite(clock)


def _basename(paths):
    return pd.Series(paths, dtype=object).map(lambda p: Path(str(p)).name).to_numpy(dtype=object)


# --------------------------------------------------------------------------
# calibration banks: deterministic record order shared by data and calibration CDFs
# --------------------------------------------------------------------------

def load_banks(calibration_dir):
    root = Path(calibration_dir)
    mag = pd.read_csv(root / "mag_models.csv")
    er = pd.read_csv(root / "er_3d_models.csv")
    pad = pd.read_csv(root / "pad_models.csv")
    keys = list(zip(mag["cohort"], mag["range"].astype(int), mag["source"]))
    if len(set(keys)) != len(keys):
        raise ValueError("MAG bank rows are not unique by cohort/range/source")
    er_groups = (er.groupby(["cohort", "mode", "kind", "telemetry_version"], sort=False)["valid_from"].first()
                 .reset_index())
    er_groups["vf"] = pd.to_datetime(er_groups["valid_from"], utc=True)
    er_groups = er_groups.sort_values(["vf", "cohort"]).reset_index(drop=True)
    pad_groups = pad.groupby(["cohort"], sort=False)[["valid_from", "valid_to", "telemetry_version"]].first().reset_index()
    pad_groups["vf"] = pd.to_datetime(pad_groups["valid_from"], utc=True)
    pad_groups = pad_groups.sort_values(["vf", "cohort"]).reset_index(drop=True)
    pad_key = {(row["vf"], float(row["telemetry_version"])): i for i, row in pad_groups.iterrows()}
    if len(pad_key) != len(pad_groups):
        raise ValueError("PAD cohorts are not unique by valid_from/telemetry_version")
    manifest = json.loads((root / "manifest.json").read_text())
    for item in manifest["files"]:
        digest = hashlib.sha256((root / item["path"]).read_bytes()).hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{item['path']} does not match calibration/manifest.json")
    return dict(mag=mag, er=er, pad=pad, er_groups=er_groups, pad_groups=pad_groups,
                mag_index={k: i for i, k in enumerate(keys)},
                er_index={(r["cohort"], r["mode"], r["kind"], float(r["telemetry_version"])): i
                          for i, r in er_groups.iterrows()},
                pad_index=pad_key, manifest=manifest)


# --------------------------------------------------------------------------
# shard reduction
# --------------------------------------------------------------------------

MAG9_COLUMNS = ["bx_signed", "by_signed", "bz_signed", "sample_index", "range", "clock_s", "utc_iso", "utc_valid",
                "source_file", "record_index", "spin_phase_deg", "spin_period_s", "spin_offset_x_counts",
                "spin_offset_y_counts", "Bx_SC", "By_SC", "Bz_SC", "Bx_SCD", "By_SCD", "Bz_SCD",
                "calibration_valid", "calibration_failure_reason", "calibration_model_id", "cohort",
                "calibration_source", "telemetry_version"] + [BIT[b][1] for b in MAG9_BITS]


def _read(path, columns):
    path = Path(path)
    if not path.exists():
        return None
    head = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, usecols=[c for c in dict.fromkeys(columns) if c in head], low_memory=False)


def _f4(frame, column):
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(np.float32) if column in frame \
        else np.full(len(frame), np.nan, np.float32)


def _int_fill(frame, column, cdf_type):
    values = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)
    return values.fillna(C.FILL[cdf_type]).to_numpy().astype(C.NUMPY_TYPES[cdf_type].replace(">", "<"))


def reduce_mag9(shard, banks, stats, timing):
    m = _read(Path(shard) / "native_mag.csv.gz", MAG9_COLUMNS)
    if m is None or m.empty:
        return None
    timed = bool_column(m, "utc_valid") & m["utc_iso"].notna().to_numpy()
    stats["mag9_rows"] = stats.get("mag9_rows", 0) + len(m)
    stats["mag9_rows_without_utc"] = stats.get("mag9_rows_without_utc", 0) + int((~timed).sum())
    m = m.loc[timed].reset_index(drop=True)
    if m.empty:
        return None
    model = np.full(len(m), -1, dtype=np.int16)
    has = m["calibration_model_id"].notna().to_numpy()
    if has.any():
        keys = list(zip(m.loc[has, "cohort"], m.loc[has, "range"].astype(int), m.loc[has, "calibration_source"]))
        missing = set(keys) - set(banks["mag_index"])
        if missing:
            raise ValueError(f"MAG model not in bank: {sorted(missing)[:3]}")
        model[has] = [banks["mag_index"][k] for k in keys]
        pairs = pd.DataFrame({"id": m.loc[has, "calibration_model_id"].to_numpy(), "index": model[has]}).drop_duplicates()
        seen = stats.setdefault("mag_model_ids", {})
        for row in pairs.itertuples():
            if seen.setdefault(row.id, int(row.index)) != int(row.index):
                raise ValueError("One MAG model hash maps to two bank rows")
    epoch = C.utc_iso_to_tt2000(m["utc_iso"])
    m["_utc_irregular"] = utc_irregular(m["clock_s"], timing)
    stats["mag9_rows_utc_irregular"] = stats.get("mag9_rows_utc_irregular", 0) + int(m["_utc_irregular"].sum())
    return dict(
        epoch=epoch, day=tt2000_day(epoch), clock_s=m["clock_s"].to_numpy(np.float64),
        b_scd=np.stack([_f4(m, f"B{a}_SCD") for a in "xyz"], 1),
        b_sc=np.stack([_f4(m, f"B{a}_SC") for a in "xyz"], 1),
        counts=m[["bx_signed", "by_signed", "bz_signed"]].to_numpy(np.int16),
        offset=np.stack([_f4(m, "spin_offset_x_counts"), _f4(m, "spin_offset_y_counts")], 1),
        range=m["range"].to_numpy(np.uint8), spin_phase=_f4(m, "spin_phase_deg"), spin_period=_f4(m, "spin_period_s"),
        calibration_valid=bool_column(m, "calibration_valid").astype(np.uint8),
        status=status_codes(m["calibration_failure_reason"]), model=model,
        quality=quality_mask(m, MAG9_BITS), telemetry_version=_int_fill(m, "telemetry_version", C.CDF_UINT1),
        source_file=_basename(m["source_file"]), record_index=m["record_index"].to_numpy(np.int32),
        sample_index=m["sample_index"].to_numpy(np.uint8))


BURST_COLUMNS = MAG9_COLUMNS + ["burst_number", "burst_id", "burst_packet_slot", "burst_marker_id"]


def reduce_burst(shard, banks, stats, timing):
    """Burst samples timed by the playback frame that carried them; the flag uses that frame only."""
    b = _read(Path(shard) / "native_burst_mag.csv.gz", BURST_COLUMNS)
    if b is None or b.empty:
        return None
    frames = timing["frames"][["source_file", "record_index", "frame_utc_iso", "_bad_frame"]]
    b = b.merge(frames, on=["source_file", "record_index"], how="left", validate="many_to_one")
    b["_utc_irregular"] = b["_bad_frame"].fillna(False).astype(bool)
    stats["burst_rows"] = stats.get("burst_rows", 0) + len(b)
    timed = b["frame_utc_iso"].notna().to_numpy()
    stats["burst_rows_without_playback_utc"] = stats.get("burst_rows_without_playback_utc", 0) + int((~timed).sum())
    b = b.loc[timed].reset_index(drop=True)
    if b.empty:
        return None
    collected = bool_column(b, "utc_valid") & b["utc_iso"].notna().to_numpy() if "utc_iso" in b \
        else np.zeros(len(b), bool)
    stats["burst_rows_with_collection_utc"] = stats.get("burst_rows_with_collection_utc", 0) + int(collected.sum())
    epoch_collection = np.full(len(b), C.FILL[C.CDF_TIME_TT2000], dtype=np.int64)
    if collected.any():
        epoch_collection[collected] = C.utc_iso_to_tt2000(b.loc[collected, "utc_iso"])
    epoch = C.utc_iso_to_tt2000(b["frame_utc_iso"])
    return dict(
        epoch=epoch, day=tt2000_day(epoch), epoch_collection=epoch_collection,
        clock_s=pd.to_numeric(b["clock_s"], errors="coerce").to_numpy(np.float64),
        counts=b[["bx_signed", "by_signed", "bz_signed"]].to_numpy(np.int16),
        range=b["range"].to_numpy(np.uint8), spin_phase=_f4(b, "spin_phase_deg"), spin_period=_f4(b, "spin_period_s"),
        status=status_codes(b["calibration_failure_reason"]), quality=quality_mask(b, BURST_BITS),
        telemetry_version=_int_fill(b, "telemetry_version", C.CDF_UINT1),
        burst_number=_int_fill(b, "burst_number", C.CDF_INT4), burst_marker_id=_int_fill(b, "burst_marker_id", C.CDF_INT4),
        packet_slot=_int_fill(b, "burst_packet_slot", C.CDF_UINT1),
        source_file=_basename(b["source_file"]), record_index=b["record_index"].to_numpy(np.int32),
        sample_index=b["sample_index"].to_numpy(np.uint8))


ER_COMMON = ["source_accumulation_id", "energy_step", "angle_bin", "sample", "kind", "mode", "code",
             "counts_lower", "counts_upper", "count_rate_estimate", "count_rate_lower", "count_rate_upper",
             "flux_estimate", "flux_lower", "flux_upper", "exposure_s", "calibration_valid", "count_rate_valid",
             "energy_ev", "energy_valid", "start_utc_iso", "stop_utc_iso", "start_utc_valid", "stop_utc_valid",
             "telemetry_version", "complete", "start_utc_leap_second", "start_clock_s", "stop_clock_s"] \
    + [ER_BIT_COLUMNS.get(b, BIT[b][1]) for b in ER_BITS]


def _accumulation_source(ids):
    parts = pd.Series(ids, dtype=object).str.split(":", n=2, expand=True)
    return parts[1].to_numpy(dtype=object), parts[2].astype(np.int32).to_numpy()


def _cells(frame, keys, shape, columns):
    """Pivot long cells into dense arrays [records, *shape] keyed by the integer index columns."""
    n = frame["_rec"].max() + 1
    index = (frame["_rec"].to_numpy(),) + tuple(frame[k].to_numpy(int) for k in keys)
    out = {}
    for name, (column, dtype, fill) in columns.items():
        array = np.full((n, *shape), fill, dtype=dtype)
        values = frame[column].to_numpy() if column in frame else np.full(len(frame), fill)
        if dtype == np.uint8 and fill == 255:
            values = pd.Series(values).fillna(255).to_numpy()
        array[index] = values
        out[name] = array
    return out


def _er_timed(frame, stats, prefix, timing):
    timed = (bool_column(frame, "start_utc_valid") & bool_column(frame, "stop_utc_valid")
             & frame["start_utc_iso"].notna().to_numpy() & frame["stop_utc_iso"].notna().to_numpy())
    stats[prefix + "_cells"] = stats.get(prefix + "_cells", 0) + len(frame)
    stats[prefix + "_cells_without_utc"] = stats.get(prefix + "_cells_without_utc", 0) + int((~timed).sum())
    frame = frame.loc[timed].reset_index(drop=True)
    frame["_utc_irregular"] = (utc_irregular(pd.to_numeric(frame["start_clock_s"], errors="coerce"), timing)
                               | utc_irregular(pd.to_numeric(frame["stop_clock_s"], errors="coerce"), timing))
    return frame


ER_CELL_VARS = {"code": ("code", np.uint8, 255), "counts_lower": ("counts_lower", np.float32, np.nan),
                "counts_upper": ("counts_upper", np.float32, np.nan),
                "count_rate": ("count_rate_estimate", np.float32, np.nan),
                "count_rate_lower": ("count_rate_lower", np.float32, np.nan),
                "count_rate_upper": ("count_rate_upper", np.float32, np.nan),
                "flux": ("flux_estimate", np.float32, np.nan), "flux_lower": ("flux_lower", np.float32, np.nan),
                "flux_upper": ("flux_upper", np.float32, np.nan), "exposure": ("exposure_s", np.float32, np.nan),
                "calibration_valid": ("calibration_valid", np.uint8, 0),
                "count_rate_valid": ("count_rate_valid", np.uint8, 0)}


def _drop_ambiguous_sources(frame, stats, prefix):
    """Drop timed cells whose source record carries more than one accumulation, and count them.

    Records are keyed by source_accumulation_id (source file and record). Rarely
    (19 of ~735k accumulations, all incomplete burst accumulations) the decoder
    assigns two accumulations to the same source record: a 1-packet fragment plus
    a second partial accumulation whose time can be out of sequence. Neither
    can be placed reliably, so both are excluded.
    """
    if "accumulation_id" not in frame or frame.empty:
        return frame
    n = frame.groupby("source_accumulation_id")["accumulation_id"].nunique()
    ambiguous = frame["source_accumulation_id"].isin(n.index[n > 1]).to_numpy()
    if ambiguous.any():
        stats[prefix + "_cells_ambiguous_source"] = stats.get(prefix + "_cells_ambiguous_source", 0) + int(ambiguous.sum())
        stats[prefix + "_accumulations_ambiguous_source"] = (stats.get(prefix + "_accumulations_ambiguous_source", 0)
                                                             + int(frame.loc[ambiguous, "accumulation_id"].nunique()))
        frame = frame.loc[~ambiguous].reset_index(drop=True)
    return frame


def reduce_er3d(shard, banks, stats, timing):
    e = _read(Path(shard) / "pseudo_er.csv.gz",
              ER_COMMON + ["geometric_factor_cm2_sr", "response_cohort", "accumulation_id"])
    if e is None or e.empty:
        return None
    e = e.loc[e["kind"].eq("3d")]
    if e.empty:
        return None
    e = _er_timed(e, stats, "er3d", timing)
    e = _drop_ambiguous_sources(e, stats, "er3d")
    if e.empty:
        return None
    for column in ("calibration_valid", "count_rate_valid", "energy_valid"):
        e[column] = bool_column(e, column).astype(np.uint8)
    e["_rec"] = pd.factorize(e["source_accumulation_id"])[0]
    first = e.groupby("_rec", sort=True).first()
    if (e.groupby("_rec")[["start_utc_iso", "stop_utc_iso"]].nunique() > 1).any().any():
        raise ValueError("3D accumulation cells disagree on start/stop UTC")
    cells = _cells(e, ["energy_step", "angle_bin"], (15, 88),
                   {**ER_CELL_VARS, "geometric_factor": ("geometric_factor_cm2_sr", np.float32, np.nan)})
    per_energy = e.drop_duplicates(["_rec", "energy_step"])
    energy = np.full((len(first), 15), np.nan, np.float32)
    energy_valid = np.zeros((len(first), 15), np.uint8)
    energy[per_energy["_rec"], per_energy["energy_step"]] = per_energy["energy_ev"]
    energy_valid[per_energy["_rec"], per_energy["energy_step"]] = per_energy["energy_valid"]
    start, stop = C.utc_iso_to_tt2000(first["start_utc_iso"]), C.utc_iso_to_tt2000(first["stop_utc_iso"])
    epoch = start + (stop - start) // 2
    # response_cohort exists only when some accumulation of the shard lies inside a mission-model validity
    # window (mission_calibration.apply_er_mission_response); without it no record has a response model
    if "response_cohort" in e:
        cohort = e.groupby("_rec")["response_cohort"].first()
    else:
        cohort = pd.Series(None, index=first.index, dtype=object)
    stats["er3d_records_without_response"] = (stats.get("er3d_records_without_response", 0)
                                              + int((~cohort.map(lambda c: isinstance(c, str))).sum()))
    response = np.full(len(first), -1, np.int16)
    for rec, (coh, mode, tv) in enumerate(zip(cohort, first["mode"], first["telemetry_version"])):
        if isinstance(coh, str):
            response[rec] = banks["er_index"][(coh, mode, "3d", float(tv))]
    files, records = _accumulation_source(first["source_accumulation_id"])
    return dict(epoch=epoch, day=tt2000_day(epoch), epoch_start=start, epoch_stop=stop,
                mode=first["mode"].eq("burst").to_numpy(np.uint8), telemetry_version=_int_fill(first, "telemetry_version", C.CDF_UINT1),
                energy=energy, energy_valid=energy_valid, response=response,
                quality=quality_mask(e, ER_BITS, columns=ER_BIT_COLUMNS, reduce_by=e["_rec"].to_numpy()),
                source_file=files, record_index=records, **cells)


def reduce_erpad(shard, banks, stats, timing):
    """Realtime PAD: one record per (accumulation, energy step, sample), 16 pitch-angle bins.

    angle_bin is the pitch bin of the default 11.25-degree pitch map;
    pad_theta_deg is the field polar angle for the whole record.
    """
    p = _read(Path(shard) / "pseudo_er_pad.csv.gz",
              ER_COMMON + ["pad_theta_deg", "pad_theta_std_deg", "pad_direction_valid", "anode_response",
                           "valid_from", "geometric_factor_cm2_sr", "pitch_map_version", "n_anodes",
                           "accumulation_id"])
    if p is None or p.empty:
        return None
    p = _er_timed(p, stats, "erpad", timing)
    p = _drop_ambiguous_sources(p, stats, "erpad")
    if p.empty:
        return None
    for column in ("calibration_valid", "count_rate_valid", "pad_direction_valid", "energy_valid"):
        p[column] = bool_column(p, column).astype(np.uint8)
    key = p["source_accumulation_id"] + "|" + p["energy_step"].astype(str) + "|" + p["sample"].astype(str)
    p["_rec"] = pd.factorize(key)[0]
    first = p.groupby("_rec", sort=True).first()
    # the field-direction and normalization columns (pad_theta_deg, anode_response, valid_from, ...) exist only
    # when some accumulation of the shard lies inside a PAD mission-model validity window; absent -> fill values
    per_record = [c for c in ("start_utc_iso", "stop_utc_iso", "energy_ev", "pad_theta_deg", "pad_direction_valid",
                              "anode_response") if c in p]
    if (p.groupby("_rec")[per_record].nunique() > 1).any().any():
        raise ValueError("PAD record cells disagree on time, energy or field direction")
    cells = _cells(p, ["angle_bin"], (16,),
                   {**ER_CELL_VARS, "geometric_factor": ("geometric_factor_cm2_sr", np.float32, np.nan)})
    start, stop = C.utc_iso_to_tt2000(first["start_utc_iso"]), C.utc_iso_to_tt2000(first["stop_utc_iso"])
    epoch = start + (stop - start) // 2
    normalization = np.full(len(first), -1, np.int16)
    vf = pd.to_datetime(first["valid_from"] if "valid_from" in first else pd.Series(None, index=first.index),
                        utc=True, errors="coerce")
    stats["erpad_records_without_normalization"] = (stats.get("erpad_records_without_normalization", 0)
                                                    + int(vf.isna().sum()))
    for rec, (when, tv) in enumerate(zip(vf, first["telemetry_version"])):
        if pd.notna(when):
            normalization[rec] = banks["pad_index"][(when, float(tv))]
    files, records = _accumulation_source(first["source_accumulation_id"])
    return dict(epoch=epoch, day=tt2000_day(epoch), epoch_start=start, epoch_stop=stop,
                energy=_f4(first, "energy_ev"), energy_valid=first["energy_valid"].to_numpy(np.uint8),
                energy_step=first["energy_step"].to_numpy(np.uint8), sample=first["sample"].to_numpy(np.uint8),
                field_theta=_f4(first, "pad_theta_deg"), field_theta_std=_f4(first, "pad_theta_std_deg"),
                direction_valid=first["pad_direction_valid"].to_numpy(np.uint8),
                anode_response=_f4(first, "anode_response"), n_anodes=_int_fill(first, "n_anodes", C.CDF_UINT1),
                pitch_map_version=_int_fill(first, "pitch_map_version", C.CDF_UINT1),
                telemetry_version=_int_fill(first, "telemetry_version", C.CDF_UINT1), normalization=normalization,
                quality=quality_mask(p, ER_BITS, columns=ER_BIT_COLUMNS, reduce_by=p["_rec"].to_numpy()),
                source_file=files, record_index=records, **cells)


OFFSET_COLUMNS = ["range", "offset_window", "clock_center_s", "clock_start_s", "clock_stop_s", "n_samples",
                  "design_rank", "condition", "zero_x", "zero_y", "residual_rms_counts", "offset_valid", "mode",
                  "mager_command_cohort", "mag_hardware_cohort", "clock_cycle", "burst_id"]


def reduce_offsets(shard, shard_name, mag9, burst_reference, stats, *, margin_s=60.0):
    """Spin-offset fits that this shard applied to its own samples.

    Fits are made over the shard's context records, so windows near the edges
    can lie outside the owned samples. ``correct_mag_spin_offsets`` applies a
    window to samples within 60 s of its center, so windows whose center lies
    within ``margin_s`` of the owned (UTC-timed) samples are kept and timed by
    clock interpolation / end-rate extrapolation; others are dropped and
    counted. Adjacent shards can apply their own fit of the same window, so
    records carry their shard name.
    """
    tables = []
    for name in ("local_offsets", "burst_local_offsets"):
        t = _read(Path(shard) / f"{name}.csv.gz", OFFSET_COLUMNS)
        if t is not None and not t.empty:
            tables.append(t)
    if not tables:
        return None
    o = pd.concat(tables, ignore_index=True)
    stats["offset_fits"] = stats.get("offset_fits", 0) + len(o)
    burst = o["mode"].eq("burst").to_numpy()
    times = {}
    for column in ("clock_center_s", "clock_start_s", "clock_stop_s"):
        values = np.full(len(o), C.FILL[C.CDF_TIME_TT2000], np.int64)
        clock = o[column].to_numpy(float)
        span = margin_s if column == "clock_center_s" else margin_s + 60.0
        if mag9 is not None:
            values[~burst] = _clock_to_tt(clock[~burst], mag9["clock_s"], mag9["epoch"], margin_s=span)
        if burst_reference is not None:
            values[burst] = _clock_to_tt(clock[burst], *burst_reference, margin_s=span)
        times[column] = values
    timed = times["clock_center_s"] != C.FILL[C.CDF_TIME_TT2000]
    stats["offset_fits_not_applied_or_untimed"] = (stats.get("offset_fits_not_applied_or_untimed", 0)
                                                   + int((~timed).sum()))
    if not timed.any():
        return None
    o = o.loc[timed].reset_index(drop=True)
    times = {k: v[timed] for k, v in times.items()}
    epoch = times["clock_center_s"]
    return dict(epoch=epoch, day=tt2000_day(epoch), epoch_start=times["clock_start_s"], epoch_stop=times["clock_stop_s"],
                clock_center=o["clock_center_s"].to_numpy(np.float64), clock_start=o["clock_start_s"].to_numpy(np.float64),
                clock_stop=o["clock_stop_s"].to_numpy(np.float64),
                offset_window=pd.to_numeric(o["offset_window"], errors="coerce").fillna(-1).to_numpy(np.int64),
                range=o["range"].to_numpy(np.uint8), mode=o["mode"].eq("burst").to_numpy(np.uint8),
                burst_id=_int_fill(o, "burst_id", C.CDF_INT4),
                zero=np.stack([_f4(o, "zero_x"), _f4(o, "zero_y")], 1), residual_rms=_f4(o, "residual_rms_counts"),
                n_samples=_int_fill(o, "n_samples", C.CDF_UINT2), design_rank=_int_fill(o, "design_rank", C.CDF_UINT1),
                condition=_f4(o, "condition"), offset_valid=bool_column(o, "offset_valid").astype(np.uint8),
                command_cohort=o["mager_command_cohort"].fillna("").astype(str).to_numpy(dtype=object),
                hardware_cohort=o["mag_hardware_cohort"].fillna("").astype(str).to_numpy(dtype=object),
                shard=np.full(len(o), shard_name, dtype=object))


def _header(path):
    path = Path(path)
    return None if not path.exists() else pd.read_csv(path, nrows=0).columns


def _row_count(path, kind=None):
    """Rows of a csv.gz table (optionally only rows of one ER ``kind``); 0 if the table is absent."""
    head = _header(path)
    if head is None or len(head) == 0:
        return 0
    if kind is None:
        return len(pd.read_csv(path, usecols=[head[0]], low_memory=False))
    if "kind" not in head:
        return 0
    return int(pd.read_csv(path, usecols=["kind"], low_memory=False)["kind"].eq(kind).sum())


def count_untimed_shard(shard, stats):
    """Row accounting for a clock-only shard, which has no UTC and therefore no released records.

    The pipeline keeps shards outside trajectory-kernel coverage as clock-only
    (no frame, sample or accumulation UTC columns). Every row is counted under
    the same ``*_without_utc`` keys a timed shard uses for its untimed rows.
    """
    shard = Path(shard)
    mag = _row_count(shard / "native_mag.csv.gz")
    burst = _row_count(shard / "native_burst_mag.csv.gz")
    er3d = _row_count(shard / "pseudo_er.csv.gz", kind="3d")
    erpad = _row_count(shard / "pseudo_er_pad.csv.gz")
    offsets = _row_count(shard / "local_offsets.csv.gz") + _row_count(shard / "burst_local_offsets.csv.gz")
    for key, value in (("mag9_rows", mag), ("mag9_rows_without_utc", mag),
                       ("burst_rows", burst), ("burst_rows_without_playback_utc", burst),
                       ("er3d_cells", er3d), ("er3d_cells_without_utc", er3d),
                       ("erpad_cells", erpad), ("erpad_cells_without_utc", erpad),
                       ("offset_fits", offsets), ("offset_fits_not_applied_or_untimed", offsets)):
        stats[key] = stats.get(key, 0) + value
    return stats


def reduce_shard(shard, banks, shard_name=None):
    """All products of one shard, plus row accounting. Products are dicts of equal-length arrays.

    A clock-only shard (frames without ``frame_utc_iso``) has no UTC to place
    records in daily files: its rows are only counted, and no products are returned.
    """
    shard = Path(shard)
    shard_name = shard_name or f"{shard.parent.name}/{shard.name}"
    stats = {}
    frames_head = _header(shard / "frames.csv.gz")
    if frames_head is not None and "frame_utc_iso" not in frames_head:
        return {}, count_untimed_shard(shard, stats)
    timing = frame_timing(shard, stats)
    mag9 = reduce_mag9(shard, banks, stats, timing)
    burst = reduce_burst(shard, banks, stats, timing)
    reference = None
    if burst is not None:
        ok = burst["epoch_collection"] != C.FILL[C.CDF_TIME_TT2000]
        reference = (burst["clock_s"][ok], burst["epoch_collection"][ok])
    products = dict(mag9=mag9, burst=burst, er3d=reduce_er3d(shard, banks, stats, timing),
                    erpad=reduce_erpad(shard, banks, stats, timing),
                    offsets=reduce_offsets(shard, shard_name, mag9, reference, stats))
    return {k: v for k, v in products.items() if v is not None}, stats


IDENTITY = {"mag9": ["source_file", "record_index", "sample_index"],
            "mag9raw": ["source_file", "record_index", "sample_index"],
            "burst": ["source_file", "record_index", "packet_slot", "sample_index"],
            "er3d": ["source_file", "record_index"],
            "erpad": ["source_file", "record_index", "energy_step", "sample"],
            "offsets": ["shard", "offset_window", "range", "mode", "burst_id"]}

# products written from another product's stage-1 reduction (same records, fewer variables)
REDUCED_FROM = {"mag9raw": "mag9"}


def reduced_name(key):
    """Name of the WORK_DIR/reduced/<name> folder that holds a product's stage-1 arrays."""
    return REDUCED_FROM.get(key, key)


def split_by_day(product):
    days = product["day"]
    out = {}
    for day in np.unique(days):
        keep = days == day
        out[str(day)] = {k: v[keep] for k, v in product.items() if k != "day"}
    return out


def concat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def sort_and_dedup(arrays, identity, stats, product):
    """Sort by epoch then identity; remove exact repeats of the same source record."""
    frame = pd.DataFrame({k: arrays[k] for k in identity})
    duplicated = frame.duplicated().to_numpy()
    stats[product + "_duplicates_removed"] = int(duplicated.sum())
    keep = np.flatnonzero(~duplicated)
    order = keep[np.lexsort(tuple(arrays[k][keep] for k in reversed(["epoch"] + identity)))]
    return {k: v[order] for k, v in arrays.items()}

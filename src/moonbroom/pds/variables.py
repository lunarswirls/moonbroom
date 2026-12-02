"""ISTP zVariable sets for each product (one day, or one calibration bank)."""

import numpy as np
import pandas as pd

from . import cdf as C
from .products import CALIBRATION_STATUS, BIT, MAG9_BITS, BURST_BITS, ER_BITS, bits_note
from ..telemetry import er_angular_bins

STATUS_NOTE = "; ".join(f"{i} {name}" for i, name in enumerate(CALIBRATION_STATUS))
FORMATS = {C.CDF_REAL4: "E12.5", C.CDF_REAL8: "E21.13", C.CDF_UINT1: "I3", C.CDF_UINT2: "I5", C.CDF_UINT4: "I10",
           C.CDF_INT1: "I4", C.CDF_INT2: "I6", C.CDF_INT4: "I11", C.CDF_INT8: "I20", C.CDF_TIME_TT2000: "A29"}


def _fill(values, cdf_type, sentinel=None):
    """NaN (and an optional sentinel such as -1) -> the ISTP fill value."""
    values = np.asarray(values)
    if cdf_type in (C.CDF_REAL4, C.CDF_REAL8):
        out = values.astype(np.float64 if cdf_type == C.CDF_REAL8 else np.float32, copy=True)
        out[~np.isfinite(out)] = C.FILL[cdf_type]
        return out
    out = values.copy()
    if sentinel is not None:
        out = np.where(out == sentinel, C.FILL[cdf_type], out)
    return out


def var(name, data, cdf_type, catdesc, *, units=" ", var_type="data", depend=None, labels=None, valid=None,
        notes=None, display=None, fieldnam=None, rec_vary=True, axis_names=None, scaletyp=None, sentinel=None,
        extra=None, no_depend0=False):
    """One ISTP variable. ``depend`` lists DEPEND_1.. names; ``labels`` the LABL_PTR_1 variable."""
    attrs = {"CATDESC": catdesc, "FIELDNAM": fieldnam or name[:30], "VAR_TYPE": var_type}
    if cdf_type != C.CDF_CHAR:
        attrs["UNITS"] = units
        attrs["FORMAT"] = FORMATS[cdf_type]
        attrs["FILLVAL"] = C.FILL[cdf_type]
        if valid is not None:
            attrs["VALIDMIN"], attrs["VALIDMAX"] = valid
        if rec_vary and not no_depend0:
            attrs["DEPEND_0"] = "Epoch"
        for i, dep in enumerate(depend or [], start=1):
            attrs[f"DEPEND_{i}"] = dep
        if labels:
            attrs["LABL_PTR_1"] = labels
        else:
            attrs["LABLAXIS"] = (fieldnam or name)[:30]
        if var_type == "data":
            attrs["DISPLAY_TYPE"] = display or ("time_series" if np.asarray(data).ndim <= 2 else "spectrogram")
        if scaletyp:
            attrs["SCALETYP"] = scaletyp
        data = _fill(data, cdf_type, sentinel)
    else:
        attrs["FORMAT"] = f"A{max(1, max((len(str(s)) for s in np.atleast_1d(data)), default=1))}"
    if notes:
        attrs["VAR_NOTES"] = notes
    attrs.update(extra or {})
    return C.variable(name, data, cdf_type, attrs, rec_vary=rec_vary, labels=axis_names)


def label_var(name, strings, what):
    return var(name, list(strings), C.CDF_CHAR, f"Labels for {what}", var_type="metadata", rec_vary=False,
               axis_names=["component"])


def epoch_var(values, catdesc, *, name="Epoch", monotonic=True):
    values = np.asarray(values, dtype=np.int64)
    extra = {"TIME_BASE": "J2000", "TIME_SCALE": "Terrestrial Time", "REFERENCE_POSITION": "Rotating Earth Geoid"}
    if name == "Epoch" and monotonic and len(values) > 1 and np.all(np.diff(values) > 0):
        extra["MONOTON"] = "INCREASE"
    return var(name, values, C.CDF_TIME_TT2000, catdesc, units="ns", var_type="support_data",
               rec_vary=True, valid=(C.utc_iso_to_tt2000(["1998-01-01T00:00:00Z"])[0],
                                     C.utc_iso_to_tt2000(["1999-12-31T23:59:59Z"])[0]),
               extra=extra, no_depend0=(name == "Epoch"))


def source_vars(a):
    files, index = np.unique(a["source_file"].astype(str), return_inverse=True)
    return [
        var("source_file_index", index.astype(np.uint16), C.CDF_UINT2,
            "Index into source_file_name of the PDS3 merged telemetry file holding this record",
            var_type="support_data", valid=(0, len(files) - 1)),
        var("source_record_index", a["record_index"], C.CDF_INT4,
            "Zero-based 472-byte record number inside the source merged telemetry file", var_type="support_data",
            valid=(0, 2_000_000_000)),
        var("source_file_name", list(files), C.CDF_CHAR,
            "Source PDS3 merged telemetry files (LP-L-ENG/GRS/NS/APS/MAG/ER-1-MDR-V1.0)",
            var_type="metadata", rec_vary=False, axis_names=["file"]),
    ]


def quality_var(values, names, what):
    return var("quality_flags", values, C.CDF_UINT4, f"Quality bitmask for each {what}; 0 = no condition flagged",
               var_type="support_data", valid=(0, 2**32 - 2), notes=bits_note(names))


# --------------------------------------------------------------------------
# MAG 9 Hz
# --------------------------------------------------------------------------

def mag9_variables(a):
    xyz = ["x", "y", "z"]
    return [
        epoch_var(a["epoch"], "Collection time of each native 9 Hz MAG sample (TT2000); UTC from SPICE-reconstructed spacecraft clock"),
        var("B_SCD", a["b_scd"], C.CDF_REAL4,
            "Pseudocalibrated magnetic field, sun-referenced despun spacecraft frame (SCD); fill where not calibrated",
            units="nT", depend=["component_xyz"], labels="B_SCD_label", valid=(-70000.0, 70000.0),
            axis_names=["component"],
            notes="Empirical archive-derived effective correction (not flight calibration tables). "
                  "z is the spin axis, x is sunward in the spin plane. 9 Hz fluctuation accuracy is unvalidated "
                  "(validated only against 5-s PDS averages). See calibration_status and model_index."),
        var("B_SC", a["b_sc"], C.CDF_REAL4,
            "Pseudocalibrated magnetic field in the spinning spacecraft frame before despin",
            units="nT", depend=["component_xyz"], labels="B_SC_label", valid=(-70000.0, 70000.0), axis_names=["component"]),
        var("counts_signed", a["counts"], C.CDF_INT2,
            "Original signed MAG ADC counts as telemetered (no offsets removed)", units="counts",
            depend=["component_xyz"], labels="counts_label", valid=(-32767, 32767), axis_names=["component"]),
        var("spin_offset_counts", a["offset"], C.CDF_REAL4,
            "Local spin-fit x/y sensor offsets subtracted before calibration; fill where unsupported", units="counts",
            depend=["component_xy"], labels="offset_label", valid=(-4096.0, 4096.0), axis_names=["component"],
            var_type="support_data"),
        var("range", a["range"], C.CDF_UINT1, "MAG range (gain state) of the sample", var_type="support_data", valid=(0, 7)),
        var("spin_phase", a["spin_phase"], C.CDF_REAL4,
            "Spin phase of spacecraft x from sunward, from measured/estimated sun pulses", units="deg",
            var_type="support_data", valid=(0.0, 360.0)),
        var("spin_period", a["spin_period"], C.CDF_REAL4, "Spin period used for the sample", units="s",
            var_type="support_data", valid=(0.0, 60.0)),
        var("clock_s", a["clock_s"], C.CDF_REAL8, "Spacecraft clock of the sample (unwrapped mission counter)",
            units="s", var_type="support_data", valid=(0.0, 1e12)),
        var("calibration_valid", a["calibration_valid"], C.CDF_UINT1, "1 if B_SCD/B_SC are pseudocalibrated, else 0",
            var_type="support_data", valid=(0, 1)),
        var("calibration_status", a["status"], C.CDF_UINT1,
            "Reason code for calibration outcome (first failing check in precedence order)",
            var_type="support_data", valid=(0, len(CALIBRATION_STATUS) - 1), notes=STATUS_NOTE),
        var("model_index", a["model"], C.CDF_INT2,
            "Record number of the applied model in the calibration product lp_pcal_mag-models; fill if none",
            var_type="support_data", valid=(0, 1000), sentinel=-1),
        quality_var(a["quality"], MAG9_BITS, "sample"),
        var("telemetry_version", a["telemetry_version"], C.CDF_UINT1, "MAG/ER telemetry format version of the frame",
            var_type="support_data", valid=(1, 9)),
        *source_vars(a),
        var("source_sample_index", a["sample_index"], C.CDF_UINT1, "Sample number within the source record",
            var_type="support_data", valid=(0, 254)),
        var("component_xyz", np.arange(3, dtype=np.uint8), C.CDF_UINT1, "Vector component index (0=x, 1=y, 2=z)",
            var_type="support_data", rec_vary=False, valid=(0, 2), axis_names=["component"]),
        var("component_xy", np.arange(2, dtype=np.uint8), C.CDF_UINT1, "Spin-plane component index (0=x, 1=y)",
            var_type="support_data", rec_vary=False, valid=(0, 1), axis_names=["component"]),
        label_var("B_SCD_label", [f"B{c} SCD" for c in xyz], "B_SCD components"),
        label_var("B_SC_label", [f"B{c} SC" for c in xyz], "B_SC components"),
        label_var("counts_label", [f"b{c} counts" for c in xyz], "count components"),
        label_var("offset_label", ["x offset", "y offset"], "offset components"),
    ]


def mag9raw_variables(a):
    """Uncalibrated 9 Hz MAG: the same samples as mag9_variables, counts and telemetry support only."""
    xyz = ["x", "y", "z"]
    return [
        epoch_var(a["epoch"], "Collection time of each native 9 Hz MAG sample (TT2000); UTC from SPICE-reconstructed spacecraft clock"),
        var("counts_signed", a["counts"], C.CDF_INT2,
            "Original signed 9 Hz MAG ADC counts as telemetered (uncalibrated, no offsets removed)", units="counts",
            depend=["component_xyz"], labels="counts_label", valid=(-32767, 32767), axis_names=["component"],
            notes="Every native real-time sample with collection UTC, whether or not a pseudocalibration model applies. "
                  "No flight gain tables are available, so no physical field is given here; the pseudocalibrated field "
                  "for the same samples is in lp_pcal_mag-9hz (same Epoch and source identifiers)."),
        var("range", a["range"], C.CDF_UINT1, "MAG range (gain state) of the sample", var_type="support_data", valid=(0, 7)),
        var("spin_phase", a["spin_phase"], C.CDF_REAL4,
            "Spin phase of spacecraft x from sunward, from measured/estimated sun pulses", units="deg",
            var_type="support_data", valid=(0.0, 360.0)),
        var("spin_period", a["spin_period"], C.CDF_REAL4, "Spin period used for the sample", units="s",
            var_type="support_data", valid=(0.0, 60.0)),
        var("clock_s", a["clock_s"], C.CDF_REAL8, "Spacecraft clock of the sample (unwrapped mission counter)",
            units="s", var_type="support_data", valid=(0.0, 1e12)),
        quality_var(a["quality"], MAG9_BITS, "sample"),
        var("telemetry_version", a["telemetry_version"], C.CDF_UINT1, "MAG/ER telemetry format version of the frame",
            var_type="support_data", valid=(1, 9)),
        *source_vars(a),
        var("source_sample_index", a["sample_index"], C.CDF_UINT1, "Sample number within the source record",
            var_type="support_data", valid=(0, 254)),
        var("component_xyz", np.arange(3, dtype=np.uint8), C.CDF_UINT1, "Vector component index (0=x, 1=y, 2=z)",
            var_type="support_data", rec_vary=False, valid=(0, 2), axis_names=["component"]),
        label_var("counts_label", [f"b{c} counts" for c in xyz], "count components"),
    ]


def burst_variables(a):
    xyz = ["x", "y", "z"]
    return [
        epoch_var(a["epoch"], "Playback time: SPICE UTC of the telemetry frame that carried the burst sample (TT2000); "
                  "NOT the collection time", monotonic=False),
        epoch_var(a["epoch_collection"], "Collection time of the burst sample where a bounded clock correlation "
                  "covers it (TT2000); fill otherwise", name="Epoch_collection"),
        var("counts_signed", a["counts"], C.CDF_INT2, "Original signed 18 Hz burst MAG ADC counts (uncalibrated)",
            units="counts", depend=["component_xyz"], labels="counts_label", valid=(-32767, 32767),
            axis_names=["component"],
            notes="No burst calibration model passed independent validation, so no physical field is given."),
        var("range", a["range"], C.CDF_UINT1, "MAG range (gain state) of the sample", var_type="support_data", valid=(0, 7)),
        var("spin_phase", a["spin_phase"], C.CDF_REAL4, "Spin phase from the burst collection marker; fill if unsupported",
            units="deg", var_type="support_data", valid=(0.0, 360.0)),
        var("spin_period", a["spin_period"], C.CDF_REAL4, "Spin period from the burst collection marker",
            units="s", var_type="support_data", valid=(0.0, 60.0)),
        var("clock_s", a["clock_s"], C.CDF_REAL8, "Spacecraft clock at collection; fill where unknown",
            units="s", var_type="support_data", valid=(0.0, 1e12)),
        var("calibration_status", a["status"], C.CDF_UINT1, "Why the sample has no calibrated field",
            var_type="support_data", valid=(0, len(CALIBRATION_STATUS) - 1), notes=STATUS_NOTE),
        quality_var(a["quality"], BURST_BITS, "sample"),
        var("telemetry_version", a["telemetry_version"], C.CDF_UINT1, "MAG/ER telemetry format version",
            var_type="support_data", valid=(1, 9)),
        var("burst_number", a["burst_number"], C.CDF_INT4, "Burst number from the playback", var_type="support_data",
            valid=(0, 2_000_000_000)),
        var("burst_marker_id", a["burst_marker_id"], C.CDF_INT4, "Burst collection marker identifier",
            var_type="support_data", valid=(0, 2_000_000_000)),
        var("burst_packet_slot", a["packet_slot"], C.CDF_UINT1, "MAG packet slot within the playback frame",
            var_type="support_data", valid=(0, 254)),
        *source_vars(a),
        var("source_sample_index", a["sample_index"], C.CDF_UINT1, "Sample number within the source packet",
            var_type="support_data", valid=(0, 254)),
        var("component_xyz", np.arange(3, dtype=np.uint8), C.CDF_UINT1, "Vector component index (0=x, 1=y, 2=z)",
            var_type="support_data", rec_vary=False, valid=(0, 2), axis_names=["component"]),
        label_var("counts_label", [f"b{c} counts" for c in xyz], "count components"),
    ]


# --------------------------------------------------------------------------
# ER
# --------------------------------------------------------------------------

FLUX_UNITS = "cm^-2 s^-1 sr^-1 eV^-1"


def _er_cells(a, shape_depend, axis_names, what):
    d = dict(depend=shape_depend, axis_names=axis_names)
    return [
        var("flux", a["flux"], C.CDF_REAL4, f"Pseudocalibrated differential electron flux, midpoint of count quantization ({what})",
            units=FLUX_UNITS, valid=(0.0, 1e12), scaletyp="log", **d,
            notes="Empirical archive-derived effective response (not flight calibration). Fill where calibration_valid=0."),
        var("flux_lower", a["flux_lower"], C.CDF_REAL4, "Flux at the lower bound of the decompressed count interval",
            units=FLUX_UNITS, valid=(0.0, 1e12), scaletyp="log", var_type="support_data", **d),
        var("flux_upper", a["flux_upper"], C.CDF_REAL4, "Flux at the upper bound of the decompressed count interval",
            units=FLUX_UNITS, valid=(0.0, 1e12), scaletyp="log", var_type="support_data", **d),
        var("count_rate", a["count_rate"], C.CDF_REAL4, "Dead-time corrected count rate, interval midpoint",
            units="s^-1", valid=(0.0, 1e9), var_type="support_data", **d),
        var("count_rate_lower", a["count_rate_lower"], C.CDF_REAL4, "Count rate at the lower count bound",
            units="s^-1", valid=(0.0, 1e9), var_type="support_data", **d),
        var("count_rate_upper", a["count_rate_upper"], C.CDF_REAL4, "Count rate at the upper count bound",
            units="s^-1", valid=(0.0, 1e9), var_type="support_data", **d),
        var("counts_lower", a["counts_lower"], C.CDF_REAL4, "Lower bound of decompressed counts (prescale applied)",
            units="counts", valid=(0.0, 1e7), var_type="support_data", **d),
        var("counts_upper", a["counts_upper"], C.CDF_REAL4, "Upper bound of decompressed counts (prescale applied)",
            units="counts", valid=(0.0, 1e7), var_type="support_data", **d),
        var("count_code", a["code"], C.CDF_UINT1, "Original 8-bit compressed count code as telemetered",
            valid=(0, 254), var_type="support_data", **d),
        var("exposure", a["exposure"], C.CDF_REAL4, "Nominal integration (exposure) time of the cell", units="s",
            valid=(0.0, 100.0), var_type="support_data", **d),
        var("calibration_valid", a["calibration_valid"], C.CDF_UINT1, "1 if flux is pseudocalibrated, else 0",
            valid=(0, 1), var_type="support_data", **d),
        var("count_rate_valid", a["count_rate_valid"], C.CDF_UINT1, "1 if count_rate is valid, else 0",
            valid=(0, 1), var_type="support_data", **d),
    ]


def _er_time(a, what):
    return [
        epoch_var(a["epoch"], f"Midpoint of the {what} interval (TT2000)"),
        epoch_var(a["epoch_start"], f"Start of the {what} interval (TT2000)", name="Epoch_start"),
        epoch_var(a["epoch_stop"], f"Stop of the {what} interval (TT2000)", name="Epoch_stop"),
    ]


def er3d_variables(a):
    bins = er_angular_bins()
    cells = _er_cells(a, ["energy", "angle_bin"], ["energy_step", "angle_bin"], "15 energies x 88 angular bins")
    return [
        *_er_time(a, "3D accumulation snapshot (half spin)"),
        *cells,
        var("geometric_factor", a["geometric_factor"], C.CDF_REAL4, "Applied effective geometric factor of the cell",
            units="cm^2 sr", valid=(0.0, 1.0), var_type="support_data", depend=["energy", "angle_bin"],
            axis_names=["energy_step", "angle_bin"]),
        var("energy", a["energy"], C.CDF_REAL4, "Center energy of each of the 15 sweep steps", units="eV",
            var_type="support_data", valid=(1.0, 30000.0), axis_names=["energy_step"], scaletyp="log",
            notes="From the PDS 15-step energy table valid at the accumulation (see lp_pcal_er-energies)."),
        var("energy_valid", a["energy_valid"], C.CDF_UINT1, "1 if the energy assignment of the step is valid",
            var_type="support_data", valid=(0, 1), axis_names=["energy_step"], depend=["energy_step"]),
        var("energy_step", np.arange(15, dtype=np.uint8), C.CDF_UINT1, "Energy step index (0 = highest energy)",
            var_type="support_data", rec_vary=False, valid=(0, 14), axis_names=["energy_step"]),
        var("angle_bin", np.arange(88, dtype=np.uint8), C.CDF_UINT1, "ER 3D angular bin index",
            var_type="support_data", rec_vary=False, valid=(0, 87), axis_names=["angle_bin"],
            notes="Official 88-bin map: anode (16 x 22.5 deg in the instrument polar plane) by spin-phase sector."),
        var("angle_bin_anode", bins["anode_bin"].to_numpy(np.uint8), C.CDF_UINT1, "Anode of each angular bin",
            var_type="support_data", rec_vary=False, valid=(0, 15), axis_names=["angle_bin"]),
        var("angle_bin_phase_start", bins["phase_start_deg"].to_numpy(np.float32), C.CDF_REAL4,
            "Start of the bin's spin-phase sector", units="deg", var_type="support_data", rec_vary=False,
            valid=(0.0, 360.0), axis_names=["angle_bin"]),
        var("angle_bin_phase_stop", bins["phase_stop_deg"].to_numpy(np.float32), C.CDF_REAL4,
            "End of the bin's spin-phase sector", units="deg", var_type="support_data", rec_vary=False,
            valid=(0.0, 360.0), axis_names=["angle_bin"]),
        var("mode", a["mode"], C.CDF_UINT1, "Telemetry mode: 0 realtime, 1 burst playback", var_type="support_data",
            valid=(0, 1)),
        var("telemetry_version", a["telemetry_version"], C.CDF_UINT1, "ER telemetry format version",
            var_type="support_data", valid=(1, 9)),
        var("response_index", a["response"], C.CDF_INT2,
            "Record number of the applied response in lp_pcal_er-3d-response; fill if none",
            var_type="support_data", valid=(0, 1000), sentinel=-1),
        quality_var(a["quality"], ER_BITS, "accumulation (OR over cells)"),
        *source_vars(a),
    ]


def erpad_variables(a):
    cells = _er_cells(a, ["pitch_bin"], ["pitch_bin"], "16 pitch-angle bins")
    edges = np.arange(17, dtype=np.float32) * np.float32(11.25)
    return [
        *_er_time(a, "PAD sample"),
        *cells,
        var("geometric_factor", a["geometric_factor"], C.CDF_REAL4,
            "Applied effective geometric factor of the pitch bin (pooled anode response x 16 x bin occupancy)",
            units="cm^2 sr", valid=(0.0, 1.0), var_type="support_data", depend=["pitch_bin"], axis_names=["pitch_bin"],
            notes="Approximate PAD: uniform circular anodes, phase-averaged occupancy of the default 11.25-degree "
                  "pitch map, pooled 3D anode response. Per-bin pitch response is not validated; only the "
                  "omnidirectional aggregate was normalized and held-out tested."),
        var("pitch_bin", np.arange(16, dtype=np.uint8), C.CDF_UINT1, "Pitch-angle bin index (default pitch map)",
            var_type="support_data", rec_vary=False, valid=(0, 15), axis_names=["pitch_bin"]),
        var("pitch_angle", (edges[:-1] + edges[1:]) / 2, C.CDF_REAL4, "Center pitch angle of each bin",
            units="deg", var_type="support_data", rec_vary=False, valid=(0.0, 180.0), axis_names=["pitch_bin"]),
        var("pitch_angle_min", edges[:-1], C.CDF_REAL4, "Lower edge of each pitch bin", units="deg",
            var_type="support_data", rec_vary=False, valid=(0.0, 180.0), axis_names=["pitch_bin"]),
        var("pitch_angle_max", edges[1:], C.CDF_REAL4, "Upper edge of each pitch bin", units="deg",
            var_type="support_data", rec_vary=False, valid=(0.0, 180.0), axis_names=["pitch_bin"]),
        var("field_polar_angle", a["field_theta"], C.CDF_REAL4,
            "Mean polar angle of the magnetic field direction in the ER frame during the sample", units="deg",
            var_type="support_data", valid=(0.0, 180.0)),
        var("field_polar_angle_std", a["field_theta_std"], C.CDF_REAL4, "Spread of the field polar angle in the sample",
            units="deg", var_type="support_data", valid=(0.0, 180.0)),
        var("direction_valid", a["direction_valid"], C.CDF_UINT1,
            "1 if field-direction coverage and spread support the pitch mapping", var_type="support_data", valid=(0, 1)),
        var("anode_response", a["anode_response"], C.CDF_REAL4, "Pooled median 3D anode response for the energy step",
            units="cm^2 sr", var_type="support_data", valid=(0.0, 1.0)),
        var("n_anodes", a["n_anodes"], C.CDF_UINT1, "Anodes contributing to the pooled response",
            var_type="support_data", valid=(0, 16)),
        var("pitch_map_version", a["pitch_map_version"], C.CDF_UINT1, "Onboard pitch map version (0 = default)",
            var_type="support_data", valid=(0, 254)),
        var("energy", a["energy"], C.CDF_REAL4, "Center energy of the sweep step", units="eV",
            var_type="support_data", valid=(1.0, 30000.0)),
        var("energy_valid", a["energy_valid"], C.CDF_UINT1, "1 if the energy assignment is valid",
            var_type="support_data", valid=(0, 1)),
        var("energy_step", a["energy_step"], C.CDF_UINT1, "Energy step index (0 = highest energy)",
            var_type="support_data", valid=(0, 14)),
        var("sample", a["sample"], C.CDF_UINT1, "Sample number of the step within its accumulation",
            var_type="support_data", valid=(0, 254)),
        var("telemetry_version", a["telemetry_version"], C.CDF_UINT1, "ER telemetry format version",
            var_type="support_data", valid=(1, 9)),
        var("normalization_index", a["normalization"], C.CDF_INT2,
            "Record number of the applied cohort in lp_pcal_er-pad-models; fill if none",
            var_type="support_data", valid=(0, 1000), sentinel=-1),
        quality_var(a["quality"], ER_BITS, "record (OR over pitch bins)"),
        *source_vars(a),
    ]


# --------------------------------------------------------------------------
# applied offsets (daily calibration time series)
# --------------------------------------------------------------------------

def offsets_variables(a):
    shards, shard_index = np.unique(a["shard"].astype(str), return_inverse=True)
    command, command_index = np.unique(a["command_cohort"].astype(str), return_inverse=True)
    hardware, hardware_index = np.unique(a["hardware_cohort"].astype(str), return_inverse=True)
    return [
        epoch_var(a["epoch"], "Center of the offset-fit window (TT2000; clock interpolated to UTC from MAG samples)",
                  monotonic=False),
        epoch_var(a["epoch_start"], "Start of the offset-fit window", name="Epoch_start"),
        epoch_var(a["epoch_stop"], "Stop of the offset-fit window", name="Epoch_stop"),
        var("zero", a["zero"], C.CDF_REAL4, "Fitted constant x/y sensor offsets", units="counts",
            depend=["component_xy"], labels="offset_label", valid=(-4096.0, 4096.0), axis_names=["component"],
            notes="Rotating field plus linear trend fitted per range in 60-s windows; applied by interpolation to "
                  "samples within 60 s of a supported window center. Can absorb spin-synchronous signals."),
        var("offset_valid", a["offset_valid"], C.CDF_UINT1, "1 if the fit was identified and applied",
            var_type="support_data", valid=(0, 1)),
        var("residual_rms", a["residual_rms"], C.CDF_REAL4, "RMS residual of the fit", units="counts",
            var_type="support_data", valid=(0.0, 1e5)),
        var("n_samples", a["n_samples"], C.CDF_UINT2, "Samples in the window", var_type="support_data", valid=(0, 65534)),
        var("design_rank", a["design_rank"], C.CDF_UINT1, "Rank of the fit design matrix", var_type="support_data",
            valid=(0, 10)),
        var("condition", a["condition"], C.CDF_REAL4, "Condition number of the fit", var_type="support_data",
            valid=(0.0, 1e12)),
        var("range", a["range"], C.CDF_UINT1, "MAG range of the fit", var_type="support_data", valid=(0, 7)),
        var("mode", a["mode"], C.CDF_UINT1, "0 realtime (9 Hz), 1 burst (18 Hz)", var_type="support_data", valid=(0, 1)),
        var("burst_id", a["burst_id"], C.CDF_INT4, "Shard-local burst identifier (burst fits only)",
            var_type="support_data", valid=(0, 2_000_000_000)),
        var("clock_center", a["clock_center"], C.CDF_REAL8, "Window center, spacecraft clock", units="s",
            var_type="support_data", valid=(0.0, 1e12)),
        var("clock_start", a["clock_start"], C.CDF_REAL8, "Window start, spacecraft clock", units="s",
            var_type="support_data", valid=(0.0, 1e12)),
        var("clock_stop", a["clock_stop"], C.CDF_REAL8, "Window stop, spacecraft clock", units="s",
            var_type="support_data", valid=(0.0, 1e12)),
        var("offset_window", a["offset_window"], C.CDF_INT8,
            "60-s fit window number on the local 24-bit clock grid (clock_cycle * 2**25 removed)",
            var_type="support_data", valid=(0, 2**40), sentinel=-1),
        var("shard_index", shard_index.astype(np.uint16), C.CDF_UINT2,
            "Index into shard_name: the processing shard whose samples this fit was applied to",
            var_type="support_data", valid=(0, max(0, len(shards) - 1))),
        var("shard_name", list(shards), C.CDF_CHAR,
            "Processing shards (volume/sourcefile_firstrecord) of the pseudocalibration run",
            var_type="metadata", rec_vary=False, axis_names=["shard"]),
        var("command_cohort_index", command_index.astype(np.uint16), C.CDF_UINT2, "Index into command_cohort_name",
            var_type="support_data", valid=(0, max(0, len(command) - 1))),
        var("hardware_cohort_index", hardware_index.astype(np.uint16), C.CDF_UINT2, "Index into hardware_cohort_name",
            var_type="support_data", valid=(0, max(0, len(hardware) - 1))),
        var("command_cohort_name", [c or "none" for c in command], C.CDF_CHAR,
            "MAG/ER command cohort identifiers (hash of the commanded state)", var_type="metadata", rec_vary=False,
            axis_names=["cohort"]),
        var("hardware_cohort_name", [c or "none" for c in hardware], C.CDF_CHAR,
            "MAG hardware cohort identifiers (state hash : first clock)", var_type="metadata", rec_vary=False,
            axis_names=["cohort"]),
        var("component_xy", np.arange(2, dtype=np.uint8), C.CDF_UINT1, "Spin-plane component index (0=x, 1=y)",
            var_type="support_data", rec_vary=False, valid=(0, 1), axis_names=["component"]),
        label_var("offset_label", ["x offset", "y offset"], "offset components"),
    ]

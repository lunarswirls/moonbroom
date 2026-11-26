"""Calibration CDFs: the recovered coefficient banks exactly as the pipeline read them.

Record order matches the indices written into the science CDFs
(model_index, response_index, normalization_index), via products.load_banks.
Rejected rows are kept with accepted=0 so unsupported scopes stay visible.
"""

import numpy as np
import pandas as pd

from . import cdf as C
from .variables import var, epoch_var, label_var

ISO = lambda series: C.utc_iso_to_tt2000(  # noqa: E731
    pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
    .dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").where(pd.notna(series), None))


def _bool(series):
    return series.map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).to_numpy(np.uint8)


def _text(series, empty="none"):
    return [empty if (pd.isna(v) or str(v) == "") else str(v) for v in series]


def _real(series):
    return pd.to_numeric(series, errors="coerce").to_numpy(np.float64)


def mag_models_variables(banks, model_ids):
    """``model_ids`` maps calibration_model_id hash (from the data) -> bank row."""
    m = banks["mag"]
    accepted = (_bool(m["fit_valid"]) & _bool(m["validation_pass"])).astype(np.uint8)
    ids = ["not_applied"] * len(m)
    for digest, index in model_ids.items():
        ids[int(index)] = digest
    gain = np.stack([_real(m[f"gain_{a}"]) for a in "xyz"], 1)
    zero = np.stack([_real(m[f"zero_{a}"]) for a in "xyz"], 1)
    align = np.stack([np.stack([_real(m[f"align_{a}{b}"]) for b in "xyz"], 1) for a in "xyz"], 1)
    params = np.stack([_real(m[c]) for c in ("a", "b", "gz", "ox", "oy", "oz")], 1)
    real = lambda c, d, u=" ", v=(-1e30, 1e30): var(c, _real(m[c]), C.CDF_REAL8, d, units=u,  # noqa: E731
                                                     var_type="support_data", valid=v)
    return [
        epoch_var(ISO(m["valid_from"]), "Start of the model validity interval (TT2000)", monotonic=False),
        epoch_var(ISO(m["valid_to"]), "End of the model validity interval, exclusive (TT2000)", name="valid_to"),
        var("range", m["range"].to_numpy(np.uint8), C.CDF_UINT1, "MAG range the model applies to",
            var_type="support_data", valid=(0, 7)),
        var("gain", gain, C.CDF_REAL8, "Per-axis gain applied to offset-corrected counts", units="nT/count",
            depend=["component_xyz"], labels="xyz_label", valid=(0.0, 10.0), axis_names=["component"],
            notes="B_SC = alignment @ ((counts - spin_offset - zero) * gain); then rotated by spin phase into SCD."),
        var("zero", zero, C.CDF_REAL8, "Per-axis zero level", units="counts", depend=["component_xyz"],
            labels="xyz_label", valid=(-1e5, 1e5), axis_names=["component"]),
        var("alignment", align, C.CDF_REAL8, "Sensor-to-spacecraft alignment matrix [row, column]",
            depend=["component_xyz", "component_xyz"], valid=(-2.0, 2.0), axis_names=["row", "column"]),
        var("effective_parameters", params, C.CDF_REAL8,
            "Fitted planar model a, b, gz (nT/count) and ox, oy, oz (nT): Bx=a*cx-b*cy+ox, By=b*cx+a*cy+oy, Bz=gz*cz+oz",
            depend=["parameter"], labels="parameter_label", valid=(-1e5, 1e5), axis_names=["parameter"]),
        var("fit_valid", _bool(m["fit_valid"]), C.CDF_UINT1, "1 if training identified the model", var_type="support_data",
            valid=(0, 1)),
        var("validation_pass", _bool(m["validation_pass"]), C.CDF_UINT1, "1 if the held-out validation passed",
            var_type="support_data", valid=(0, 1)),
        var("accepted", accepted, C.CDF_UINT1, "1 if the pipeline applied this model (fit_valid and validation_pass)",
            var_type="support_data", valid=(0, 1)),
        var("high_frequency_validated", _bool(m["high_frequency_validated"]), C.CDF_UINT1,
            "Always 0: agreement with 5-s averages does not validate 9 Hz fluctuations", var_type="support_data",
            valid=(0, 1)),
        var("n_windows", _real(m["n_windows"]), C.CDF_REAL8, "Training reference windows", var_type="support_data",
            valid=(0.0, 1e9)),
        var("n_validation", _real(m["n_validation"]), C.CDF_REAL8, "Held-out validation windows",
            var_type="support_data", valid=(0.0, 1e9)),
        real("training_rmse_nt", "Training RMS error", "nT", (0.0, 1e5)),
        real("validation_rmse_nt", "Held-out validation RMS error", "nT", (0.0, 1e5)),
        real("max_validation_rmse_nt", "Acceptance threshold on validation RMS (additional-date recoveries)", "nT",
             (0.0, 1e5)),
        real("min_validation_windows", "Acceptance threshold on validation windows (additional-date recoveries)",
             v=(0.0, 1e9)),
        real("condition", "Condition number of the training design", v=(0.0, 1e30)),
        real("design_rank", "Rank of the training design", v=(0.0, 10.0)),
        real("reference_window_s", "Length of the 5-s PDS reference windows", "s", (0.0, 1e4)),
        real("reference_time_offset_s", "Time offset applied to the reference product", "s", (-1e4, 1e4)),
        real("n_secondary_validation", "Windows of an extra held-out date, if any", v=(0.0, 1e9)),
        real("secondary_validation_rmse_nt", "RMS error on the extra held-out date", "nT", (0.0, 1e5)),
        var("secondary_validation_pass", _bool(m["secondary_validation_pass"]), C.CDF_UINT1,
            "1 if the extra held-out date passed", var_type="support_data", valid=(0, 1)),
        epoch_var(ISO(m["training_start"]), "Start of training data (TT2000)", name="training_start"),
        epoch_var(ISO(m["training_stop"]), "End of training data (TT2000)", name="training_stop"),
        var("cohort", _text(m["cohort"]), C.CDF_CHAR, "Calibration cohort (month / operating version)",
            var_type="metadata"),
        var("training_date", _text(m["training_date"]), C.CDF_CHAR, "Training date", var_type="metadata"),
        var("validation_date", _text(m["validation_date"]), C.CDF_CHAR, "Held-out validation date",
            var_type="metadata"),
        var("secondary_validation_date", _text(m["secondary_validation_date"]), C.CDF_CHAR,
            "Extra held-out validation date", var_type="metadata"),
        var("reference_source", _text(m["source"]), C.CDF_CHAR,
            "PDS calibrated product used as training reference (lp-mag-calibrated data-lunarcrds)", var_type="metadata"),
        var("offset_model", _text(m["offset_model"]), C.CDF_CHAR, "Transverse offset procedure required by the model",
            var_type="metadata"),
        var("fit_reason", _text(m["fit_reason"]), C.CDF_CHAR, "Training outcome", var_type="metadata"),
        var("recovery_basis", _text(m["recovery_basis"]), C.CDF_CHAR, "How the model was recovered",
            var_type="metadata"),
        var("model_id", ids, C.CDF_CHAR,
            "SHA-256 identity of the model as written in the processing shards (calibration_model_id); "
            "'not_applied' if no released sample used it", var_type="metadata"),
        var("component_xyz", np.arange(3, dtype=np.uint8), C.CDF_UINT1, "Component index", var_type="support_data",
            rec_vary=False, valid=(0, 2), axis_names=["component"]),
        var("parameter", np.arange(6, dtype=np.uint8), C.CDF_UINT1, "Parameter index", var_type="support_data",
            rec_vary=False, valid=(0, 5), axis_names=["parameter"]),
        label_var("xyz_label", ["x", "y", "z"], "components"),
        label_var("parameter_label", ["a", "b", "gz", "ox", "oy", "oz"], "effective parameters"),
    ]


def _group_constant(group, column):
    values = group[column].dropna().unique()
    if len(values) > 1:
        raise ValueError(f"{column} varies inside a response group")
    return values[0] if len(values) else np.nan


def er_response_variables(banks):
    er, groups = banks["er"], banks["er_groups"]
    n = len(groups)
    cells = {c: np.full((n, 15, 88), np.nan) for c in
             ("geometric_factor_cm2_sr", "response_lower_median", "response_upper_median", "response_mad",
              "n_pairs", "n_accumulations", "n_validation", "validation_median_error")}
    flags = {c: np.zeros((n, 15, 88), np.uint8) for c in ("fit_valid", "validation_pass", "present")}
    energy = np.full((n, 15), np.nan)
    fill = C.FILL[C.CDF_TIME_TT2000]
    training = {c: np.full((n, 15, 88), fill, np.int64) for c in ("training_start", "training_stop")}
    scalars = {c: [] for c in ("valid_from", "valid_to", "source", "dead_time_s",
                               "max_deadtime_factor", "training_date", "validation_date", "calibration_kind")}
    for i, row in groups.iterrows():
        g = er.loc[er["cohort"].eq(row["cohort"]) & er["mode"].eq(row["mode"]) & er["kind"].eq(row["kind"])
                   & er["telemetry_version"].eq(row["telemetry_version"])]
        e, a = g["energy_step"].to_numpy(int), g["angle_bin"].to_numpy(int)
        for c in cells:
            cells[c][i, e, a] = pd.to_numeric(g[c], errors="coerce")
        flags["fit_valid"][i, e, a] = _bool(g["fit_valid"])
        flags["validation_pass"][i, e, a] = _bool(g["validation_pass"])
        flags["present"][i, e, a] = 1
        for c in training:
            training[c][i, e, a] = ISO(g[c].reset_index(drop=True))
        per_energy = g[["energy_step", "energy_ev"]].dropna().drop_duplicates()
        if per_energy["energy_step"].duplicated().any():
            raise ValueError("energy_ev varies within an energy step")
        energy[i, per_energy["energy_step"].to_numpy(int)] = per_energy["energy_ev"].to_numpy(float)
        for c in scalars:
            scalars[c].append(_group_constant(g, c))
    accepted = flags["fit_valid"] & flags["validation_pass"]
    d = dict(depend=["energy_step", "angle_bin"], axis_names=["energy_step", "angle_bin"], var_type="support_data")
    return [
        epoch_var(ISO(pd.Series(scalars["valid_from"])), "Start of the response validity interval (TT2000)"),
        epoch_var(ISO(pd.Series(scalars["valid_to"])), "End of the validity interval, exclusive (TT2000)", name="valid_to"),
        var("geometric_factor", cells["geometric_factor_cm2_sr"], C.CDF_REAL4,
            "Effective geometric factor (median response) per energy step and angular bin", units="cm^2 sr",
            valid=(0.0, 1.0), **{**d, "var_type": "data"}, display="spectrogram",
            notes="flux = count_rate / (geometric_factor * energy); fill where no training pairs."),
        var("response_lower_median", cells["response_lower_median"], C.CDF_REAL4,
            "Median response from lower count bounds", units="cm^2 sr", valid=(0.0, 1.0), **d),
        var("response_upper_median", cells["response_upper_median"], C.CDF_REAL4,
            "Median response from upper count bounds", units="cm^2 sr", valid=(0.0, 1.0), **d),
        var("response_mad", cells["response_mad"], C.CDF_REAL4, "Median absolute deviation of the response",
            units="cm^2 sr", valid=(0.0, 1.0), **d),
        var("n_pairs", cells["n_pairs"], C.CDF_REAL4, "Training count/flux pairs", valid=(0.0, 1e9), **d),
        var("n_accumulations", cells["n_accumulations"], C.CDF_REAL4, "Training accumulations", valid=(0.0, 1e9), **d),
        var("n_validation", cells["n_validation"], C.CDF_REAL4, "Held-out validation pairs", valid=(0.0, 1e9), **d),
        var("validation_median_error", cells["validation_median_error"], C.CDF_REAL4,
            "Held-out median relative error", valid=(0.0, 1e6), **d),
        var("fit_valid", flags["fit_valid"], C.CDF_UINT1, "1 if the cell response was identified", valid=(0, 1), **d),
        var("validation_pass", flags["validation_pass"], C.CDF_UINT1, "1 if the held-out validation passed",
            valid=(0, 1), **d),
        var("accepted", accepted, C.CDF_UINT1, "1 if the pipeline applied the cell response", valid=(0, 1), **d),
        var("present", flags["present"], C.CDF_UINT1, "1 if the bank has a row for the cell", valid=(0, 1), **d),
        var("energy", energy, C.CDF_REAL4, "Center energy of each step in the training data", units="eV",
            var_type="support_data", valid=(1.0, 30000.0), axis_names=["energy_step"], depend=["energy_step"]),
        var("telemetry_version", groups["telemetry_version"].to_numpy(np.uint8), C.CDF_UINT1,
            "ER telemetry version of the cohort", var_type="support_data", valid=(1, 9)),
        var("dead_time", np.asarray(scalars["dead_time_s"], float), C.CDF_REAL8, "Dead time used", units="s",
            var_type="support_data", valid=(0.0, 1.0)),
        var("max_deadtime_factor", np.asarray(scalars["max_deadtime_factor"], float), C.CDF_REAL8,
            "Largest accepted dead-time correction factor", var_type="support_data", valid=(1.0, 100.0)),
        var("training_start", training["training_start"], C.CDF_TIME_TT2000, "First training pair of the cell",
            units="ns", valid=(C.utc_iso_to_tt2000(["1998-01-01T00:00:00Z"])[0],
                               C.utc_iso_to_tt2000(["1999-12-31T23:59:59Z"])[0]), **d),
        var("training_stop", training["training_stop"], C.CDF_TIME_TT2000, "Last training pair of the cell",
            units="ns", valid=(C.utc_iso_to_tt2000(["1998-01-01T00:00:00Z"])[0],
                               C.utc_iso_to_tt2000(["1999-12-31T23:59:59Z"])[0]), **d),
        var("cohort", _text(groups["cohort"]), C.CDF_CHAR, "Calibration cohort", var_type="metadata"),
        var("mode", _text(groups["mode"]), C.CDF_CHAR, "Telemetry mode of the response", var_type="metadata"),
        var("kind", _text(groups["kind"]), C.CDF_CHAR, "ER product kind of the response", var_type="metadata"),
        var("training_date", _text(pd.Series(scalars["training_date"])), C.CDF_CHAR, "Training date",
            var_type="metadata"),
        var("validation_date", _text(pd.Series(scalars["validation_date"])), C.CDF_CHAR, "Held-out validation date",
            var_type="metadata"),
        var("reference_source", _text(pd.Series(scalars["source"])), C.CDF_CHAR,
            "PDS calibrated 3D flux product used for training (lp-er-calibrated data-3deleflux)", var_type="metadata"),
        var("energy_step", np.arange(15, dtype=np.uint8), C.CDF_UINT1, "Energy step index (0 = highest)",
            var_type="support_data", rec_vary=False, valid=(0, 14), axis_names=["energy_step"]),
        var("angle_bin", np.arange(88, dtype=np.uint8), C.CDF_UINT1, "ER 3D angular bin index",
            var_type="support_data", rec_vary=False, valid=(0, 87), axis_names=["angle_bin"]),
    ]


def pad_models_variables(banks):
    pad, groups = banks["pad"], banks["pad_groups"]
    n = len(groups)
    names = ("flux_scale", "time_offset_s", "n_training", "training_median_error", "training_p90_error",
             "n_validation", "validation_median_error", "validation_p90_error", "energy_ev")
    arrays = {c: np.full((n, 15), np.nan) for c in names}
    passed = np.zeros((n, 15), np.uint8)
    present = np.zeros((n, 15), np.uint8)
    dates = {"training_date": [], "validation_date": [], "pitch_bin_response_validated": []}
    for i, row in groups.iterrows():
        g = pad.loc[pad["cohort"].eq(row["cohort"])]
        e = g["energy_step"].to_numpy(int)
        if pd.Series(e).duplicated().any():
            raise ValueError("Duplicate PAD energy step in a cohort")
        for c in names:
            arrays[c][i, e] = pd.to_numeric(g[c], errors="coerce")
        passed[i, e] = _bool(g["validation_pass"])
        present[i, e] = 1
        for c in dates:
            dates[c].append(_group_constant(g, c))
    d = dict(depend=["energy_step"], axis_names=["energy_step"], var_type="support_data")
    return [
        epoch_var(ISO(groups["valid_from"]), "Start of the cohort validity interval (TT2000)"),
        epoch_var(ISO(groups["valid_to"]), "End of the validity interval, exclusive (TT2000)", name="valid_to"),
        var("flux_scale", arrays["flux_scale"], C.CDF_REAL8,
            "Aggregate PAD-to-omnidirectional flux normalization per energy step", valid=(0.0, 1e3),
            **{**d, "var_type": "data"},
            notes="Applied to every pitch bin alike; only the omnidirectional aggregate was held-out tested."),
        var("time_offset", arrays["time_offset_s"], C.CDF_REAL8, "Time offset of the omnidirectional reference",
            units="s", valid=(-1e4, 1e4), **d),
        var("n_training", arrays["n_training"], C.CDF_REAL8, "Training pairs", valid=(0.0, 1e9), **d),
        var("training_median_error", arrays["training_median_error"], C.CDF_REAL8, "Training median relative error",
            valid=(0.0, 1e6), **d),
        var("training_p90_error", arrays["training_p90_error"], C.CDF_REAL8, "Training 90th percentile error",
            valid=(0.0, 1e6), **d),
        var("n_validation", arrays["n_validation"], C.CDF_REAL8, "Held-out pairs", valid=(0.0, 1e9), **d),
        var("validation_median_error", arrays["validation_median_error"], C.CDF_REAL8,
            "Held-out median relative error", valid=(0.0, 1e6), **d),
        var("validation_p90_error", arrays["validation_p90_error"], C.CDF_REAL8, "Held-out 90th percentile error",
            valid=(0.0, 1e6), **d),
        var("energy", arrays["energy_ev"], C.CDF_REAL8, "Center energy of the step", units="eV",
            valid=(1.0, 30000.0), **d),
        var("validation_pass", passed, C.CDF_UINT1, "1 if held-out validation passed (applied by the pipeline)",
            valid=(0, 1), **d),
        var("present", present, C.CDF_UINT1, "1 if the bank has a row for the step", valid=(0, 1), **d),
        var("telemetry_version", groups["telemetry_version"].to_numpy(np.uint8), C.CDF_UINT1,
            "ER telemetry version of the cohort", var_type="support_data", valid=(1, 9)),
        var("pitch_bin_response_validated", _bool(pd.Series(dates["pitch_bin_response_validated"])), C.CDF_UINT1,
            "Always 0: individual pitch-bin responses are not validated", var_type="support_data", valid=(0, 1)),
        var("cohort", _text(groups["cohort"]), C.CDF_CHAR, "Calibration cohort", var_type="metadata"),
        var("training_date", _text(pd.Series(dates["training_date"])), C.CDF_CHAR, "Training date",
            var_type="metadata"),
        var("validation_date", _text(pd.Series(dates["validation_date"])), C.CDF_CHAR, "Held-out validation date",
            var_type="metadata"),
        var("energy_step", np.arange(15, dtype=np.uint8), C.CDF_UINT1, "Energy step index (0 = highest)",
            var_type="support_data", rec_vary=False, valid=(0, 14), axis_names=["energy_step"]),
    ]


def energy_table_variables(path):
    table = pd.read_csv(path, sep=r"\s+", header=None)
    unix = table.iloc[:, 0].to_numpy(float)
    iso = pd.to_datetime(unix, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [
        epoch_var(C.utc_iso_to_tt2000(list(iso)), "Time the sweep table took effect (from the Unix time column, "
                  "the basis used in processing)"),
        var("energy", table.iloc[:, 2:].to_numpy(np.float64), C.CDF_REAL8, "Center energy of the 15 sweep steps",
            units="eV", depend=["energy_step"], valid=(1.0, 30000.0), axis_names=["energy_step"],
            display="time_series"),
        var("unix_time", unix, C.CDF_REAL8, "Original Unix time column of er_energy_bins.tab", units="s",
            var_type="support_data", valid=(0.0, 2e9)),
        var("archive_utc", list(table.iloc[:, 1].astype(str)), C.CDF_CHAR,
            "Original UTC column of er_energy_bins.tab (can disagree with unix_time)", var_type="metadata"),
        var("energy_step", np.arange(15, dtype=np.uint8), C.CDF_UINT1, "Energy step index (0 = highest)",
            var_type="support_data", rec_vary=False, valid=(0, 14), axis_names=["energy_step"]),
    ]


def validation_summary_variables(calibration_dir):
    from pathlib import Path
    root = Path(calibration_dir)
    summary = pd.read_csv(root / "validation_summary.csv")
    cohorts = pd.read_csv(root / "cohorts.csv")
    roles = cohorts.pivot_table(index="cohort", columns="role", values="date", aggfunc=lambda s: ";".join(map(str, s)))
    summary = summary.join(roles, on="cohort")
    first = pd.to_datetime(summary["cohort"].str.slice(0, 7).str.replace("_", "-") + "-01", utc=True)
    return [
        epoch_var(C.utc_iso_to_tt2000(list(first.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))),
                  "First day of the cohort month (TT2000)", monotonic=False),
        var("mag_validation_windows", _real(summary["mag_validation_windows"]), C.CDF_REAL8,
            "MAG held-out validation windows", var_type="data", valid=(0.0, 1e9)),
        var("mag_rmse_nt", _real(summary["mag_rmse_nt"]), C.CDF_REAL8, "MAG held-out RMS error", units="nT",
            valid=(0.0, 1e5)),
        var("er_groups", _real(summary["er_groups"]), C.CDF_REAL8, "ER response groups validated", valid=(0.0, 1e9)),
        var("er_median_relative_error", _real(summary["er_median_relative_error"]), C.CDF_REAL8,
            "ER held-out median relative error", valid=(0.0, 1e6)),
        var("pad_energies", _real(summary["pad_energies"]), C.CDF_REAL8, "PAD energies validated", valid=(0.0, 100.0)),
        var("pad_median_relative_error", _real(summary["pad_median_relative_error"]), C.CDF_REAL8,
            "PAD held-out median relative error", valid=(0.0, 1e6)),
        var("cohort", _text(summary["cohort"]), C.CDF_CHAR, "Calibration cohort", var_type="metadata"),
        var("mag_ranges", _text(summary["mag_ranges"].astype(str)), C.CDF_CHAR, "MAG ranges validated",
            var_type="metadata"),
        var("training_dates", _text(summary.get("training", pd.Series(dtype=object))), C.CDF_CHAR,
            "Training date(s) of the cohort", var_type="metadata"),
        var("validation_dates", _text(summary.get("validation", pd.Series(dtype=object))), C.CDF_CHAR,
            "Held-out validation date(s) of the cohort", var_type="metadata"),
    ]

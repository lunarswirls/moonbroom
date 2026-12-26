# Lunar Prospector MAG recovery manuscript

This directory contains the analyses and figure generators for the recovery paper. The sibling LPMAG-Data-Recovery checkout holds the manuscript, numerical tables and rendered figures. The two checkouts can be in different locations. Set `LP_MANUSCRIPT` to the manuscript checkout before running any scripts. The scripts overwrite their corresponding output files. To test a run separately, point `LP_MANUSCRIPT` and `LP_RESULTS` at scratch directories and set `LP_WINDOWS` to the original validation windows.

## Setup

From the Moonbroom root, use a Python 3.11 or newer environment with the manuscript dependencies. The paths in recovery_paths.py are independent of the working directory. Running that module creates the output directories.

```sh
python -m pip install -e '.[manuscript]'
export LP_MANUSCRIPT="$PWD/../LPMAG-Data-Recovery"
export OPENBLAS_NUM_THREADS=1
scripts="$PWD/scripts/lp_recovery_manuscript"
python "$scripts/recovery_paths.py"
```

With the existing analysis environment, setting PYTHONPATH to the absolute path of Moonbroom's src directory also works. The local scripts read the following locations.

| Variable | Default or purpose |
| --- | --- |
| LP_MANUSCRIPT | Sibling LPMAG-Data-Recovery checkout. Tables go to analysis, figures to figures, caches to build. |
| LP_BUNDLE | /Volumes/T9/moon/lp_mager_pseudocal, including the corrected 30 January 1999 reference |
| LP_REFERENCE | Five-second mirror. The survey profiles use the mirror beside the bundle. Other local analyses use ~/Projects/moon/lpmag_l1b_5s_avg/raw. Setting this variable selects one mirror for both. |
| LP_RESULTS | ~/Projects/moon/LPMAG-Data-Recovery_outputs for the auxiliary tables and earlier surveys |
| LP_WINDOWS | validation_mission/windows under LP_RESULTS, containing the corrected daily comparisons |
| LP_HISTORY | ~/Projects/moon/lp_calibration_recovery/mission for historical calibration inputs and trusted caches |
| LP_LEVEL0 | Moonbroom data/pds_level0/archive for eclipse housekeeping |
| LP_WORKERS | Worker count for spectral, RMS, calibration and gradient sensitivity runs, default four |

The profile survey also needs the Ravat surface total-field TIFF next to the bundle. The validation and geometry routines require the Moonbroom calibration bank, attitude table and SPICE kernels. The cluster workflows in mission_validation and variability retain their own working directories.

## Regenerate from the manuscript tables

These commands need the existing CSVs in the manuscript analysis directory. A fresh manuscript checkout includes the figures and the two profile CSVs. Regenerate the remaining tables with the [reproduction guide](revision_methods.md) or copy the existing tables before redrawing figures. The commands below redraw Figures 5, 6, 8, 9, 10 and S2 and reproduce the gradient interval table.

```sh
python "$scripts/diagnostic_figures.py"
python "$scripts/plot_quiet_spectra.py"
python "$scripts/plot_archive_rms.py"
make -C "$LP_MANUSCRIPT" all
```

The 16 figures included in the manuscript and supplement were rendered with Matplotlib 3.10.8 except for the Reiner Gamma repeat passes, which used 3.11.2. Other versions can change the rendering even when the data agree.

## Analysis and figure map

Use the run order in the reproduction guide when starting from flight data. Several figures share intermediate tables. Each name is relative to this directory. The [reproduction guide](revision_methods.md) gives the full run order, selection rules and column definitions. The [instrument guide](instrument_events.md) describes the daily cache, housekeeping data and ER coverage.

| Output | Scripts and dependencies |
| --- | --- |
| Figures 1 and 2, recovery inventory | plot_mag_trends.py and coverage_audit.py |
| Figure 3 and validation statistics | mission_validation/compare_day.py on the cluster, then validation_audit.py and plot_mission_validation.py locally |
| Figure 4 | timing_19990130.py with both archived and corrected time tags |
| Figure 5 | frequency_response.py imports synthetic_mag.py, then diagnostic_figures.py |
| Figure 6 | quiet_spectra.py, spectral_summary.py, plot_quiet_spectra.py |
| Figure 7 and eclipse diagnostics | instrument_events.py, eclipse_temperature.py, instrument_summary.py and eclipse_electrons.py |
| Figures 8 and 9 | variance_loss.py, eclipse_phase.py with the instrument cache, then diagnostic_figures.py. Run spin_variance.py after variance_loss.py. |
| Figures 10 to 14 | reiner_repeat_pass.py, full_profile_search.py, site_repeat_passes.py, gradient_controls.py and diagnostic_figures.py |
| Figure S1 | rotation_census.py |
| Tables S6 and S7 and Figure S2 | refit_audit.py, archive_rms.py after validation_audit.py, then plot_archive_rms.py |
| Table S8 | gradient_spin.py after gradient_controls.py. This also checks the original gradient peaks and preservation of each vector mean. |

Run `diagnostic_figures.py` once after generating the frequency response, eclipse phase, variance loss and gradient tables. The two profile tables from full_profile_search.py can be reused when the inputs and selections are unchanged. The full-mission wake increment study is in variability/study_variability_full.py.

The default plot_mission_validation.py uses whole-date roles in build/validation. The optional --legacy flag uses the older per-range classifications in LP_RESULTS/mission_validation/results and writes mag_mission_validation_legacy separately. check_windows.py inspects cached refit windows. review_rms.py fits harmonics inside each test interval as an exploratory check. The manuscript test uses neighboring intervals in archive_rms.py. None of these scripts changes the released coefficients.

## Additional analyses

- `compare_mag_archive.py` compares selected November passes with five-second reference data. The `mission_validation` directory contains the full survey and the original January timing checks.
- `study_variability.py` generates the earlier variability survey. `study_wake_reference.py` and `native_wake_increments.py` use its window cache. The separate `variability` directory contains the cluster survey.
- `site_gradients.py` supplies the profile geometry and an exploratory gradient comparison. `additional_tracks.py` uses the monthly calibration extracts and the local Ravat raster under `~/Projects/moon`.
- `reiner_gamma_maps.py` reproduces the earlier inversion maps using the GravMagSphere checkout and its fitted dipoles. These maps are separate from the repeat-pass comparison in Figure 11.

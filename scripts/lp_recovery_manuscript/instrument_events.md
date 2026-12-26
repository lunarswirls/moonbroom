# Lunar Prospector gain changes and eclipse crossings

The gain and eclipse figure and the instrument diagnostics in the supplement use the v01 pseudocalibration bundle. The analysis reads the flight products without modifying them. Reconstruction of the flagged sample is confined to the gain diagnostic.

See the [script index](README.md) for setup and the [reproduction guide](revision_methods.md) for the other analyses.

## Reproduction

Run from the LPMAG-Data-Recovery repository root with Python, cdflib, NumPy, pandas, SciPy and Matplotlib. The manuscript build also requires latexmk and the project's TeX dependencies. The paths below are the defaults. Set the corresponding environment variables to use other locations.

| Variable | Input directory |
| --- | --- |
| `LP_BUNDLE` | `/Volumes/T9/moon/lp_mager_pseudocal` |
| `LP_REFERENCE` | `$HOME/Projects/moon/lpmag_l1b_5s_avg/raw` |
| `LP_LEVEL0` | `$MOONBROOM/data/pds_level0/archive` |

```sh
export LP_MANUSCRIPT="$PWD"
export MOONBROOM="$PWD/../moonbroom"
export LP_SCRIPTS="$MOONBROOM/scripts/lp_recovery_manuscript"
python "$LP_SCRIPTS/recovery_paths.py"
python "$LP_SCRIPTS/instrument_events.py"
python "$LP_SCRIPTS/eclipse_temperature.py"
python "$LP_SCRIPTS/instrument_summary.py"
python "$LP_SCRIPTS/eclipse_electrons.py"
make all
```

instrument_events.py writes daily event arrays under `build/instrument_cache`. It uses the corrected 30 January 1999 reference in the bundle. Optional YYYYMMDD arguments restrict processing to selected days for diagnostics. The later commands read all cached dates. Use a fresh cache when changing inputs and process all 566 days before generating the mission summaries. The full run contains 422,784,054 MAG samples, 41,190 matched gain changes, 2,172 entries and 2,103 exits.

eclipse_temperature.py uses the MAG source record indices to recover temperature and spacecraft currents from merged telemetry. instrument_summary.py generates `figures/instrument_events.pdf` and the MAG tables. The last Python command checks ER coverage and prints the median of the individual sunlit to shadowed ratios for each direction.

## Output tables

- `instrument_summary.csv` reports medians by gain direction or eclipse direction. Sample 0 begins the new range. D is the norm of the vector prediction error from the next two samples. The step estimates exclude sample 0. Eclipse contrasts subtract the mean change at the two control epochs from the change at the crossing. Blank confidence limits indicate that no interval was calculated.
- `eclipse_monthly.csv` gives control-adjusted changes by UTC month. The confidence limits in both tables are pointwise percentiles from 2,000 resamples of whole UTC days.
- `eclipse_housekeeping.csv` pairs changes in each engineering monitor with the adjusted spacecraft Y offset. A constant monitor contrast has no defined rank correlation. These currents describe spacecraft power and structure circuits. They do not measure ambient plasma collection.
- `eclipse_er_coverage.csv` lists all 58 selected MAG crossings on the nine dates with low-energy ER coverage. Epochs are in seconds from UTC midnight. An entry has `entry_sign` equal to 1 and an exit has −1. The pre and post intervals span 120 to 30 s before and 30 to 120 s after the crossing. The counts `n_pre` and `n_post` give the number of complete, valid ER distributions. The suffixes 7, 13 and 65 denote 7.241, 12.548 and 65.278 eV. Rates in counts per second are means across 88 angular bins followed by the median across distributions. Blanks denote unavailable observations. Only 44 crossings have both intervals. No rates were interpolated or converted to spacecraft potential.

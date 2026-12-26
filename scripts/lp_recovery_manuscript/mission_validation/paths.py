"""Locations for the mission-wide five-second validation (run on Kebne; table_s1.py runs locally).

WORK holds the downloaded PDS five-second archive, per-day comparison windows and aggregated results; it
sits beside the moonbroom checkout (Kebne: /proj/nobackup/amitis/dany/moon/LP_mager/validation_mission).
The aggregated results are copied to T9_RESULTS for the manuscript figure and tables.
"""
import os
from pathlib import Path

MB = Path(__file__).resolve().parents[3]                 # moonbroom checkout
WORK = MB.parent / "validation_mission"
PDS = WORK / "pds_5s"                                     # PDS PPI lp-mag-calibrated/data-lunarcrds MA*.TAB mirror
WINDOWS = WORK / "windows"                                # compare_day.py output, one file per day
RESULTS = WORK / "results"                                # aggregate.py, ecdf.py, table1.py, tail_stats.py output
T9_RESULTS = Path(os.getenv("LP_RESULTS", Path.home() / "Projects/moon/LPMAG-Data-Recovery_outputs")).expanduser() / "mission_validation/results"
BANK = MB / "calibration" / "mag_models.csv"
# Archive files replaced by manually corrected copies (built by scripts/pds_release/correct_reference.py and
# shipped in the bundle's calibration/reference/).
CORRECTED = {"MA990130.TAB": MB / "output/pds_release_work/reference/MA990130_corrected.TAB"}


def reference_file(name):
    """Archive file to validate against: the corrected copy where one exists, else the PDS original."""
    return CORRECTED.get(name, PDS / name)

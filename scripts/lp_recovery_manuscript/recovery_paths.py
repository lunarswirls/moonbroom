"""Paths for local LP recovery analyses. SLURM jobs retain their own paths."""
import os
from pathlib import Path


def location(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


MOONBROOM = location("MOONBROOM", Path(__file__).resolve().parents[2])
ROOT = location("LP_MANUSCRIPT", MOONBROOM.parent / "LPMAG-Data-Recovery")
ANALYSIS = ROOT / "analysis"
FIGURES = ROOT / "figures"
BUILD = ROOT / "build"

PROJECT = Path.home() / "Projects/moon"
RESULTS = location("LP_RESULTS", PROJECT / "LPMAG-Data-Recovery_outputs")
WINDOWS = location("LP_WINDOWS", RESULTS / "validation_mission/windows")
HISTORY = location("LP_HISTORY", PROJECT / "lp_calibration_recovery/mission")
BUNDLE = location("LP_BUNDLE", "/Volumes/T9/moon/lp_mager_pseudocal")
DATA = BUNDLE / "data"
REFERENCE = location("LP_REFERENCE", PROJECT / "lpmag_l1b_5s_avg/raw")
# The original profile survey used the mirror adjacent to the v01 bundle.
PROFILE_REFERENCE = location("LP_REFERENCE", BUNDLE.parent / "lpmag_l1b_5s_avg/raw")
LEVEL0 = location("LP_LEVEL0", MOONBROOM / "data/pds_level0/archive")


if __name__ == "__main__":
    for directory in (ANALYSIS, FIGURES, BUILD, RESULTS):
        directory.mkdir(parents=True, exist_ok=True)
        print(directory)

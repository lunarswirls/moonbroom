"""Settings shared by the three PDS release stages. Edit here, not in the stage scripts.

Metadata marked CONFIRM must be checked by the data provider before delivery to PDS.
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from moonbroom.pds import release as R  # noqa: E402
from moonbroom.pds import products as P  # noqa: E402

# --- paths (Kebne layout) ---------------------------------------------------
RUN_DIR = REPO / "output" / "kebne_lp" / "mission_processed_sunpulse"
CALIBRATION_DIR = REPO / "calibration"
WORK_DIR = REPO / "output" / "pds_release_work"
BUNDLE_DIR = REPO / "output" / "pds_bundle" / "lp_mager_pseudocal"
REFERENCE_DIR = WORK_DIR / "reference"   # written by correct_reference.py, copied into calibration/reference/

# --- identifiers --------------------------------------------------------------
BUNDLE_LID = "urn:nasa:pds:lp_mager_pseudocal"   # CONFIRM: placeholder until PPI assigns the bundle LID
BUNDLE_VID = "1.0"
COLLECTION_VID = "1.0"
PRODUCT_VID = "1.0"
DATA_VERSION = "01"                               # file name _vNN and ISTP Data_version

# --- provider metadata ----------------------------------------------------------
AUTHOR_LIST = "Waller, Dany"
PI_NAME = "R. Lin"     # LP MAG/ER experiment lead per the PDS3 instrument catalog (LP_00NN/catalog/mgerinst.cat)
PI_AFFILIATION = "University of California, Berkeley"   # same source
GENERATED_BY = "moonbroom LP MAG/ER pseudocalibration"
PUBLICATION_YEAR = 2026
RELEASE_DATE = "2026-11-26"
MODIFICATION_DESCRIPTION = "First release of the LP MAG/ER pseudocalibration archive."
KEYWORDS = ["Lunar Prospector", "magnetometer", "electron reflectometer", "Moon", "pseudocalibration"]
RULES_OF_USE = ("Cite this bundle and the original Lunar Prospector MAG (Acuna, Hood) and ER (Mitchell) PDS "
                "archives. Read the SIS caveats before scientific use.")                 # CONFIRM
ACKNOWLEDGEMENT = ("Original Lunar Prospector data from the NASA PDS Planetary Plasma Interactions Node.")  # CONFIRM
BUNDLE_TITLE = "Lunar Prospector MAG/ER Pseudocalibrated Native-Resolution Archive"
BUNDLE_DESCRIPTION = (
    "Native-resolution Lunar Prospector magnetometer (9 Hz real-time, 18 Hz burst) and electron reflectometer "
    "(3D and pitch-angle) data decoded from the PDS3 Level-0 merged telemetry and pseudocalibrated with "
    "empirical coefficient banks recovered against the PDS calibrated archives, together with those banks and "
    "the applied MAG spin-offset fits.")
CAVEAT = (
    "Pseudocalibration: empirical archive-derived corrections trained and validated on held-out dates against "
    "the PDS 5-s MAG and 80-s ER 3D products. They are not flight calibration tables. Native-rate (9/18 Hz) MAG "
    "fluctuation accuracy and individual PAD pitch-bin response are unvalidated. Burst MAG is uncalibrated.")

# --- burst MAG time basis -------------------------------------------------------
BURST_TIME_BASIS = "playback"  # files keyed by playback frame UTC; collection UTC known for ~3 % of samples


def settings():
    run = json.loads((RUN_DIR / "run.json").read_text())
    manifest = json.loads((CALIBRATION_DIR / "manifest.json").read_text())["files"]
    return dict(
        bundle_lid=BUNDLE_LID, bundle_vid=BUNDLE_VID, collection_vid=COLLECTION_VID, product_vid=PRODUCT_VID,
        data_version=DATA_VERSION, author_list=AUTHOR_LIST, pi_name=PI_NAME, pi_affiliation=PI_AFFILIATION,
        generated_by=GENERATED_BY, publication_year=PUBLICATION_YEAR, release_date=RELEASE_DATE,
        modification_description=MODIFICATION_DESCRIPTION, keywords=KEYWORDS, rules_of_use=RULES_OF_USE,
        acknowledgement=ACKNOWLEDGEMENT, bundle_title=BUNDLE_TITLE, bundle_description=BUNDLE_DESCRIPTION,
        caveat=CAVEAT, run_fingerprint=run["fingerprint"], bank_manifest=manifest,
        software_version=f"moonbroom.pds {R.package_hash()}")


def check_banks_match_run():
    """The local banks must be byte-identical to the ones the pipeline run used."""
    run = json.loads((RUN_DIR / "run.json").read_text())
    used = {Path(item["path"]).name: item["sha256"] for item in run["auxiliary"]}
    manifest = json.loads((CALIBRATION_DIR / "manifest.json").read_text())["files"]
    for item in manifest:
        name = Path(item["path"]).name
        if name in used and used[name] != item["sha256"]:
            raise ValueError(f"{name} differs from the bank used by the pipeline run")
    missing = {"mag_models.csv", "er_3d_models.csv", "pad_models.csv", "er_energy_bins.tab"} - set(used)
    if missing:
        raise ValueError(f"run.json does not list {sorted(missing)}")

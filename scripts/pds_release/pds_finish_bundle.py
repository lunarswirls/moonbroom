"""
Stage 3 of the PDS release: calibration banks, SIS document, collections and bundle label.

Requires every day summary from stage 2. Writes the static calibration CDFs
(record order = indices used by the data), the SIS generated from the actual
variable definitions, all collection inventories/labels, the context
collection, readme.txt and the bundle label, then re-checks every CDF's
layout and that each inventory member has a file and a label.
"""

import json
import pickle

import numpy as np

from release_settings import WORK_DIR, BUNDLE_DIR, CALIBRATION_DIR, REFERENCE_DIR, RUN_DIR, P, R, settings
from moonbroom.pds import cdf as C, labels as L, sis

ALLOW_INCOMPLETE = False   # True only for a test bundle built from a subset of days
EXPECTED_VOLUMES = 19

config = settings()
volumes = [json.loads(p.read_text()) for p in sorted((WORK_DIR / "stats").glob("lp_*.json"))]
if (len(volumes) != EXPECTED_VOLUMES or not all(v.get("complete") for v in volumes)) and not ALLOW_INCOMPLETE:
    raise SystemExit("Stage 1 is incomplete")
reduced_days = sorted({p.name for p in (WORK_DIR / "reduced").glob("*/*") if p.is_dir()})
summaries = {p.stem: json.loads(p.read_text()) for p in (WORK_DIR / "days").glob("*.json")}
missing = sorted(set(reduced_days) - set(summaries))
if missing and not ALLOW_INCOMPLETE:
    raise SystemExit(f"{len(missing)} days have no stage-2 summary, e.g. {missing[:5]}")
# every product whose stage-1 folder has the day must be in that day's summary (catches a product added later)
lacking = sorted((day, key) for day, s in summaries.items() for key in P.IDENTITY
                 if (WORK_DIR / "reduced" / P.reduced_name(key) / day).is_dir()
                 and key not in {item["product"] for item in s["products"]})
if lacking and not ALLOW_INCOMPLETE:
    raise SystemExit(f"{len(lacking)} day products missing from stage 2, e.g. {lacking[:5]}; resubmit stage 2")

# --- calibration banks ----------------------------------------------------------
model_ids = {}
for volume in volumes:
    for digest, index in volume["mag_model_ids"].items():
        if model_ids.setdefault(digest, index) != index:
            raise ValueError("MAG model hash maps to two bank rows across volumes")
banks = P.load_banks(CALIBRATION_DIR)
calibration = R.write_calibration_banks(BUNDLE_DIR, config, banks, CALIBRATION_DIR, model_ids)
references = R.write_reference_corrections(BUNDLE_DIR, config, REFERENCE_DIR)   # needs correct_reference.py

# --- collection members ------------------------------------------------------------
members = {name: [] for name in R.COLLECTIONS if name != "context"}
products = [item for s in summaries.values() for item in s["products"]]
for item in products + calibration + references:
    members[item["collection"]].append(item["lidvid"])
start = min(item["start"] for item in products + calibration)
stop = max(item["stop"] for item in products + calibration)

# --- accounting for the SIS ------------------------------------------------------------
accounting = {}
for volume in volumes:
    for key, value in volume["totals"].items():
        accounting[key] = accounting.get(key, 0) + value
for summary in summaries.values():
    for key, value in summary["counts"].items():
        accounting[key] = accounting.get(key, 0) + value
for key in P.IDENTITY:
    accounting[f"{key}_records_released"] = sum(i["records"] for i in products if i["product"] == key)
    accounting[f"{key}_files"] = sum(1 for i in products if i["product"] == key)
accounting["shards_processed"] = sum(v["shards_processed"] for v in volumes)
failures = [(f["shard"], f["error"]) for v in volumes for f in v["shards_failed"]]
clock_only = [s for v in volumes for s in v["clock_only_shards"]]
statuses = {s["shard"]: s for s in json.loads((RUN_DIR / "processing_status.json").read_text())}
failures = [(shard, error or statuses.get(shard, {}).get("error", "see processing_status.json"))
            for shard, error in failures]

# --- example variable definitions for the SIS (smallest day of each product) -----------
examples = {}
for key in P.IDENTITY:
    source = P.reduced_name(key)
    days = sorted((WORK_DIR / "reduced" / source).glob("*"), key=lambda d: sum(f.stat().st_size for f in d.glob("*.pkl")))
    if days:
        pieces = [pickle.loads(f.read_bytes()) for f in sorted(days[0].glob("*.pkl"))]
        examples[key] = R.PRODUCTS[key]["build"](P.sort_and_dedup(P.concat(pieces), P.IDENTITY[source], {}, source))
calibration_vars = {item["product"]: dict(title=R.CALIBRATION[item["product"]][0], variables=item["variables"])
                    for item in calibration}

# --- document collection -------------------------------------------------------------
document_dir = BUNDLE_DIR / "document"
document_dir.mkdir(parents=True, exist_ok=True)
counts = {name: lidvids for name, lidvids in members.items() if name != "document"}
counts["document"] = ["sis"]
text = sis.sis_text(config, R.PRODUCTS, examples, calibration_vars, accounting, failures, clock_only, counts)
sis_path = document_dir / "lp_pcal_sis.txt"
sis_path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
sis_lid = R.lid(config, "document", "lp_pcal_sis")
(document_dir / "lp_pcal_sis.xml").write_text(L.document_label(
    lid=sis_lid, vid=config["product_vid"], title=f"{config['bundle_title']} SIS", path=sis_path,
    meta=R.label_meta(config), description="Software interface specification: products, variables, quality "
    "flags, calibration banks, provenance and known gaps.", document_name="LP MAG/ER Pseudocalibration SIS"))
members["document"].append(f"{sis_lid}::{config['product_vid']}")

# --- collections and bundle -------------------------------------------------------------
collections = R.write_collections(BUNDLE_DIR, config, members, start, stop)
readme = (f"{config['bundle_title']}\n\n{config['bundle_description']}\n\n{config['caveat']}\n\n"
          "Start with document/lp_pcal_sis.txt. Collections:\n"
          + "".join(f"  {R.collection_dir(name)}/  {desc}\n" for name, (_, _, desc) in R.COLLECTIONS.items())
          + f"\nBundle {config['bundle_lid']}::{config['bundle_vid']}, generated {R.utc_now()}.\n")
R.write_bundle(BUNDLE_DIR, config, collections, start, stop, readme)

# --- final checks ---------------------------------------------------------------------
problems = []
for path in sorted(BUNDLE_DIR.rglob("*.cdf")):
    try:
        C.cdf_layout(path)
    except ValueError as error:
        problems.append(f"{path}: {error}")
    if not path.with_suffix(".xml").exists():
        problems.append(f"{path}: no label")
listed = {item["file"] for item in products + calibration}
on_disk = {str(p.relative_to(BUNDLE_DIR)) for p in BUNDLE_DIR.rglob("*.cdf")}
problems += [f"unlisted file {f}" for f in sorted(on_disk - listed)]
problems += [f"missing file {f}" for f in sorted(listed - on_disk)]
for item in references:
    path = BUNDLE_DIR / item["file"]
    problems += [f"{p}: missing" for p in (path, path.with_suffix(".xml")) if not p.exists()]
R.write_json(WORK_DIR / "bundle_report.json", dict(
    generated=R.utc_now(), start=C.tt2000_to_iso(start)[0], stop=C.tt2000_to_iso(stop)[0],
    members={k: len(v) for k, v in members.items()}, accounting=accounting, problems=problems,
    failures=len(failures), clock_only=len(clock_only), software_version=config["software_version"]))
print(json.dumps({k: len(v) for k, v in members.items()}), f"{len(problems)} problems", flush=True)
if problems:
    raise SystemExit("\n".join(problems[:50]))

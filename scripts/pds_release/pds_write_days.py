"""
Stage 2 of the PDS release: write the daily CDF/A files and their PDS4 labels.

Every day found under WORK_DIR/reduced is assigned to one array task
(round robin). For each product the volume pieces are concatenated, exact
repeats of a source record removed (counted), sorted by time and written to
BUNDLE_DIR/<collection>/YYYY/. A per-day summary goes to WORK_DIR/days/<day>.json;
days with a summary are skipped, so the stage can be resubmitted.
"""

import json
import os
import pickle
import time

from release_settings import WORK_DIR, BUNDLE_DIR, P, R, settings

TASK = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
TASKS = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
ONLY_DAYS = None       # e.g. ["19981212"] for a test
EXPECTED_VOLUMES = 19

stats = sorted((WORK_DIR / "stats").glob("lp_*.json"))
complete = [p for p in stats if json.loads(p.read_text()).get("complete")]
if len(complete) != EXPECTED_VOLUMES and ONLY_DAYS is None:
    raise SystemExit(f"Only {len(complete)} of {EXPECTED_VOLUMES} volumes are reduced; run stage 1 first")

config = settings()
days = sorted({p.name for p in (WORK_DIR / "reduced").glob("*/*") if p.is_dir()})
days = [d for d in days if ONLY_DAYS is None or d in ONLY_DAYS][TASK::TASKS]
print(f"task {TASK}/{TASKS}: {len(days)} days", flush=True)

for day in days:
    summary_path = WORK_DIR / "days" / f"{day}.json"
    if summary_path.exists():
        continue
    start = time.time()
    results, counts = [], {}
    for product in P.IDENTITY:
        parts = sorted((WORK_DIR / "reduced" / product / day).glob("*.pkl"))
        if not parts:
            continue
        pieces = []
        for path in parts:
            with path.open("rb") as f:
                pieces.append(pickle.load(f))
        arrays = P.sort_and_dedup(P.concat(pieces), P.IDENTITY[product], counts, product)
        results.append(R.write_day_product(BUNDLE_DIR, product, day, arrays, config))
    R.write_json(summary_path, dict(day=day, products=results, counts=counts,
                                    software_version=config["software_version"]))
    print(f"{day}: {len(results)} products, {time.time() - start:.0f} s", flush=True)

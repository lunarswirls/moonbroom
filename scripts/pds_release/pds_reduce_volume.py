"""
Stage 1 of the PDS release: reduce every processed shard of one archive volume.

Each shard's csv.gz tables become compact typed arrays per product, split by UTC
day and written as WORK_DIR/reduced/<product>/<YYYYMMDD>/<volume>_<seq>.pkl
(one file per product, day and flush, so a few thousand files in total).
Row accounting and the MAG model-hash map go to WORK_DIR/stats/<volume>.json.

Run as a Slurm array over volumes 1-19 (SLURM_ARRAY_TASK_ID), or set VOLUME.
"""

import json
import os
import pickle
import time
from collections import defaultdict

import numpy as np

from release_settings import RUN_DIR, WORK_DIR, CALIBRATION_DIR, P, R, check_banks_match_run

VOLUME = None          # e.g. "lp_0012"; None -> lp_00NN from SLURM_ARRAY_TASK_ID
SHARD_LIMIT = None     # process only the first N shards (testing)
OVERWRITE = False      # redo a volume whose stats file says it is complete

volume = VOLUME or f"lp_{int(os.environ['SLURM_ARRAY_TASK_ID']):04d}"
stats_path = WORK_DIR / "stats" / f"{volume}.json"
if stats_path.exists() and json.loads(stats_path.read_text()).get("complete") and not OVERWRITE:
    print(f"{volume} already reduced")
    raise SystemExit(0)
for stale in (WORK_DIR / "reduced").glob(f"*/*/{volume}_*.pkl"):
    stale.unlink()

check_banks_match_run()
banks = P.load_banks(CALIBRATION_DIR)
statuses = json.loads((RUN_DIR / "processing_status.json").read_text())
mine = sorted((s for s in statuses if s["shard"].startswith(volume + "/")), key=lambda s: s["shard"])
processed = [s for s in mine if s["status"] == "processed"][:SHARD_LIMIT]
print(f"{volume}: {len(processed)} processed shards of {len(mine)}", flush=True)

buffer = defaultdict(lambda: defaultdict(list))
sequence = defaultdict(int)
totals = defaultdict(int)
model_ids = {}
written = []


def flush(before=None):
    for product, days in buffer.items():
        for day in sorted(days):
            if before is not None and day >= before:
                continue
            parts = days.pop(day)
            directory = WORK_DIR / "reduced" / product / day
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{volume}_{sequence[(product, day)]:04d}.pkl"
            sequence[(product, day)] += 1
            with path.open("wb") as f:
                pickle.dump(P.concat(parts), f, protocol=pickle.HIGHEST_PROTOCOL)
            written.append(str(path.relative_to(WORK_DIR)))


start = time.time()
for number, status in enumerate(processed, start=1):
    products, stats = P.reduce_shard(RUN_DIR / "shards" / status["shard"], banks, status["shard"])
    for digest, index in stats.pop("mag_model_ids", {}).items():
        if model_ids.setdefault(digest, index) != index:
            raise ValueError(f"MAG model hash {digest} maps to two bank rows")
    for key, value in stats.items():
        totals[key] += value
    first_day = None
    for product, arrays in products.items():
        for day, part in P.split_by_day(arrays).items():
            buffer[product][day].append(part)
            first_day = day if first_day is None else min(first_day, day)
    # shards are chronological within a volume; keep the current and previous day open
    if first_day is not None:
        previous = (np.datetime64(f"{first_day[:4]}-{first_day[4:6]}-{first_day[6:]}") - np.timedelta64(1, "D")).astype(str)
        flush(before=previous.replace("-", ""))
    if number % 50 == 0:
        print(f"{volume}: {number}/{len(processed)} shards, {time.time() - start:.0f} s", flush=True)
flush()

R.write_json(stats_path, dict(
    volume=volume, complete=True, shards_total=len(mine), shards_processed=len(processed),
    shards_failed=[dict(shard=s["shard"], error=s.get("error") or s.get("message") or s.get("reason"))
                   for s in mine if s["status"] != "processed"],
    clock_only_shards=[s["shard"] for s in processed if s.get("clock_only")],
    totals=dict(totals), mag_model_ids=model_ids, files=written, seconds=round(time.time() - start, 1),
    software_version=R.package_hash()))
print(f"{volume}: done in {time.time() - start:.0f} s, {len(written)} files", flush=True)

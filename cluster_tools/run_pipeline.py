#!/usr/bin/env python3
"""Run uploaded LP telemetry through the existing Moonbroom pipelines on Kebne.

Only `prepare --fetch-support` permits network access, for kernels and OMNI.
Raw LP archive files are never downloaded by this driver.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(__file__).with_name("config.json")
sys.path.insert(0, str(REPO_ROOT / "src"))

from moonbroom.auxiliary_data import prepare_auxiliary_data
from moonbroom.mission_archive import file_hash, safe_relative, validate_plan, write_json
from moonbroom import mission_pipeline, mission_survey
from moonbroom.omni import prepare_omni_upstream


def read_config(path, keys=(), list_keys=()):
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text())
    for key in keys:
        if config.get(key):
            config[key] = str((path.parent / Path(config[key]).expanduser()).resolve())
    for key in list_keys:
        if key in config:
            config[key] = [str((path.parent / Path(p).expanduser()).resolve()) for p in config[key]]
    return config


def load_settings(path):
    settings = read_config(path, ("archive_directory", "work_directory", "kernel_directory",
                                 "omni_cache_directory", "pseudocalibration_config",
                                 "magnetopause_config", "omni_config", "auxiliary_manifest"))
    work = Path(settings["work_directory"])
    for name in ("archive_directory", "kernel_directory", "omni_cache_directory"):
        source = Path(settings[name])
        if work == source or work.is_relative_to(source) or source.is_relative_to(work):
            raise ValueError(f"Use a work_directory separate from {name}")
    return settings


@contextmanager
def run_lock(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".cluster.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another cluster stage is already using this work_directory") from None
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_uploaded_archive(directory):
    """Relocate paths in memory; original manifests and scientific hashes survive."""
    directory = Path(directory).resolve()
    inventory = directory / "inventory.json"
    manifest = directory / "downloads.json"
    plan = json.loads(inventory.read_text())
    downloads = json.loads(manifest.read_text())
    for catalog in plan["catalogs"]:
        # The uploader preserves the downloader's catalogs/ and archive/ layout.
        name = Path(catalog["path"]).name
        catalog["path"] = str(directory / "catalogs" / safe_relative(name))
    validate_plan(plan)  # Recheck catalog hashes and inventory/catalog agreement.
    expected = {row["relative_path"].lower(): row for row in plan["products"]}
    seen = set()
    for row in downloads:
        relative = safe_relative(row["relative_path"])
        key = relative.lower()
        if key in seen or key not in expected:
            raise ValueError(f"Unexpected or duplicate download entry: {relative}")
        seen.add(key)
        if row["status"] != "available" or row["md5"] != expected[key]["md5"]:
            raise ValueError(f"Upload a complete, verified download: {relative}")
        root = directory / "archive"
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Archive path escapes the upload directory: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"Uploaded archive file is missing: {path}")
        if "bytes" in row and path.stat().st_size != row["bytes"]:
            raise ValueError(f"Uploaded file size differs from downloads.json: {path}")
        row["path"] = str(path)
    if seen != set(expected):
        raise ValueError("Upload all files and both manifests from the local download")
    return plan, downloads


def build_configs(settings):
    work = Path(settings["work_directory"])
    config_dir = work / "configs"
    pseudo = read_config(settings["pseudocalibration_config"],
                         ("mag_bank", "er_bank", "pad_bank", "energy_bins"), ("kernels",))
    pseudo.update(archive_directory=settings["archive_directory"],
                  output_directory=str(work / "mission_processed_sunpulse"))
    pseudo["kernels"] = [str(Path(settings["kernel_directory"]) / Path(p).name) for p in pseudo.get("kernels", [])]
    # Compute jobs call process_mission directly, without its CLI's download step.
    pseudo.pop("auxiliary_manifest", None)
    survey = read_config(settings["magnetopause_config"], ("attitude_csv", "geometry_csv"))
    survey.pop("native_paths", None)
    survey.update(mission_directory=pseudo["output_directory"],
                  output_directory=str(work / "magnetopause_survey"),
                  upstream_csv=str(work / "upstream_boundary_context.csv"),
                  omni_config=str(config_dir / "omni.json"), kernels=pseudo["kernels"])
    omni = read_config(settings["omni_config"])
    omni.update(cache_directory=settings["omni_cache_directory"],
                output_csv=survey["upstream_csv"],
                output_manifest=str(work / "upstream_boundary_context.manifest.json"), download=False)
    auxiliary = read_config(settings["auxiliary_manifest"])
    for entry in auxiliary["files"]:
        entry["path"] = str(Path(settings["kernel_directory"]) / Path(entry["path"]).name)
    auxiliary["output_manifest"] = str(work / "auxiliary_downloads.json")
    return dict(pseudocalibration=pseudo, magnetopause=survey, omni=omni, auxiliary=auxiliary)


def write_configs(settings, configs):
    directory = Path(settings["work_directory"]) / "configs"
    for name, config in configs.items():
        path = directory / (name + ".json")
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(f"Cluster configuration changed: {path}. Choose a new work_directory")
        write_json(path, config)


def verify_kernels(configs):
    pinned = {entry["path"]: entry for entry in configs["auxiliary"]["files"]}
    for path in configs["pseudocalibration"]["kernels"]:
        if path not in pinned:
            raise ValueError(f"Kernel is not in the pinned auxiliary manifest: {path}")
        entry = pinned[path]
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing kernel: {path}. Upload spice_kernels/ or run prepare --fetch-support on the login node")
        if file_hash(path) != entry["sha256"] or entry.get("bytes", Path(path).stat().st_size) != Path(path).stat().st_size:
            raise ValueError(f"Kernel differs from the pinned auxiliary manifest: {path}")


def check_omni_cache(config):
    """Check required cache presence without parsing full OMNI tables at submission."""
    from datetime import datetime as Date
    start = Date.fromisoformat(config["start_utc"].replace("Z", "+00:00"))
    stop = Date.fromisoformat(config["stop_utc"].replace("Z", "+00:00"))
    if start >= stop:
        raise ValueError("OMNI start_utc must precede stop_utc")
    month = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while month < stop:
        path = Path(config["cache_directory"]) / f"omni_min{month:%Y%m}.asc"
        if not path.is_file():
            raise FileNotFoundError(f"Missing OMNI cache: {path}. Upload the cache or run prepare --fetch-support on the login node")
        month = month.replace(year=month.year + 1, month=1) if month.month == 12 else month.replace(month=month.month + 1)


def archive_receipt(settings, plan, downloads):
    work = Path(settings["work_directory"])
    root = Path(settings["archive_directory"])
    write_json(work / "inputs" / "inventory.json", plan)
    write_json(work / "inputs" / "downloads.json", downloads)
    write_json(work / "transfer_provenance.json", dict(
        archive_directory=str(root), files=len(downloads),
        source_manifests=[dict(path=str(root / name), sha256=file_hash(root / name))
                          for name in ("inventory.json", "downloads.json")],
        path_policy="Resolve catalog basenames and archive relative_path below the uploaded directory; retain source hashes"))


def prepare(settings, configs, *, fetch_support=False):
    plan, downloads = load_uploaded_archive(settings["archive_directory"])
    archive_receipt(settings, plan, downloads)
    if fetch_support:
        print("Preparing pinned kernels and NASA/SPDF OMNI on the login node", flush=True)
        prepare_auxiliary_data(Path(settings["work_directory"]) / "configs/auxiliary.json")
    verify_kernels(configs)
    prepare_omni_upstream(dict(configs["omni"], download=fetch_support))
    mission_pipeline.preflight(configs["pseudocalibration"])
    print(f"Ready: {len(downloads)} uploaded LP files; kernels and upstream OMNI verified", flush=True)


def run_pseudocalibration(settings, configs):
    verify_kernels(configs)
    plan, downloads = load_uploaded_archive(settings["archive_directory"])
    archive_receipt(settings, plan, downloads)
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        print(f"Signal {signum}: finish the current shard, then stop for a resumable restart", flush=True)

    signals = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)
    previous = {number: signal.signal(number, request_stop) for number in signals}
    try:
        summary = mission_pipeline.process_mission(plan, downloads, configs["pseudocalibration"],
                                                   stop_requested=lambda: interrupted)
    except InterruptedError as error:
        print(str(error), flush=True)
        return 75
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["processing_complete"] else 1


def analysis_signature(configs):
    root = Path(configs["magnetopause"]["mission_directory"])
    inputs = [root / "run.json", root / "processing_status.json", root / "mission_status.json",
              Path(configs["omni"]["output_csv"]), Path(configs["omni"]["output_manifest"])]
    inputs.extend(Path(p) for p in configs["magnetopause"].get("kernels", []))
    inputs.extend(Path(configs["magnetopause"][k]) for k in ("geometry_csv", "attitude_csv")
                  if configs["magnetopause"].get(k))
    return dict(config=configs["magnetopause"],
                inputs=[dict(path=str(p), sha256=file_hash(p)) for p in inputs],
                code={p.name: file_hash(p) for p in sorted((REPO_ROOT / "src/moonbroom").glob("*.py"))})


def run_magnetopause(settings, configs):
    verify_kernels(configs)
    config = configs["magnetopause"]
    root = Path(config["mission_directory"])
    summary = json.loads((root / "mission_status.json").read_text())
    if not summary.get("processing_complete"):
        raise ValueError("Finish pseudocalibration without failed shards before running the magnetopause survey")
    # Offline regeneration is necessary when only the raw OMNI cache was copied.
    prepare_omni_upstream(configs["omni"])
    signature = analysis_signature(configs)
    receipt = Path(settings["work_directory"]) / "magnetopause_complete.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["signature"] != signature:
            raise ValueError("Existing magnetopause analysis inputs/code changed. Choose a new work_directory")
        for product in saved["products"]:
            if file_hash(product["path"]) != product["sha256"]:
                raise ValueError(f"Magnetopause output changed: {product['path']}")
        # The native shards are independently hashed again before reuse.
        for row in json.loads((root / "processing_status.json").read_text()):
            for product in row.get("products", []):
                if Path(product["path"]).name == "native_mag.csv.gz" and file_hash(root / product["path"]) != product["sha256"]:
                    raise ValueError(f"Native MAG shard changed: {product['path']}")
        print("Verified existing magnetopause analysis; no work repeated", flush=True)
        return 0
    attempt = Path(settings["work_directory"]) / "magnetopause_attempt.json"
    target = Path(config["output_directory"])
    if target.exists():
        if not attempt.exists() or json.loads(attempt.read_text()) != signature:
            raise ValueError("Existing survey output is not owned by this cluster run. Choose a new work_directory")
        # The survey is a streaming pass, rather than a resumable shard writer.
        # Preserve a previous interrupted pass before recomputing its tables.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        preserved = target.with_name(target.name + f".interrupted-{stamp}-{os.getpid()}")
        target.rename(preserved)
        print(f"Preserved interrupted survey at {preserved}", flush=True)
    write_json(attempt, signature)
    results = mission_survey.run_mission_survey(config)
    products = [dict(path=str(p), sha256=file_hash(p)) for p in sorted(Path(config["output_directory"]).iterdir()) if p.is_file()]
    write_json(receipt, dict(signature=signature, products=products))
    print(f"Wrote {len(results['windows'])} windows and {len(results['encounters'])} candidate intervals", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "pseudocalibration", "magnetopause"))
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    parser.add_argument("--fetch-support", action="store_true", help="prepare only: allow kernel and OMNI downloads on the login node")
    parser.add_argument("--target", choices=("all", "pseudocalibration", "magnetopause"), default="all", help="which job inputs to check")
    args = parser.parse_args(argv)
    if args.fetch_support and args.stage != "prepare":
        parser.error("--fetch-support is only valid for prepare")
    settings = load_settings(args.config)
    with run_lock(settings["work_directory"]):
        configs = build_configs(settings)
        write_configs(settings, configs)
        if args.stage == "prepare":
            prepare(settings, configs, fetch_support=args.fetch_support)
        elif args.stage == "check":
            verify_kernels(configs)
            if args.target in ("all", "pseudocalibration"):
                load_uploaded_archive(settings["archive_directory"])
                mission_pipeline.preflight(configs["pseudocalibration"])
            if args.target in ("all", "magnetopause"):
                check_omni_cache(configs["omni"])
            print("Cluster inputs found. Source and product checksums are verified by the processing jobs", flush=True)
        elif args.stage == "pseudocalibration":
            return run_pseudocalibration(settings, configs)
        else:
            return run_magnetopause(settings, configs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

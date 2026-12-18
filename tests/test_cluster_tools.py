"""Uploaded archive relocation, offline science execution and Slurm orchestration."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pandas as pd
import pytest

from cluster_tools import run_pipeline as cluster
from moonbroom.mission_archive import file_hash, write_json
from moonbroom.mission_pipeline import process_mission
from test_mission_pipeline import local_archive
from test_mission_survey import samples, write_parts
from test_omni import hro_record


def upload(tmp_path):
    local = tmp_path / "old-mac-location"
    local.mkdir()
    plan, downloads = local_archive(local)
    destination = tmp_path / "uploaded/pds_level0"
    (destination / "catalogs").mkdir(parents=True)
    shutil.copy2(local / "checksums.md5", destination / "catalogs/checksums.md5")
    shutil.copytree(local / "archive", destination / "archive")
    for row in downloads:
        row["bytes"] = Path(row["path"]).stat().st_size
    write_json(destination / "inventory.json", plan)
    write_json(destination / "downloads.json", downloads)
    # The old absolute paths must not provide a fallback for a broken transfer.
    shutil.rmtree(local)
    return destination


def offline_configs(tmp_path, archive):
    work = tmp_path / "work"
    settings = dict(archive_directory=str(archive), work_directory=str(work))
    pseudo = dict(archive_directory=str(archive), output_directory=str(work / "processed"),
                  clock_only=True, allow_uncalibrated=True, records_per_shard=64, halo_records=128, kernels=[])
    omni = dict(start_utc="1998-01-19T00:00:00Z", stop_utc="1998-01-19T00:02:00Z",
                cache_directory=str(tmp_path / "omni"), output_csv=str(work / "upstream.csv"),
                output_manifest=str(work / "upstream.manifest.json"), download=False)
    cache = Path(omni["cache_directory"])
    cache.mkdir()
    (cache / "omni_min199801.asc").write_text(hro_record() + hro_record(minute=1))
    return settings, dict(pseudocalibration=pseudo, omni=omni, auxiliary=dict(files=[]), magnetopause={})


def deny_network(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("The cluster compute path attempted network access")
    monkeypatch.setattr("moonbroom.mission_archive.urlopen", unexpected)
    monkeypatch.setattr("moonbroom.mission_archive.archive_links", unexpected)
    monkeypatch.setattr("moonbroom.omni.urlopen", unexpected)


def test_uploaded_archive_uses_relative_paths_and_keeps_original_manifests(tmp_path):
    archive = upload(tmp_path)
    original = {name: (archive / name).read_bytes() for name in ("inventory.json", "downloads.json")}
    plan, downloads = cluster.load_uploaded_archive(archive)
    assert all(Path(row["path"]).is_relative_to(archive) for row in downloads)
    assert plan["catalogs"][0]["path"] == str(archive / "catalogs/checksums.md5")
    for name, data in original.items():
        assert (archive / name).read_bytes() == data


@pytest.mark.parametrize("damage", ["missing", "duplicate", "traversal", "wrong_size"])
def test_invalid_upload_is_rejected_without_fetching(tmp_path, monkeypatch, damage):
    deny_network(monkeypatch)
    archive = upload(tmp_path)
    rows = json.loads((archive / "downloads.json").read_text())
    if damage == "missing":
        (archive / "archive" / rows[0]["relative_path"]).unlink()
    elif damage == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif damage == "traversal":
        rows[0]["relative_path"] = "../outside"
    else:
        rows[0]["bytes"] += 1
    write_json(archive / "downloads.json", rows)
    with pytest.raises((ValueError, FileNotFoundError)):
        cluster.load_uploaded_archive(archive)


def test_transferred_telemetry_processes_offline_and_resumes(tmp_path, monkeypatch):
    deny_network(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda *a, **kw: pytest.fail("Kebne jobs must not query free disk space"))
    archive = upload(tmp_path)
    settings, configs = offline_configs(tmp_path, archive)
    Path(settings["work_directory"]).mkdir()
    assert cluster.run_pseudocalibration(settings, configs) == 0
    output = Path(configs["pseudocalibration"]["output_directory"])
    complete = sorted(output.glob("shards/*/*/complete.json"))
    assert complete
    before = {p: p.stat().st_mtime_ns for p in complete}
    assert cluster.run_pseudocalibration(settings, configs) == 0
    assert before == {p: p.stat().st_mtime_ns for p in complete}
    receipt = json.loads((Path(settings["work_directory"]) / "transfer_provenance.json").read_text())
    assert len(receipt["source_manifests"]) == 2
    # Neither relocation nor shard reuse may hide a same-sized corrupt upload.
    source = next((archive / "archive").glob("*/merged/*/*.B"))
    data = bytearray(source.read_bytes()); data[-1] ^= 1; source.write_bytes(data)
    with pytest.raises(ValueError, match="Source hash mismatch"):
        cluster.run_pseudocalibration(settings, configs)


def test_interruption_stops_between_shards_and_preserves_resume(tmp_path):
    archive = upload(tmp_path)
    plan, downloads = cluster.load_uploaded_archive(archive)
    settings, configs = offline_configs(tmp_path, archive)
    config = configs["pseudocalibration"]
    calls = []

    def stop_after_one():
        calls.append(1)
        return len(calls) > 1

    with pytest.raises(InterruptedError, match="between shards"):
        process_mission(plan, downloads, config, stop_requested=stop_after_one)
    markers = list(Path(config["output_directory"]).glob("shards/*/*/complete.json"))
    assert len(markers) == 1
    timestamp = markers[0].stat().st_mtime_ns
    assert process_mission(plan, downloads, config)["processing_complete"]
    assert markers[0].stat().st_mtime_ns == timestamp


def test_prepare_from_copied_cache_is_offline(tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings, configs = offline_configs(tmp_path, upload(tmp_path))
    cluster.prepare(settings, configs)
    assert Path(configs["omni"]["output_csv"]).exists()
    cluster.check_omni_cache(configs["omni"])


def test_default_configs_link_calibration_to_offline_magnetopause(tmp_path):
    settings = cluster.load_settings(cluster.CONFIG_FILE)
    settings.update(work_directory=str(tmp_path / "work"), kernel_directory=str(tmp_path / "kernels"))
    configs = cluster.build_configs(settings)
    assert configs["magnetopause"]["mission_directory"] == configs["pseudocalibration"]["output_directory"]
    assert configs["magnetopause"]["upstream_csv"] == configs["omni"]["output_csv"]
    assert configs["omni"]["download"] is False
    assert "auxiliary_manifest" not in configs["pseudocalibration"]
    assert configs["pseudocalibration"]["local_spin_offsets"]
    assert configs["pseudocalibration"]["halo_records"] == 128
    cluster.write_configs(settings, configs)
    cluster.write_configs(settings, configs)
    configs["pseudocalibration"]["records_per_shard"] += 1
    with pytest.raises(ValueError, match="configuration changed"):
        cluster.write_configs(settings, configs)


def test_kernel_pins_are_verified_offline(tmp_path):
    kernel = tmp_path / "kernel.bsp"
    kernel.write_bytes(b"synthetic kernel for hashing, not SPICE")
    configs = dict(pseudocalibration=dict(kernels=[str(kernel)]),
                   auxiliary=dict(files=[dict(path=str(kernel), sha256=file_hash(kernel), bytes=kernel.stat().st_size)]))
    cluster.verify_kernels(configs)
    kernel.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="pinned auxiliary"):
        cluster.verify_kernels(configs)


def test_cluster_lock_prevents_concurrent_writers(tmp_path):
    with cluster.run_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another cluster stage"):
            with cluster.run_lock(tmp_path):
                pytest.fail("Concurrent writer acquired the work-directory lock")
    with cluster.run_lock(tmp_path):
        pass


def test_warning_requests_checkpoint_and_restores_signal_handler(tmp_path, monkeypatch):
    archive = upload(tmp_path)
    settings, configs = offline_configs(tmp_path, archive)
    Path(settings["work_directory"]).mkdir()
    previous = signal.getsignal(signal.SIGUSR1)

    def processing(plan, downloads, config, *, stop_requested):
        assert not stop_requested()
        signal.raise_signal(signal.SIGUSR1)
        assert stop_requested()
        raise InterruptedError("checkpointed")

    monkeypatch.setattr(cluster.mission_pipeline, "process_mission", processing)
    assert cluster.run_pseudocalibration(settings, configs) == 75
    assert signal.getsignal(signal.SIGUSR1) == previous


def survey_fixture(tmp_path):
    settings, configs = offline_configs(tmp_path, tmp_path / "unused-raw")
    work = Path(settings["work_directory"])
    root = Path(configs["pseudocalibration"]["output_directory"])
    root.mkdir(parents=True)
    paths = write_parts(root, samples())
    write_json(root / "run.json", dict(fingerprint="synthetic"))
    write_json(root / "mission_status.json", dict(processing_complete=True))
    statuses = [dict(status="processed", products=[dict(path=p.name, sha256=file_hash(p))]) for p in paths]
    # The survey identifies native products by their filename, so retain a
    # realistic directory tree for each independent native shard.
    for i, path in enumerate(paths):
        destination = root / f"shards/{i}/native_mag.csv.gz"
        destination.parent.mkdir(parents=True)
        path.rename(destination)
        statuses[i]["products"][0]["path"] = str(destination.relative_to(root))
    write_json(root / "processing_status.json", statuses)
    geometry = tmp_path / "geometry.csv"
    pd.DataFrame(dict(utc=pd.date_range("1998-01-19T00:00:30Z", periods=2, freq="min"),
                      X_GSE_RE=-60., Y_GSE_RE=0., Z_GSE_RE=0.)).to_csv(geometry, index=False)
    configs["magnetopause"] = dict(mission_directory=str(root), output_directory=str(work / "magnetopause"),
                                  upstream_csv=configs["omni"]["output_csv"], omni_config=str(work / "configs/omni.json"),
                                  field_frame="GSE", geometry_csv=str(geometry), kernels=[])
    cluster.write_configs(settings, configs)
    return settings, configs


def test_magnetopause_runs_offline_reuses_verified_outputs_and_rejects_mutation(tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings, configs = survey_fixture(tmp_path)
    assert cluster.run_magnetopause(settings, configs) == 0
    target = Path(configs["magnetopause"]["output_directory"])
    windows = pd.read_csv(target / "windows.csv")
    assert windows["region"].eq("tail_candidate").all()
    assert cluster.run_magnetopause(settings, configs) == 0
    native = next(Path(configs["magnetopause"]["mission_directory"]).glob("shards/*/native_mag.csv.gz"))
    native.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Native MAG shard changed"):
        cluster.run_magnetopause(settings, configs)


def test_interrupted_survey_is_preserved_before_retry(tmp_path, monkeypatch):
    deny_network(monkeypatch)
    settings, configs = survey_fixture(tmp_path)
    original = cluster.mission_survey.run_mission_survey
    target = Path(configs["magnetopause"]["output_directory"])

    def interrupted(config):
        target.mkdir()
        (target / "partial.csv").write_text("unfinished\n")
        raise InterruptedError("simulation of job termination")

    monkeypatch.setattr(cluster.mission_survey, "run_mission_survey", interrupted)
    with pytest.raises(InterruptedError):
        cluster.run_magnetopause(settings, configs)
    monkeypatch.setattr(cluster.mission_survey, "run_mission_survey", original)
    assert cluster.run_magnetopause(settings, configs) == 0
    preserved = list(target.parent.glob("magnetopause.interrupted-*"))
    assert len(preserved) == 1 and (preserved[0] / "partial.csv").read_text() == "unfinished\n"


def test_survey_refuses_incomplete_pseudocalibration(tmp_path):
    settings, configs = survey_fixture(tmp_path)
    root = Path(configs["magnetopause"]["mission_directory"])
    write_json(root / "mission_status.json", dict(processing_complete=False))
    with pytest.raises(ValueError, match="Finish pseudocalibration"):
        cluster.run_magnetopause(settings, configs)


def shell_environment(tmp_path):
    repo = tmp_path / "checkout with spaces"
    shutil.copytree(cluster.REPO_ROOT / "cluster_tools", repo / "cluster_tools", ignore=shutil.ignore_patterns("__pycache__"))
    module = repo / "src/moonbroom/mission_pipeline.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fake repository marker\n")
    binary = tmp_path / "bin"
    binary.mkdir()
    stub = "#!" + sys.executable + "\n" + '''import json, os, sys, signal, time
from pathlib import Path
record = dict(name=Path(sys.argv[0]).name, args=sys.argv[1:], cwd=os.getcwd())
path = Path(os.environ['CALLS'])
old = path.read_text().splitlines() if path.exists() else []
with path.open('a') as f: f.write(json.dumps(record)+'\\n')
if record['name'] == 'sbatch':
    if os.environ.get('FAIL_SBATCH'): raise SystemExit(9)
    print(str(100+sum(json.loads(x)['name']=='sbatch' for x in old))+';test-cluster')
else:
    if os.environ.get('WAIT_FOR_WARNING'):
        def stop(number, frame):
            time.sleep(.05)
            raise SystemExit(75)
        signal.signal(signal.SIGUSR1, stop)
        Path(os.environ['READY']).write_text('ready')
        while True: signal.pause()
    raise SystemExit(int(os.environ.get('PYTHON_EXIT', '0')))
'''
    for name in ("sbatch", "python-stub"):
        path = binary / name; path.write_text(stub); path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MOONBROOM_", "SLURM_"))}
    env.update(PATH=str(binary) + os.pathsep + os.environ["PATH"], CALLS=str(tmp_path / "calls.jsonl"),
               MOONBROOM_SKIP_MODULES="1", MOONBROOM_VENV="", MOONBROOM_PYTHON=str(binary / "python-stub"))
    return repo, env


def test_slurm_chain_creates_logs_and_uses_success_dependency(tmp_path):
    repo, env = shell_environment(tmp_path)
    result = subprocess.run(["bash", str(repo / "cluster_tools/submit_pipeline.sh"), "all", "--mem=7G"],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    records = [json.loads(x) for x in Path(env["CALLS"]).read_text().splitlines()]
    assert records[0]["args"][1:4] == ["check", "--target", "all"]
    jobs = [row for row in records if row["name"] == "sbatch"]
    assert len(jobs) == 2
    assert not any(x.startswith("--dependency") for x in jobs[0]["args"])
    assert "--dependency=afterok:100" in jobs[1]["args"]
    for job in jobs:
        assert "--mem=7G" in job["args"]
        assert "--account=hpc2n2026-292" in job["args"]
        output = next(x.split("=", 1)[1] for x in job["args"] if x.startswith("--output="))
        assert Path(output).parent.is_dir()
        assert Path(job["args"][-2]).samefile(repo)


def test_requested_cluster_modules_and_environment_are_activated(tmp_path):
    repo, env = shell_environment(tmp_path)
    venv = tmp_path / "cluster environment"
    (venv / "bin").mkdir(parents=True)
    activation = venv / "bin/activate"
    activation.write_text('export VIRTUAL_ENV="$MOONBROOM_VENV"\nprintf activated > "$ACTIVATION_MARKER"\n')
    module_calls = tmp_path / "modules.txt"
    marker = tmp_path / "activated"
    env.pop("MOONBROOM_SKIP_MODULES")
    env.update(MOONBROOM_REPO_ROOT=str(repo), MOONBROOM_VENV=str(venv),
               MODULE_CALLS=str(module_calls), ACTIVATION_MARKER=str(marker))
    command = '''module() {
    printf '%s\\n' "$*" >> "$MODULE_CALLS"
    if [[ $1 == purge ]]; then echo 'sticky site-module notice' >&2; fi
}
source "$MOONBROOM_REPO_ROOT/cluster_tools/environment.sh"
printf '%s\\n' "$VIRTUAL_ENV"
moonbroom_run_stage pseudocalibration "$MOONBROOM_REPO_ROOT/cluster_tools/config.json"
'''
    result = subprocess.run(["bash", "-c", command], cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert module_calls.read_text().splitlines() == ["purge", "load GCCcore/14.3.0 Python/3.13.5"]
    assert marker.read_text() == "activated"
    assert str(venv) in result.stdout
    assert "sticky site-module notice" not in result.stderr


def test_failed_submission_does_not_queue_analysis(tmp_path):
    repo, env = shell_environment(tmp_path)
    env["FAIL_SBATCH"] = "1"
    result = subprocess.run(["bash", str(repo / "cluster_tools/submit_pipeline.sh"), "all"], cwd=tmp_path, env=env)
    assert result.returncode == 9
    calls = [json.loads(x) for x in Path(env["CALLS"]).read_text().splitlines()]
    assert sum(row["name"] == "sbatch" for row in calls) == 1


@pytest.mark.parametrize("batch,stage", [("run_pseudocalibration.sh", "pseudocalibration"), ("run_magnetopause.sh", "magnetopause")])
def test_spooled_batches_use_passed_checkout_and_propagate_failure(tmp_path, batch, stage):
    repo, env = shell_environment(tmp_path)
    spool = tmp_path / "job-script.sh"
    shutil.copy2(repo / "cluster_tools" / batch, spool)
    env["PYTHON_EXIT"] = "7"
    result = subprocess.run(["bash", str(spool), str(repo)], cwd=tmp_path, env=env)
    assert result.returncode == 7
    call = json.loads(Path(env["CALLS"]).read_text().splitlines()[-1])
    assert call["args"][2] == stage
    assert Path(call["args"][-1]).samefile(repo / "cluster_tools/config.json")


@pytest.mark.parametrize("batch,stage", [("run_pseudocalibration.sh", "pseudocalibration"), ("run_magnetopause.sh", "magnetopause")])
@pytest.mark.parametrize("location", ["root", "nested", "override"])
def test_spooled_batches_find_checkout_without_arguments(tmp_path, batch, stage, location):
    repo, env = shell_environment(tmp_path)
    spool = tmp_path / "job-script.sh"
    shutil.copy2(repo / "cluster_tools" / batch, spool)
    env.update(SLURM_NTASKS="12", SLURM_CPUS_PER_TASK="6", SLURM_JOB_NUM_NODES="1")
    if location == "root":
        env["SLURM_SUBMIT_DIR"] = str(repo)
    elif location == "nested":
        env["SLURM_SUBMIT_DIR"] = str(repo / "cluster_tools")
    else:
        env.update(SLURM_SUBMIT_DIR=str(tmp_path), MOONBROOM_REPO_ROOT=str(repo))
    config = tmp_path / "custom config.json"
    config.write_text("{}\n")
    env["MOONBROOM_CONFIG"] = str(config)
    result = subprocess.run(["bash", str(spool)], cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    call = json.loads(Path(env["CALLS"]).read_text().splitlines()[-1])
    assert call["args"][2] == stage
    assert Path(call["args"][1]).samefile(repo / "cluster_tools/run_pipeline.py")
    assert Path(call["args"][-1]).samefile(config)
    assert Path(call["cwd"]).samefile(repo)


def test_batch_rejects_memory_allocation_on_multiple_nodes(tmp_path):
    repo, env = shell_environment(tmp_path)
    env.update(SLURM_NTASKS="12", SLURM_JOB_NUM_NODES="2")
    result = subprocess.run(["bash", str(repo / "cluster_tools/run_pseudocalibration.sh"), str(repo)],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 2
    assert "one node" in result.stderr
    assert not Path(env["CALLS"]).exists()


def test_batch_forwards_slurm_warning_and_waits_for_checkpoint(tmp_path):
    repo, env = shell_environment(tmp_path)
    ready = tmp_path / "ready"
    env.update(WAIT_FOR_WARNING="1", READY=str(ready))
    process = subprocess.Popen(["bash", str(repo / "cluster_tools/run_pseudocalibration.sh"), str(repo)],
                               cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert ready.exists(), "The test child did not install its warning handler"
        process.send_signal(signal.SIGUSR1)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 75, stderr.decode()
    finally:
        if process.poll() is None:
            process.terminate()
            process.communicate(timeout=5)

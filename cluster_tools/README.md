# LP MAG/ER processing on Kebne

This directory starts with the files downloaded by the first local pipeline.
The cluster jobs decode and pseudo-calibrate those original LP files, then run
the OMNI-driven Shue magnetopause and magnetotail encounter survey. They use
Moonbroom's existing scientific code and coefficient banks.

The two stages run in sequence with Slurm `afterok` dependencies. No AMITIS
simulation data are needed.

## 1. Transfer the checkout and complete downloaded archive

Update the Moonbroom checkout on Kebne, including the current SUNPULSE fixes,
the `cluster_tools/` directory and the included `calibration/` banks. The
following upload commands are run **on your Mac**. Replace `YOUR_KEBNE_HOST`
with your usual SSH destination. The remote Moonbroom checkout is
`/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom/`:

```bash
KEBNE_HOST=YOUR_KEBNE_HOST
KEBNE_REPO=/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom

ssh "$KEBNE_HOST" "mkdir -p '$KEBNE_REPO/data/pds_level0' '$KEBNE_REPO/spice_kernels'"

rsync -av --partial --progress \
  /Users/danywaller/code/moonbroom/data/pds_level0/ \
  "$KEBNE_HOST:$KEBNE_REPO/data/pds_level0/"

rsync -av --partial --progress \
  /Users/danywaller/code/moonbroom/spice_kernels/ \
  "$KEBNE_HOST:$KEBNE_REPO/spice_kernels/"
```

Upload the **entire** `data/pds_level0/` directory, including:

```text
data/pds_level0/
  inventory.json
  downloads.json
  catalogs/
  archive/lp_0001/
  ...
  archive/lp_0019/
```

Keep the SUNPULSE, labels, command history, attitude, outages and other ancillary
files in the volume tree. The pipeline checks the original official inventory,
not just the merged MAG/ER binaries. File name case must be preserved on Linux.

The original manifests contain absolute Mac paths. The runner relocates catalog
paths and archive `relative_path` entries in memory, and stores the relocated
copies plus source-manifest hashes under the cluster work directory. It does
not edit the uploaded manifests. The processing engine rechecks every source's
official MD5 and recorded SHA-256 before processing.

Start a fresh cluster output directory. The partial local processed shards
belong to an earlier code/configuration/path fingerprint and are not needed
for this upload. Repeated cluster submissions can resume their own verified
completed shards.

## 2. Set up Python on Kebne

Use your existing Kebne Python environment. The shared batch setup runs:

```bash
module purge > /dev/null 2>&1
module load GCCcore/14.3.0 Python/3.13.5
source /pfs/proj/nobackup/fs/projnb10/amitis/dany/venv_py313/bin/activate
```

If Moonbroom's dependencies are not already installed, install them once on
the login node after activating that environment:

```bash
cd /proj/nobackup/amitis/dany/moon/LP_mager/moonbroom
python -m pip install -e '.[geometry,test]'
```

Do not transfer the Mac's `.venv` directory. Both compute jobs and the
submission helper activate `venv_py313` by default. Package installation is
not performed inside a compute job.

These module names and the default account, `hpc2n2026-292`, follow the existing
Kebne batch files. Override them for your current allocation or installation:

```bash
export MOONBROOM_ACCOUNT=your_project_account
export MOONBROOM_MODULES='GCCcore/14.3.0 Python/3.13.5'
export MOONBROOM_VENV=/path/to/cluster/venv
```

To keep an already active environment, set `MOONBROOM_SKIP_MODULES=1` and
`MOONBROOM_VENV=''`. Unset old `MOONBROOM_VENV` or `MOONBROOM_PYTHON` overrides
that point to your Mac or the transferred `.venv` to use the defaults above.

## 3. Configure directories and prepare support inputs

[`config.json`](config.json) already points the archive, work directory,
kernels and OMNI cache at `/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom/`.
Paths to the scientific configuration files resolve relative to the cluster
JSON, independently of the working directory. The defaults use:

| Input or output | Directory under `/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom/` |
| --- | --- |
| Uploaded local download | `data/pds_level0/` |
| Pinned timing kernels | `spice_kernels/` |
| Raw one-minute OMNI cache | `data/omni_hro_1min/` |
| Cluster work directory | `output/kebne_lp/` |
| Pseudo-calibrated shards | `output/kebne_lp/mission_processed_sunpulse/` |
| Shue magnetopause analysis | `output/kebne_lp/magnetopause_survey/` |

You can instead point the JSON at your project storage without placing the
archive inside the Git checkout. The work directory must be separate from
the uploaded archive, kernels and OMNI cache.

The scientific settings are read from the existing files in `configs/`:
`pseudocalibrate_mission.json`, `survey_mission.json`, `omni_mission.json` and
`auxiliary_data.json`. The cluster runner overrides their directory links so
the survey consumes this cluster run's calibrated shards. It retains the
accepted banks, shard size, context halo, quality policy and Shue settings.
Resolved copies are recorded under `output/kebne_lp/configs/`. A changed
configuration requires a new work directory.

Prepare the kernels and the 19 monthly OMNI HRO files once on the login node:

```bash
python cluster_tools/run_pipeline.py prepare --fetch-support
```

This command can fetch missing pinned SPICE kernels and NASA/SPDF OMNI. It
never downloads the LP archive again. If both kernels and the raw OMNI cache
have already been copied, use the entirely offline equivalent:

```bash
python cluster_tools/run_pipeline.py prepare
```

The raw OMNI cache and its `.asc.json` sidecars can be copied from a local run.
The upstream CSV and its path-dependent provenance are generated afresh on
Kebne. OMNI supplies the published dynamic pressure and GSM Bz at Earth's
bow-shock nose. The existing survey applies no additional Moon time shift.

The input check verifies the bank prerequisites and pinned kernels. Source
hash checks are repeated by the processing job. Kebne jobs do not query free
disk space or stop based on a storage threshold.

## 4. Submit pseudocalibration followed by the magnetopause analysis

From the cluster checkout:

```bash
bash cluster_tools/submit_pipeline.sh all
```

The helper checks inputs, creates the log directory before submission, and
prints both job IDs. The magnetopause job runs only after pseudocalibration
exits successfully. Compute jobs require no network connection.

Override scheduler requests after the stage name:

```bash
bash cluster_tools/submit_pipeline.sh all --partition=YOUR_PARTITION --time=24:00:00 --mem=32G
```

The current batch headers request one node, twelve tasks, six CPUs per task
and twelve hours, retaining your allocation for node memory. They still launch
one Python process. Use `--mem` or `--mem-per-cpu` to select an explicit memory
request where supported by your partition. Increasing CPUs does not parallelize
the serial driver. The mission clock
rollover and neighboring-file context require ordered processing; independent
volume arrays are not supported.

Use `MOONBROOM_CONFIG=/absolute/path/to/config.json` to select another cluster
configuration, and `MOONBROOM_LOG_DIR` to select a different log directory.
Defaults go to `output/cluster_logs/<jobname>_<jobid>.out/.err`.

The stages can also be submitted independently:

```bash
bash cluster_tools/submit_pipeline.sh pseudocalibration
bash cluster_tools/submit_pipeline.sh magnetopause
```

Direct `sbatch` submission also works without script arguments. From the
checkout root, create the log directory before Slurm opens its log files:

```bash
mkdir -p log
sbatch cluster_tools/run_pseudocalibration.sh
```

Both batch files find the checkout by searching upward from
`SLURM_SUBMIT_DIR`, then fall back to
`/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom`. An explicit first argument
or `MOONBROOM_REPO_ROOT` overrides this lookup. The optional second argument
or `MOONBROOM_CONFIG` selects a different cluster configuration. Direct jobs
write `log/<jobname>_<jobid>.out` in the submission directory; the submission
helper instead creates and uses `output/cluster_logs/`.

## Restarting and interpreting outputs

Pseudocalibration keeps the original native 9 Hz MAG and separate 18 Hz burst
products, ER data, quality tables and per-shard hashes. Unsupported calibration
remains explicit. The current SUNPULSE filtering and archive-anomaly policies
are used, including preservation of the documented truncated final record.

Slurm warns the pseudocalibration batch shell two minutes before its time
limit. The warning is forwarded to Python, which finishes its current shard
and stops before the next one with exit code 75. A hard kill can leave a
partial shard; it is recomputed on the next submission. Resubmit `all` with the
same configuration to reuse completed shards and queue a new dependent survey.
The earlier dependent job does not run after a failed or interrupted job.
You can cancel that dependency-blocked job with your usual `scancel` command.

The survey requires `mission_status.json` to report `processing_complete`.
It verifies the native MAG products, then writes `windows.csv`, `encounters.csv`,
`region_summary.csv`, `association.csv` and a manifest. Its completion receipt
permits verified reuse of the same analysis. An interrupted survey is retained
in a timestamped directory and recomputed on the next submission. A lock
prevents two stages from writing the same work directory concurrently.

The analysis is the existing Shue (1998) magnetopause extrapolation used to
classify candidate magnetotail intervals. At lunar distances it remains a
far-tail model extrapolation. SCD variability and native-frequency validation
limits are retained in the scientific outputs and manifests.

No full-mission raw data or computed science products are committed to Git.

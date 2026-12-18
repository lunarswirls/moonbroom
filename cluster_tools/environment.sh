#!/usr/bin/env bash
# Shared Kebne environment. Override these variables before submission as needed.
set -euo pipefail

if [[ -z ${MOONBROOM_REPO_ROOT:-} || ! -f $MOONBROOM_REPO_ROOT/src/moonbroom/mission_pipeline.py ]]; then
    echo "Set MOONBROOM_REPO_ROOT to the cluster's Moonbroom checkout." >&2
    exit 2
fi
MOONBROOM_REPO_ROOT=$(cd "$MOONBROOM_REPO_ROOT" && pwd -P)
export MOONBROOM_REPO_ROOT
cd "$MOONBROOM_REPO_ROOT"

if [[ ${MOONBROOM_SKIP_MODULES:-0} != 1 ]]; then
    if ! type module >/dev/null 2>&1; then
        echo "Load the cluster module environment, or set MOONBROOM_SKIP_MODULES=1 for an already configured environment." >&2
        exit 2
    fi
    module purge > /dev/null 2>&1
    if [[ -n ${MOONBROOM_MODULES:-} ]]; then
        read -r -a moonbroom_modules <<< "$MOONBROOM_MODULES"
        module load "${moonbroom_modules[@]}"
    else
        module load GCCcore/14.3.0 Python/3.13.5
    fi
fi
moonbroom_venv=${MOONBROOM_VENV-/pfs/proj/nobackup/fs/projnb10/amitis/dany/venv_py313}
if [[ -n $moonbroom_venv ]]; then
    if [[ ! -f $moonbroom_venv/bin/activate ]]; then
        echo "Missing cluster activation script: $moonbroom_venv/bin/activate. Set MOONBROOM_VENV to your Kebne environment." >&2
        exit 2
    fi
    source "$moonbroom_venv/bin/activate"
fi
MOONBROOM_PYTHON=${MOONBROOM_PYTHON:-python3}
command -v "$MOONBROOM_PYTHON" >/dev/null
export PYTHONPATH="$MOONBROOM_REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

if [[ ${SLURM_JOB_NUM_NODES:-1} != 1 ]]; then
    echo "Moonbroom runs on one node; memory reserved on other nodes is not available to the Python process." >&2
    exit 2
fi
# The batch headers may reserve several tasks for node memory. This function
# launches a single Python process directly, without srun or MPI replication.

moonbroom_run_stage() {
    local stage=$1 config=$2 child result
    "$MOONBROOM_PYTHON" -u "$MOONBROOM_REPO_ROOT/cluster_tools/run_pipeline.py" "$stage" --config "$config" &
    child=$!
    trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
    trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
    # A trap interrupts wait before Python has finished the current shard.
    while true; do
        if wait "$child"; then result=0; else result=$?; fi
        if ! kill -0 "$child" 2>/dev/null; then break; fi
    done
    trap - USR1 TERM INT
    return "$result"
}

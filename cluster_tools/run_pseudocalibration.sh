#!/bin/bash
#SBATCH -A hpc2n2026-292
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH -n 12
#SBATCH -c 6                # Requesting N times more memory per core
#SBATCH --signal=B:USR1@120

#SBATCH --job-name=lpmager_pseudocal
#SBATCH --output=log/%x_%J.out

set -euo pipefail
# Slurm runs a spooled copy, so BASH_SOURCE alone cannot locate the checkout.
if [[ -n ${1:-${MOONBROOM_REPO_ROOT:-}} ]]; then
    export MOONBROOM_REPO_ROOT=${1:-$MOONBROOM_REPO_ROOT}
else
    moonbroom_candidate=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)}
    while [[ ! -f $moonbroom_candidate/cluster_tools/environment.sh || ! -f $moonbroom_candidate/src/moonbroom/mission_pipeline.py ]]; do
        if [[ $moonbroom_candidate == / ]]; then
            moonbroom_candidate=/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom
            break
        fi
        moonbroom_candidate=$(dirname "$moonbroom_candidate")
    done
    export MOONBROOM_REPO_ROOT=$moonbroom_candidate
fi
if [[ ! -f $MOONBROOM_REPO_ROOT/cluster_tools/environment.sh ]]; then
    echo "Cannot locate Moonbroom at $MOONBROOM_REPO_ROOT. Set MOONBROOM_REPO_ROOT or pass the checkout path." >&2
    exit 2
fi
config=${2:-${MOONBROOM_CONFIG:-$MOONBROOM_REPO_ROOT/cluster_tools/config.json}}
source "$MOONBROOM_REPO_ROOT/cluster_tools/environment.sh"
moonbroom_run_stage pseudocalibration "$config"

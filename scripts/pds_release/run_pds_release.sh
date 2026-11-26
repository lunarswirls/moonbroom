#!/bin/bash
# PDS4 CDF/A release of the LP MAG/ER pseudocalibration (scripts/pds_release), one stage per submission.
# Submit from the moonbroom checkout on Kebne, stage 1 -> 2 -> 3 chained with dependencies:
#   mkdir -p output/cluster_logs
#   s=(--chdir=$PWD --output=output/cluster_logs/%x_%A_%a.out --error=output/cluster_logs/%x_%A_%a.err)
#   j1=$(sbatch --parsable "${s[@]}" --job-name=lp_pds_reduce --array=1-19 --time=04:00:00 --mem=8G \
#        --export=ALL,PDS_STAGE=1 scripts/pds_release/run_pds_release.sh)
#   j2=$(sbatch --parsable "${s[@]}" --job-name=lp_pds_days --array=0-23 --time=02:00:00 --mem=8G \
#        --dependency=afterok:$j1 --export=ALL,PDS_STAGE=2 scripts/pds_release/run_pds_release.sh)
#   sbatch "${s[@]}" --job-name=lp_pds_bundle --time=01:00:00 --mem=8G \
#        --dependency=afterok:$j2 --export=ALL,PDS_STAGE=3 scripts/pds_release/run_pds_release.sh
# Stages 1 and 2 skip finished volumes/days, so a timed-out array can simply be resubmitted.
#SBATCH -A hpc2n2026-292
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclude=b-cn1614

set -euo pipefail
export MOONBROOM_REPO_ROOT=${MOONBROOM_REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom}}
source "$MOONBROOM_REPO_ROOT/cluster_tools/environment.sh"
cd "$MOONBROOM_REPO_ROOT/scripts/pds_release"
case "${PDS_STAGE:?set PDS_STAGE=1, 2 or 3}" in
    1) script=pds_reduce_volume.py ;;
    2) script=pds_write_days.py ;;
    3) script=pds_finish_bundle.py ;;
    *) echo "PDS_STAGE must be 1, 2 or 3" >&2; exit 2 ;;
esac
echo "job ${SLURM_JOB_ID:-?} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname): stage $PDS_STAGE"
"$MOONBROOM_PYTHON" -u "$script"

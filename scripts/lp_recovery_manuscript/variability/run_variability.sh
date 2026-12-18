#!/bin/bash
# Figure 4 variability survey (every UTC minute, geometric wake excluded). Run from the moonbroom checkout on Kebne.
#   s=(--chdir=$PWD --output=output/cluster_logs/%x_%A_%a.out --error=output/cluster_logs/%x_%A_%a.err)
#   j=$(sbatch --parsable "${s[@]}" --job-name=lp_var_survey --array=0-19 --mem=8G --time=02:00:00 \
#       --export=ALL,STAGE=survey scripts/lp_recovery_manuscript/variability/run_variability.sh)
#   sbatch "${s[@]}" --job-name=lp_var_analyze --mem=24G --time=01:00:00 --dependency=afterok:$j \
#       --export=ALL,STAGE=analyze scripts/lp_recovery_manuscript/variability/run_variability.sh
# survey skips days already written to ../variability_survey/windows; outputs in ../variability_survey/results.
#SBATCH -A hpc2n2026-292
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclude=b-cn1614

set -euo pipefail
export MOONBROOM_REPO_ROOT=${MOONBROOM_REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom}}
source "$MOONBROOM_REPO_ROOT/cluster_tools/environment.sh"
cd "$MOONBROOM_REPO_ROOT/scripts/lp_recovery_manuscript/variability"
"$MOONBROOM_PYTHON" -u study_variability_full.py

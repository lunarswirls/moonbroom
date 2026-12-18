#!/usr/bin/env bash
# Run on the login node after uploading the archive and preparing support data.
set -euo pipefail

tools_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export MOONBROOM_REPO_ROOT=$(cd "$tools_dir/.." && pwd -P)
config=${MOONBROOM_CONFIG:-$tools_dir/config.json}
config="$(cd "$(dirname "$config")" && pwd -P)/$(basename "$config")"
stage=${1:-all}
if [[ $# -gt 0 ]]; then shift; fi
case "$stage" in
    all|pseudocalibration|magnetopause) ;;
    *) echo "Usage: bash $0 [all|pseudocalibration|magnetopause] [sbatch options ...]" >&2; exit 2 ;;
esac
source "$tools_dir/environment.sh"
"$MOONBROOM_PYTHON" "$tools_dir/run_pipeline.py" check --target "$stage" --config "$config"
log_dir=${MOONBROOM_LOG_DIR:-$MOONBROOM_REPO_ROOT/output/cluster_logs}
mkdir -p "$log_dir"
log_dir=$(cd "$log_dir" && pwd -P)
options=(--account="${MOONBROOM_ACCOUNT:-hpc2n2026-292}")
options+=("$@")

submit_job() {
    local batch=$1 dependency=$2 response job
    local args=(--parsable --export=ALL --chdir="$MOONBROOM_REPO_ROOT"
                --output="$log_dir/%x_%j.out" --error="$log_dir/%x_%j.err")
    if [[ -n $dependency ]]; then args+=(--dependency="afterok:$dependency"); fi
    response=$(sbatch "${args[@]}" "${options[@]}" "$tools_dir/$batch" "$MOONBROOM_REPO_ROOT" "$config") || return $?
    job=${response%%;*}
    if [[ ! $job =~ ^[0-9]+$ ]]; then
        echo "Unexpected sbatch job ID: $response" >&2
        return 2
    fi
    printf '%s\n' "$job"
}

if [[ $stage == pseudocalibration || $stage == all ]]; then
    pseudo_job=$(submit_job run_pseudocalibration.sh "")
    echo "Pseudocalibration job: $pseudo_job"
fi
if [[ $stage == magnetopause || $stage == all ]]; then
    dependency=""
    if [[ $stage == all ]]; then dependency=$pseudo_job; fi
    survey_job=$(submit_job run_magnetopause.sh "$dependency")
    echo "Magnetopause job: $survey_job${dependency:+ (after successful job $dependency)}"
fi
echo "Logs: $log_dir"

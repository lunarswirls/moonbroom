#!/bin/bash
# Mission-wide five-second validation of the released 9 Hz MAG products (LP recovery manuscript, section 4.2).
# Run from the moonbroom checkout on Kebne; data live in ../validation_mission (see paths.py).
#   VAL_STAGE=fetch      download the PDS PPI five-second archive (login node; needs network)
#   VAL_STAGE=compare    one task per share of released days (SLURM array), writes validation_mission/windows
#   VAL_STAGE=aggregate  tables in validation_mission/results; copy them to T9 for the figure and Table S1
# Example:
#   s=(--chdir=$PWD --output=output/cluster_logs/%x_%A_%a.out --error=output/cluster_logs/%x_%A_%a.err)
#   VAL_STAGE=fetch scripts/lp_recovery_manuscript/mission_validation/run_validation.sh
#   j=$(sbatch --parsable "${s[@]}" --job-name=lp_val_compare --array=0-19 --mem=8G --time=02:00:00 \
#       --export=ALL,VAL_STAGE=compare scripts/lp_recovery_manuscript/mission_validation/run_validation.sh)
#   sbatch "${s[@]}" --job-name=lp_val_aggregate --mem=24G --time=01:00:00 --dependency=afterok:$j \
#       --export=ALL,VAL_STAGE=aggregate scripts/lp_recovery_manuscript/mission_validation/run_validation.sh
# compare skips days that already have a summary; delete a day's windows/<day>.* files to redo it.
#SBATCH -A hpc2n2026-292
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclude=b-cn1614

set -euo pipefail
export MOONBROOM_REPO_ROOT=${MOONBROOM_REPO_ROOT:-${SLURM_SUBMIT_DIR:-/proj/nobackup/amitis/dany/moon/LP_mager/moonbroom}}
here="$MOONBROOM_REPO_ROOT/scripts/lp_recovery_manuscript/mission_validation"
work="$(dirname "$MOONBROOM_REPO_ROOT")/validation_mission"

case "${VAL_STAGE:?set VAL_STAGE=fetch, compare or aggregate}" in
    fetch)
        root=https://pds-ppi.igpp.ucla.edu/data/lp-mag-calibrated/data-lunarcrds
        mkdir -p "$work/pds_5s"
        for y in 1998 1999; do
            for d in $(curl -sS -m 60 "$root/$y/" | grep -o 'href="[0-9]\{3\}_[0-9]\{3\}[A-Z]\{3\}/"' | cut -d'"' -f2); do
                curl -sS -m 60 "$root/$y/$d" | grep -o 'href="MA[0-9]\{6\}\.\(TAB\|xml\)"' | cut -d'"' -f2 \
                    | sed "s#^#$root/$y/$d#"
            done
        done > "$work/urls.txt"
        cd "$work/pds_5s"
        xargs -P 8 -I{} sh -c 'f=$(basename {}); [ -s "$f" ] || { curl -sS -m 600 --retry 3 -o "$f.part" {} && mv -f "$f.part" "$f"; }' \
            < "$work/urls.txt"
        echo "$(ls MA*.TAB | wc -l) TAB files"
        ;;
    compare|aggregate)
        source "$MOONBROOM_REPO_ROOT/cluster_tools/environment.sh"
        cd "$here"
        if [[ $VAL_STAGE == compare ]]; then
            "$MOONBROOM_PYTHON" -u compare_day.py
        else
            for s in aggregate ecdf table1 tail_stats; do "$MOONBROOM_PYTHON" -u $s.py; done
        fi
        ;;
    *) echo "VAL_STAGE must be fetch, compare or aggregate" >&2; exit 2 ;;
esac

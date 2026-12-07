#!/bin/bash
# On the ORCD login node:  bash orcd/submit.sh [--no-preprocess] [--folds 0-4]
# Submits preprocessing, then the training array to start only after it succeeds. Prints the job ids.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ORCD_ROOT/logs"
PP=1; FOLDS=0-4
while [ $# -gt 0 ]; do case "$1" in --no-preprocess) PP=0;; --folds) FOLDS="$2"; shift;; *) echo "unknown $1"; exit 2;; esac; shift; done
EXP="ALL,REPO_DIR=$REPO_DIR,TRAINER=$TRAINER,CONFIG=$CONFIG,DATASET_ID=$DATASET_ID,PLANS=$PLANS"
DEP=()
if [ "$PP" = 1 ]; then
  pp=$(sbatch --parsable --export="$EXP" "$REPO_DIR/orcd/preprocess.sbatch"); echo "preprocess: $pp"
  DEP=(--dependency=afterok:$pp)
fi
EXC=(); [ -n "$GPU_EXCLUDE" ] && EXC=(--exclude="$GPU_EXCLUDE")
tr=$(sbatch --parsable --export="$EXP" --array="$FOLDS" ${DEP[@]+"${DEP[@]}"} ${EXC[@]+"${EXC[@]}"} "$REPO_DIR/orcd/train.sbatch"); echo "train array: $tr (folds $FOLDS)"
echo "watch: squeue -u \$USER; logs in $ORCD_ROOT/logs"

#!/bin/bash
# From your own machine:  bash orcd/sync.sh [up|down]
#   up   (default) code (tracked files only) and the nnU-Net raw dataset to ORCD
#   down trained-model summaries and logs back (checkpoints stay on ORCD unless FETCH_CHECKPOINTS=1)
# Never copies anything into the repo: results land under data_root from config/paths.yaml.
set -euo pipefail
HOST="${ORCD_HOST:-orcd-login.mit.edu}"
REMOTE_ROOT="${ORCD_ROOT:-/orcd/pool/007/\$USER/lowfield-seg}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA_ROOT="$(cd "$REPO" && .venv/bin/python -c 'from lfseg.config import load_paths; print(load_paths()["data_root"])')"
DS="Dataset${DATASET_ID:-501}_OASISVentricles"
R="$(ssh "$HOST" "echo $REMOTE_ROOT")"
case "${1:-up}" in
  up)
    ssh "$HOST" "mkdir -p $R/12cm-lowfield-segmentation $R/nnUNet_raw"
    (cd "$REPO" && git ls-files -z | rsync -a --from0 --files-from=- ./ "$HOST:$R/12cm-lowfield-segmentation/")
    rsync -a "$DATA_ROOT/nnUNet_raw/$DS" "$HOST:$R/nnUNet_raw/"
    # config/paths.yaml is git-ignored; ORCD gets its own pointing at the pool copy
    ssh "$HOST" "printf 'data_root: $R/data\ndatasets: {}\n' > $R/12cm-lowfield-segmentation/config/paths.yaml"
    ;;
  down)
    mkdir -p "$DATA_ROOT/nnUNet_results"
    ex=(--exclude '*.pth'); [ "${FETCH_CHECKPOINTS:-0}" = 1 ] && ex=()
    rsync -a ${ex[@]+"${ex[@]}"} "$HOST:$R/nnUNet_results/" "$DATA_ROOT/nnUNet_results/"
    rsync -a "$HOST:$R/logs/" "$DATA_ROOT/nnUNet_results/orcd_logs/"
    ;;
  *) echo "usage: $0 [up|down]"; exit 2;;
esac

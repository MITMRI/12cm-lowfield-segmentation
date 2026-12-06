# Sourced by every ORCD script. Override any of these in the environment before running.
# Everything lives on pool storage (1 TB, backed up less often than home; not purged like scratch).
export ORCD_ROOT="${ORCD_ROOT:-/orcd/pool/007/$USER/lowfield-seg}"
export REPO_DIR="${REPO_DIR:-$ORCD_ROOT/12cm-lowfield-segmentation}"
export VENV="${VENV:-$ORCD_ROOT/venv}"
export nnUNet_raw="$ORCD_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$ORCD_ROOT/nnUNet_preprocessed"
export nnUNet_results="$ORCD_ROOT/nnUNet_results"
export DATASET_ID="${DATASET_ID:-501}"
export CONFIG="${CONFIG:-3d_fullres}"
export TRAINER="${TRAINER:-nnUNetTrainer_250epochs}"
export PLANS="${PLANS:-nnUNetPlans}"
mkdir -p "$ORCD_ROOT/logs" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

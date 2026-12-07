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
# Blackwell GPUs (b200, b300, rtx_pro_6000; sm_100/sm_120) have no kernels in the CUDA 12.6 torch build, so training is
# kept off them. Refresh with:
#   sinfo -N -p ou_bcs_normal,ou_bcs_low,mit_preemptable -h -o "%N %G" | grep -E "b200|b300|rtx_pro_6000" | cut -d' ' -f1 | sort -u | paste -sd, -
export GPU_EXCLUDE="${GPU_EXCLUDE-node4004,node4007,node4008,node5003,node5004,node5005,node5101,node5103,node5104,node5106,node5202,node5203,node5204,node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5603,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5900-c1}"
mkdir -p "$ORCD_ROOT/logs" "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

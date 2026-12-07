#!/bin/bash
#SBATCH -J lfseg-train
#SBATCH -p ou_bcs_normal,ou_bcs_low,mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 23:30:00
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH -o %x_%A_%a.out
# One nnU-Net fold per array task (fold = SLURM_ARRAY_TASK_ID). Safe to resubmit or requeue: if a checkpoint
# exists the fold continues from it (--c); a finished fold (checkpoint_final.pth) is skipped.
set -uo pipefail
source "$REPO_DIR/orcd/env.sh"
cd "$ORCD_ROOT/logs"
FOLD="${FOLD:-${SLURM_ARRAY_TASK_ID:-0}}"
OUT="$nnUNet_results/Dataset${DATASET_ID}_OASISVentricles/${TRAINER}__${PLANS}__${CONFIG}/fold_${FOLD}"
if [ -f "$OUT/checkpoint_final.pth" ]; then echo "fold $FOLD already finished"; exit 0; fi
RESUME=(); ls "$OUT"/checkpoint_*.pth >/dev/null 2>&1 && RESUME=(--c)
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-12}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
if [ "${DEVICE:-cuda}" = cuda ]; then
  "$VENV/bin/python" -c "
import torch, sys
if not torch.cuda.is_available(): print('torch', torch.__version__, 'CUDA NOT AVAILABLE'); sys.exit(3)
arch = 'sm_%d%d' % torch.cuda.get_device_capability()
ok = arch in torch.cuda.get_arch_list()
print('torch', torch.__version__, 'cuda ok' if ok else 'GPU %s NOT SUPPORTED by this torch build (add the node to GPU_EXCLUDE)' % arch)
sys.exit(0 if ok else 3)" || exit 3
fi
echo "fold $FOLD trainer $TRAINER config $CONFIG resume ${RESUME[*]:-no} on $(hostname) partition ${SLURM_JOB_PARTITION:-?}"
# On preemption / time limit SLURM sends USR1 5 min early: requeue so the fold continues from its last checkpoint.
trap 'echo "requeue (signal)"; scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' USR1
"$VENV/bin/nnUNetv2_train" "$DATASET_ID" "$CONFIG" "$FOLD" -tr "$TRAINER" -p "$PLANS" -device "${DEVICE:-cuda}" ${RESUME[@]+"${RESUME[@]}"} --npz &
wait $!

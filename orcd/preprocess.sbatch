#!/bin/bash
#SBATCH -J lfseg-pp
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o %x_%j.out
# nnU-Net fingerprint, plans and preprocessing for $CONFIG (CPU only). Submit via orcd/submit.sh.
set -euo pipefail
source "$REPO_DIR/orcd/env.sh"
cd "$ORCD_ROOT/logs"
(cd "$REPO_DIR" && "$VENV/bin/python" -m brainseg check-manifest "$nnUNet_raw/Dataset${DATASET_ID}_OASISVentricles/manifest.json")
"$VENV/bin/nnUNetv2_plan_and_preprocess" -d "$DATASET_ID" -c "$CONFIG" --verify_dataset_integrity -np 12
"$VENV/bin/python" - <<PY
import json, os
p = json.load(open(os.path.join(os.environ["nnUNet_preprocessed"], "Dataset${DATASET_ID}_OASISVentricles", "nnUNetPlans.json")))
c = p["configurations"]["$CONFIG"]
print("plan:", "$CONFIG", "patch", c["patch_size"], "batch", c["batch_size"], "spacing", c["spacing"])
PY

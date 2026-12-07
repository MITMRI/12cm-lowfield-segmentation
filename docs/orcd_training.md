# Training the brain ventricle nnU-Net on ORCD

Scripts in [`orcd/`](../orcd/). First run: **task 2.2**, the high-field ceiling: nnU-Net `3d_fullres` on the 414
neurite-OASIS people (Dataset501, T1, 1 mm, RAS, skull on), 5-fold cross-validation. Each fold's validation people
are held out from that fold's training, so the 5 validation summaries give a held-out 1.5 T Dice for all 414 people.
No 64 mT data, contrast mapping or noise model goes into this run; those are the later arms.

## Steps

```bash
# 1. your machine: code (tracked files only) + Dataset501 raw (2.8 GB) to pool storage
bash orcd/sync.sh up
```

```bash
# 2. ORCD login node, once: venv with CUDA torch, nnunetv2 2.8.1 and this repo
ssh orcd-login.mit.edu
bash /orcd/pool/007/$USER/lowfield-seg/12cm-lowfield-segmentation/orcd/setup_env.sh
```

```bash
# 3. ORCD login node: preprocessing (CPU), then 5 folds (1 GPU each) once it succeeds
bash /orcd/pool/007/$USER/lowfield-seg/12cm-lowfield-segmentation/orcd/submit.sh
```

```bash
# 4. your machine, when the folds finish: summaries and logs (no checkpoints) under data_root/nnUNet_results
bash orcd/sync.sh down
```

Everything on ORCD lives under `/orcd/pool/007/$USER/lowfield-seg` (`ORCD_ROOT`; pool has 1 TB, scratch is purged).
Override `TRAINER`, `CONFIG`, `DATASET_ID`, `ORCD_ROOT` in the environment before `submit.sh`; `--folds 0` submits one
fold, `--no-preprocess` skips step 3's first job.

## Jobs

| Job | Partition | Resources | Limit | Does |
|---|---|---|---|---|
| `lfseg-pp` | `mit_normal` (CPU) | 16 cores, 96 GB | 4 h | leak check on the manifest, `nnUNetv2_plan_and_preprocess -c 3d_fullres --verify_dataset_integrity`, prints patch / batch |
| `lfseg-train` (array 0–4) | `ou_bcs_normal`, `ou_bcs_low`, `mit_preemptable` | 1 GPU, 16 cores, 64 GB | 23.5 h | `nnUNetv2_train 501 3d_fullres <fold> -tr nnUNetTrainer_250epochs --npz` |

Training is safe to requeue or resubmit: a fold with `checkpoint_final.pth` is skipped, a fold with any checkpoint
continues from it (`--c`). Five minutes before the time limit or on preemption the job requeues itself. nnU-Net writes
`checkpoint_latest.pth` every 50 epochs, so a requeue can lose up to 50 epochs.

## Size

- **Trainer:** `nnUNetTrainer_250epochs` (250 × 250 iterations) rather than the default 1000 epochs. The default
  needs about 4 × the time and two 24 h jobs per fold; for a ceiling the shorter schedule costs little Dice.
  Use `TRAINER=nnUNetTrainer bash orcd/submit.sh --no-preprocess` for the full schedule.
- **Time (estimate, check against fold 0's log):** about 2–3 min per epoch on one A100 / H100 for a 3-D full-res plan
  on 1 mm heads, so about 10–12 h per fold and about 50–60 GPU-hours for 5 folds.
- **Disk:** raw 2.8 GB; preprocessed about 15 GB; results about 1 GB per fold with `--npz`.

## Results

Each fold writes `fold_<k>/validation/summary.json` (Dice per class on that fold's held-out people). The 5 together
are the 1.5 T ceiling for task 2.2. They go through the project evaluator before they are reported, and no result is
reported until the 5 hand reviews exist (`brainseg reviews`).

## Checked locally (2026-12-06)

The same scripts ran on this Mac (`DEVICE=mps`) on the 7-person sample with `nnUNetTrainer_1epoch`:

- `preprocess.sbatch`: leak check, integrity check and 3d_fullres preprocessing pass; plan = patch 128 × 160 × 112,
  batch 2, 1 mm (the same plan is expected for the full set: same scanner, same grid).
- `train.sbatch`: one epoch trained (37 min on MPS; pseudo-Dice 0.51 on the left lateral after 1 epoch). On macOS the
  data-loader workers then crash on shutdown (a PyTorch multiprocessing assert, macOS only); rerunning the script
  picked up the checkpoint with `--c`, wrote `checkpoint_final.pth` and ran validation; a third run skipped the
  finished fold.
- `brainseg.segment` with that model gives **voxel-identical** labels to `nnUNetv2_predict` on a validation person,
  both for the RAS file and for an LIA copy mapped back (checks `segment.to_nnunet` and the reorientation).

ORCD's venv uses torch 2.14.1 + CUDA 12.6 (the default PyPI wheel is built for CUDA 13.2 and needs the newest
drivers); `train.sbatch` exits at once with "CUDA NOT AVAILABLE" if a node's driver cannot run it. torchvision must
come from the same CUDA 12.6 index (0.29.1+cu126): the PyPI build that nnU-Net's dependencies pull in otherwise fails at
import with "operator torchvision::nms does not exist". `setup_env.sh` now installs both together and checks the
trainer import at the end. That build also has no kernels for Blackwell GPUs (b200, b300, rtx_pro_6000; "no kernel
image is available"), so `submit.sh` excludes those nodes (`GPU_EXCLUDE` in `env.sh`). `train.sbatch` also stops at once
if the GPU's architecture isn't in the torch build.

## Submitted

2026-12-06: preprocessing job 31972256 (`mit_normal`) completed in 2 min 21 s (plan 3d_fullres, patch 128×160×112,
batch 2, 1 mm). Training array 31972258_[0-4] failed at import on the torchvision mismatch above. After the venv was
rebuilt, it was resubmitted as array 31996585_[0-4] (`--no-preprocess`), and all five folds were running by 20:03. Fold 4 landed on an RTX PRO 6000 (Blackwell) and failed. It was rerun as
31998004_4 with the Blackwell nodes excluded. Fold 3 was preempted once and requeued itself. Epochs take 13–26 s on
H100/A100/L40S, so 250 epochs take about 1–2 h per fold.

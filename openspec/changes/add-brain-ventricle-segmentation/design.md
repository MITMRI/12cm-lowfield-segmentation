# Design: brain ventricle segmentation

## Context

See proposal.md. Training labels: neurite-OASIS (414 subjects, 3 T T1 MP-RAGE, FreeSurfer labels). Paired data:
ds006557 (23 people) and LUMC (11 paired). The 64 mT scans used so far are T2; OASIS labels are on T1.

## Goals / Non-Goals

**Goals:** a reproducible nnU-Net pipeline whose only varying input across arms is the training-data recipe.

**Non-Goals:** new architectures; tuning on the test people; segmenting structures other than ventricles.

## Decisions

1. **Contrast: T2 at 64 mT, labels via SynthSeg on the paired 3 T.** SynthSeg works on any contrast, and we already
   have SynthSeg labels for ds006557. Training images: OASIS T1 mapped to 64 mT T2 contrast by the noise model's
   contrast stage, plus SynthSeg-style randomization (A6) to cover the T1→T2 gap. Alternative: T1 throughout (paired
   sets have 64 mT T1); kept as a fallback if T2 contrast mapping fails, decided by validation Dice in week 1.
2. **Label transfer by rigid + affine registration (ANTs) 3 T → 64 mT,** labels resampled by majority vote onto the
   5 mm grid. Alternative: deformable; rejected as it can warp ventricle size.
3. **nnU-Net 2-D or 3-D low-res,** chosen by nnU-Net's planner given 5 mm slices; 5-fold CV, fold ensemble.
   Comparisons: SynthSeg zero-shot and fine-tuned, MedSAM2 fine-tuned.
4. **Statistics:** per-person metrics, bootstrap 95 % CIs (10 000 resamples over people), paired Wilcoxon, ≥ 3 seeds.

## Risks / Trade-offs

- [3 T-derived training still fails on real 64 mT] → A0–A6 show which step helps; last resort: label a few real
  64 mT training-split scans.
- [Registration error in test labels] → hand check of 5 people; report Dice against corrected labels too.
- [Only 5 test people in ds006557] → LUMC as a second site; report CIs, not just means.

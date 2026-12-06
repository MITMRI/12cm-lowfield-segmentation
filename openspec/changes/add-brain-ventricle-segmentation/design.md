# Design: brain ventricle segmentation

## Context

See proposal.md. Training labels: neurite-OASIS (414 subjects, 3 T Siemens T1 MP-RAGE 1 mm, FreeSurfer labels incl.
all ventricles, ages 18–96, ~100 with Alzheimer's — large ventricles are well represented). Paired data: ds006557
(23) and LUMC (11 paired). The 64 mT scans used so far are T2; SynthSeg labels already exist for ds006557.

## Goals / Non-Goals

**Goals:** a pipeline whose only varying input across arms is the training-data recipe; every number from the shared
evaluator.

**Non-Goals:** new architectures; tuning on test people; structures other than ventricles.

## Data flow

```
OASIS 3 T T1 + FreeSurfer labels ──(merge to 5 classes)──► noise model apply/augment (64 mT T2 profile) ──► nnU-Net
ds006557 / LUMC 3 T ──SynthSeg──► ventricle labels ──register──► 64 mT grid ──► reference labels (val / test)
                                                                                   │
real 64 mT scans ──► trained model ──► predictions ──► evaluator (Dice, HD95, volume, CIs, Wilcoxon)
```

## Decisions

1. **Contrast: T2 at 64 mT by default.** The 64 mT T2 is the scan with the best CSF contrast and the one the noise
   work measured. OASIS is T1, so training images go through the noise model's contrast stage (T1 tissue map →
   64 mT T2 intensities) and arm A6 adds SynthSeg-style random contrast. Decided in week 1 by validation Dice of a
   quick nnU-Net on each; fallback: T1 throughout (paired sets have 64 mT T1 too).
2. **Reference labels via SynthSeg on 3 T, then rigid + affine registration.** SynthSeg is consistent across the
   GE and Philips 3 T scanners; deformable registration is rejected because it can change ventricle size, which is
   what we measure.
3. **Classes:** FreeSurfer labels 4/43 (lateral, incl. inferior lateral 5/44), 14 (third), 15 (fourth); choroid
   plexus excluded. Lateral left/right kept separate because asymmetry is clinically relevant; merged only if
   validation shows left/right swaps.
4. **nnU-Net configuration:** let the planner pick 2-D vs 3-D low-res given 5 mm slices; train both if the planner
   is unsure, choose on validation. 5-fold CV on training people, fold ensemble at test time; default 1000 epochs,
   reduced to 250 for sweeps (A4, A5) with the final arm retrained at full length.
5. **Validation people:** ds006557 1–18 split into 5 folds by person for noise-model fitting and arm choice; OASIS
   folds are separate (OASIS people never overlap ds006557).
6. **Statistics:** shared evaluator — bootstrap CIs over people, paired Wilcoxon, Holm across arms, ≥ 3 seeds.

## Arms

| Arm | Training images | Question |
|---|---|---|
| A0 | OASIS 3 T as is | how bad without adaptation? |
| A1 | + Gaussian noise (magnitude) | does plain noise help? |
| A2 | full noise model (contrast + PSF/resample + fitted noise) | does matching the scanner beat noise alone? |
| A2a–c | stage switches: noise only, + resample/blur, + contrast | which stage gives the gain? |
| A3 | learned translation (only if A2 falls short) | is a learned model worth it? |
| A4 | A2 with noise scaled 0.5×–2× | how much noise is right? |
| A5 | A2 with 25 / 50 / 100 % of OASIS | does more data keep helping? |
| A6 | SynthSeg-style domain randomization | does randomization match a fitted model? |

## Risks / Trade-offs

- [3 T-derived training still fails on real 64 mT] → arm table shows which step helps; last resort: label a few
  training-split 64 mT scans.
- [Reference-label error from registration] → registration gate, hand check of 5, report Dice against corrected
  labels.
- [5 test people in ds006557] → LUMC second site, CIs everywhere, per-person tables.
- [Compute] → sweeps at reduced epochs; submit to all ORCD partitions.

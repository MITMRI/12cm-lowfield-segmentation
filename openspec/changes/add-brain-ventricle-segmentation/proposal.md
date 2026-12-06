# Proposal: brain ventricle segmentation on real 64 mT scans

## Why

Brains are the only anatomy with public paired low-field / 3 T scans of the same people, so they give real 64 mT
test sets with trustworthy labels (each person's 3 T labels registered onto their 64 mT scan). That makes the brain
the testbed for the method the hand work needs: train on 3 T labels, make the images look low-field, test on real
low field. Ventricle volume is what hydrocephalus / NPH follow-up measures, and CSF is high-contrast at 64 mT, so it
is the most reachable brain target. Earlier baselines (2-D U-Net, Dice 0.934 on 3 T OASIS) were never tested on
real 64 mT.

## What Changes

- Real 64 mT test labels: each paired person's 3 T ventricle mask registered to their 64 mT scan, 5 hand-checked.
- A frozen person-level split and a one-time final test.
- Baselines: nnU-Net on 3 T (3 T ceiling), the same model on real 64 mT (arm A0), SynthSeg zero-shot.
- nnU-Net trained on 3 T made 64 mT-like with the noise generation model, plus the ablation arms A0–A6.
- Per-person Dice and ventricle-volume error with bootstrap CIs and paired tests.

## Capabilities

### New Capabilities
- `brain-ventricle-segmentation`: segmenting lateral, third and fourth ventricles on 64 mT brain scans, its
  low-field test labels, and its evaluation protocol.

### Modified Capabilities
(none)

## Real low-field data used

- ds006557 (KCL): 23 adults, 64 mT scanners C and E + 3 T; people 19–23 are the test set, used once.
- LUMC paired (11 people with 3 T) as a second test site; LUMC unpaired 64 mT for qualitative checks only.

## Out of scope

- Classification of any kind (disease, AD stage, real vs fake).
- Tumour and white-matter-lesion segmentation; the hand anatomy (separate change).
- Training on real 64 mT labels, except as a last-resort arm if every 3 T-derived arm fails.

## Impact

- `brain_segmentation.py` (data prep, label transfer, evaluation), nnU-Net dataset folders outside the repo.
- Depends on `add-noise-generation-model` (64 mT T2 profile and augmentation).
- Compute: ORCD GPU jobs (nnU-Net 5 folds × arms × 3 seeds).

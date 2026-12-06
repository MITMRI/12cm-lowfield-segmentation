# Proposal: noise generation model (3 T → low field)

## Why

Segmentation labels exist only at 3 T, but the models have to work on low-field scans (our 12 cm scanner, 64 mT
Hyperfine Swoop for the brain testbed). Earlier work in `image-reconstruction` showed that adding Gaussian noise to
3 T does not make it look like 64 mT: 64 mT noise is about 13–16 % of local brightness (10–12 % in CSF), Rician and
slightly smoothed, and most of the 64 mT − 3 T difference is resolution and contrast, not noise. Both segmentation
changes need one shared, fitted model that turns a 3 T scan and its labels into a low-field-like scan and labels.

## What Changes

- A noise generation model with two operations: **fit** (measure a scanner's noise, resolution and contrast from
  real scans) and **apply** (turn a 3 T image + label map into a low-field-like image + label map on that scanner's
  grid).
- Parameters stored as one JSON file per scanner profile (e.g. "Hyperfine Swoop 64 mT T2", "12 cm scanner",
  "Leiden 46 mT hand", "Esaote 0.2 T"), so the same code serves the brain and the hand work.
- A training-time augmentation that applies the model with jittered parameters (fresh noise draw per sample).
- A numeric check of generated scans against held-out real scans (noise SD, spectrum, contrast).
- Ablation switches so each stage (contrast, blur/resample, noise) can be turned on or off, which the segmentation
  changes use to decide which stages help.

## Capabilities

### New Capabilities
- `noise-generation`: fitting a scanner profile from real low-field scans and generating low-field-like training
  pairs (image + labels) from 3 T scans, including the training-time augmentation and the numeric fit check.

### Modified Capabilities
(none: the repo has no specs yet)

## Real low-field data used

- Fit and check (brain): ds006557 people 1–18 (64 mT scanners C and E + 3 T), LUMC paired people; held-out numeric
  check on ds006557 people 19–23 only after the split is frozen.
- Fit (hand): repeat phantom / hand scans from our 12 cm scanner once available; until then the Leiden 46 mT hand
  scans and the 0.2 T Esaote database as stand-ins.

## Out of scope

- Learned image-to-image translation (CycleGAN etc.): only built if the fitted model falls short on segmentation,
  as its own change.
- Choosing the final model version: decided by segmentation Dice in the brain and hand changes, not here.
- Real-vs-fake classifiers and image-realism scores as acceptance criteria (they were run in `image-reconstruction`
  and are not used to decide anything here).

## Impact

- New module `noise_model.py` (fit / apply / augmentation) and `scanner_profiles/*.json`.
- New dependencies: nibabel, numpy, scipy, SimpleITK/ANTs (registration), SynthSeg outputs (tissue masks).
- Used by `add-brain-ventricle-segmentation` and `add-hand-wrist-segmentation`.

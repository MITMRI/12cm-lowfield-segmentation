# Proposal: noise generation model (3 T → low field)

## Why

Segmentation labels exist only at 3 T, but the models have to work on low-field scans: our 12 cm scanner for hands,
and 64 mT Hyperfine Swoop scans for the brain testbed. Earlier work in `image-reconstruction`
(`results/summary_3T_plus_noise.md`) showed that adding Gaussian noise to 3 T does not make it look like 64 mT:

- 64 mT noise is about 13–16 % of local brightness in white and grey matter and 10–12 % in CSF, Rician, and slightly
  smoothed (~1 px, direction-dependent).
- Most of the 64 mT − 3 T difference is resolution (1.5 × 1.5 × 5 mm vs 1 mm) and contrast (CSF much brighter on
  64 mT T2), not noise.
- Every 3 T + noise version was still told apart from real 64 mT by a CNN; the giveaway was fine texture and
  resolution.

So the brain and hand pipelines need one shared, fitted model that turns a 3 T scan and its labels into a scan and
labels that look like a specific low-field scanner, and that can be switched stage by stage to see which part
actually helps segmentation.

## What Changes

- **Scanner profiles:** a versioned JSON file per scanner (e.g. `hyperfine_swoop_64mT_T2`, `mit_12cm_v1`,
  `lumc_46mT_hand_T1`, `esaote_0p2T_T1`) holding fitted noise, resolution and contrast parameters with their
  uncertainty and provenance.
- **Fit:** measures noise from repeat scans (or noise-only / air regions), the point-spread function and slice
  profile from paired or phantom scans, and per-tissue contrast ratios from paired 3 T scans.
- **Apply:** contrast mapping → blur and resample (images and labels) → complex noise with the fitted spectrum and
  brightness-scaled SD → magnitude.
- **Training augmentation:** applies the model on the fly with jittered parameters, as an nnU-Net transform.
- **Stage switches and baselines:** each stage on/off, plain Gaussian noise, histogram matching, so the segmentation
  changes can run ablations.
- **Numeric check:** generated vs real held-out scans per tissue (noise SD, spectrum, contrast, sharpness), pass
  within 10 %.
- **CLI:** `noise_model fit | apply | check | describe`.

## Capabilities

### New Capabilities
- `noise-generation`: fitting a scanner profile from real low-field scans and generating low-field-like training
  pairs (image + labels) from 3 T scans, including the augmentation, stage switches and the numeric check.

### Modified Capabilities
(none)

## Real low-field data used

- **Brain profile fit:** ds006557 people 1–18 (64 mT scanners C and E + 3 T) and the training-split LUMC paired
  people. Numeric check on training-split people held out from the fit by cross-validation; the test people
  (ds006557 19–23, LUMC test) are never used.
- **Hand profile fit:** repeat phantom and hand scans from our 12 cm scanner once available; until then the Leiden
  46 mT hand scans and the 0.2 T Esaote database as stand-ins (separate profiles, clearly named).
- **Physics cross-check:** `jemris-sim/sim6480` simulated noise and blur for our scanner, compared with the fitted
  12 cm profile.

## Out of scope

- Learned image-to-image translation (CycleGAN, diffusion): only built as its own change if the fitted model falls
  short on segmentation.
- k-space / Bloch simulation (that is `sim6480`, used only as a comparison arm).
- Choosing which model version is used for training: decided by segmentation Dice in the brain and hand changes.
- Real-vs-fake classifiers and realism scores as acceptance criteria.

## Success criteria

- The 64 mT profile passes the numeric check (all tissues within 10 %).
- Applying the model costs < 1 s per 3-D volume on one CPU core, so it can run inside training.
- Segmentation trained with the full model beats 3 T-only training on real 64 mT (tested in the brain change).

## Dependencies and order

Needs `add-data-and-evaluation` (paths, registry, splits). Needed by `add-brain-ventricle-segmentation` and
`add-hand-wrist-segmentation`. Brain profile by Jan 13; hand stand-in profile by Jan 13; 12 cm profile as soon as
the hardware team's repeat scans arrive.

## Impact

- New: `noise_model/` package (`fit.py`, `apply.py`, `augment.py`, `check.py`, `cli.py`), `scanner_profiles/*.json`,
  `docs/noise_model.md`.
- Dependencies: numpy, scipy, nibabel, SimpleITK / ANTsPy (registration), batchgeneratorsv2 (nnU-Net transforms),
  SynthSeg outputs for tissue masks.

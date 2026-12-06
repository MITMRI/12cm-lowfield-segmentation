# Proposal: brain ventricle segmentation on real 64 mT scans

## Why

Brains are the only anatomy with public paired low-field / 3 T scans of the same people, so they give real 64 mT test
sets with trustworthy labels: each person's 3 T labels registered onto their own 64 mT scan. That makes the brain the
testbed for the method the hand work needs (train on 3 T labels, make the images look low-field, test on real low
field) before our scanner produces any data.

Ventricles are the target because:
- ventricle volume is what hydrocephalus and normal-pressure hydrocephalus follow-up measures (changes of 15–25 % per
  year matter; 3 T scan-rescan error is 2–5 %);
- CSF is high-contrast at 64 mT, so it is the most reachable brain structure at low field;
- a published Hyperfine Swoop T2 result (Dice 0.82) gives a reference point.

Earlier baselines (2-D U-Net, total-ventricle Dice 0.934 on 3 T neurite-OASIS) were never tested on real 64 mT.

## What Changes

- **Real 64 mT test labels** from paired 3 T, with registration quality gates and a hand-checked subset.
- **Frozen split and one-time test** (via `add-data-and-evaluation`).
- **Baselines:** nnU-Net on 3 T (3 T ceiling), the same model on real 64 mT (A0), SynthSeg zero-shot, MedSAM2 if cheap.
- **Training on 3 T made 64 mT-like** with the noise generation model, and ablation arms A0–A6 that attribute any gain
  to a specific stage.
- **Model comparison** on the winning recipe: nnU-Net vs SynthSeg fine-tuned vs MedSAM2 fine-tuned.
- **Clinical-style checks:** volume agreement (Bland–Altman), scan-rescan agreement between the two 64 mT scanners.

## Capabilities

### New Capabilities
- `brain-ventricle-segmentation`: segmenting lateral, third and fourth ventricles on 64 mT brain scans, its
  low-field test labels, its training recipe selection and its acceptance targets.

### Modified Capabilities
(none)

## Real low-field data used

- **ds006557 (KCL, OpenNeuro):** 23 adults, 3 T GE Premier + two 64 mT Hyperfine Swoops (scanners C and E), T1/T2.
  People 1–18 train/validate (and fit the noise model), 19–23 test, used once.
- **LUMC (Leiden, Zenodo):** 11 people with 64 mT + 3 T (second test site, split frozen before use); 54 unpaired
  64 mT people for qualitative checks only.

## Out of scope

- Classification of any kind (disease, Alzheimer's stage, real vs fake).
- Tumour, lesion, or whole-brain parcellation.
- Hands (separate change).
- Training on real 64 mT labels, except as a last-resort arm if every 3 T-derived arm fails, and then only on
  training-split people.

## Success criteria (acceptance targets)

| Target | Threshold | Reference |
|---|---|---|
| Total-ventricle Dice on real 64 mT test people | ≥ 0.85 | published Swoop T2: 0.82 |
| Median absolute total-ventricle volume error | ≤ 10 % | 3 T scan-rescan 2–5 %; yearly change 15–25 % |
| 64 mT-like training beats 3 T-only (A0) | p < 0.05, paired Wilcoxon | — |
| Scan-rescan volume difference (scanner C vs E, same person) | median ≤ 7 % | 3 T scan-rescan 2–5 % |

## Timeline

| Milestone | By |
|---|---|
| Data inventory, T1/T2 and class decisions, frozen split, test labels | Dec 9 – Dec 16 |
| Baselines (3 T ceiling, A0, SynthSeg zero-shot) | Dec 23 |
| Noise profile fitted (from `add-noise-generation-model`) | Jan 13 |
| Arms A1–A3 | Feb 3 |
| Arms A4–A6, model comparison, one-time test, write-up | Feb 17 |
| Buffer | to Mar 3 |

## Dependencies

`add-data-and-evaluation` (paths, splits, evaluator, test lock) and `add-noise-generation-model` (64 mT T2 profile,
augmentation).

## Impact

- New: `brain/` package (`prepare.py`, `transfer_labels.py`, `train.py` wrappers around nnU-Net, `evaluate.py`),
  `configs/brain_arms.yaml`, `docs/brain_results.md`.
- Compute: ORCD GPUs; about 7 arms × 5 folds × 3 seeds of nnU-Net (2-D or 3-D low-res) — roughly 100 GPU-jobs of
  ≤ 12 h; submitted to all available partitions.

# Plan: brain (ventricle) segmentation on low-field MRI

> **Spec version:** the requirements, acceptance criteria and tasks now live in OpenSpec: [`openspec/changes/add-brain-ventricle-segmentation`](../openspec/changes/add-brain-ventricle-segmentation/), plus the shared [`add-noise-generation-model`](../openspec/changes/add-noise-generation-model/) and [`add-data-and-evaluation`](../openspec/changes/add-data-and-evaluation/). This file keeps the background and data notes.

Status: in progress; code in `brainseg/` ([docs/brain_segmentation.md](brain_segmentation.md)). Companion to the [hand/wrist plan](hand_segmentation_plan.md).

## Why the brain, when the 12 cm scanner images hands

Brains are the only place with public low-field scans that come with high-field scans of the same people, so they
give labeled real low-field test sets (3 T labels registered onto each person's 64 mT scan). That makes the brain
the testbed for training segmentation on high-field labels and testing on real low field; what carries over to the
hand is the method. The brain model is also useful for portable 64 mT brain scanners.

**Target:** the ventricles (lateral, third, fourth; total volume). Ventricle size is what hydrocephalus and
NPH follow-up measure, and CSF is high-contrast on both T1 and T2, so it's the most reachable brain target at low
field.

## Data

| Role | Dataset | What | Status |
|---|---|---|---|
| Labeled high-field (training labels) | neurite-OASIS | 414 subjects, 1.5 T Siemens Vision (OASIS-1), T1 MP-RAGE 1 mm, FreeSurfer labels incl. all ventricles, ages 18–96 (~100 with Alzheimer's) | used before (Dice 0.934, total ventricles) |
| Paired low/high field (real 64 mT test set with 3 T labels; fits the 64 mT contrast) | ds006557 (KCL, OpenNeuro) | 23 adults, 3 T GE Premier + two 64 mT Hyperfine Swoops (scanners C and E), T1/T2; 64 mT 1.5 × 1.5 × 5 mm | downloaded |
| Paired low/high field | LUMC (Leiden, Zenodo) | 65 adults, 87 × 64 mT sessions (Swoop), 11 with 3 T Philips | downloaded |
| Unpaired low field (extra 64 mT validation images) | LUMC 64 mT (54 without 3 T); M4Raw (0.3 T, 183 adults, k-space, repeats); LISA (64 mT, infants) | | LUMC and M4Raw available |
| Same-scanner low field | OSI² ONE (47 mT Halbach, LUMC) | 5 volunteers × 5 sessions, raw k-space | downloaded |

Rules: data stays outside the repo; no scans or images of people committed or posted; identifiers in the LUMC 3 T
sidecars are never read.

**Contrast mismatch to resolve:** OASIS labels are on T1 MP-RAGE, the paired sets' 64 mT scans we used are T2. Pick
one: T1 throughout (the paired sets have 64 mT T1 too), or labels carried to T2 by registering each paired person's
3 T T1 (SynthSeg on any contrast also works: we have SynthSeg labels for ds006557).

## Pipeline

```
OASIS 3 T + ventricle labels ──► noise generation model (fitted on paired 64 mT/3 T) ──► segmentation model (nnU-Net)
                                                                                        │
real 64 mT scans with labels (from the paired 3 T, registered) ──────────────────► Dice, volume error
```

## Done so far

- **Segmentation baselines (high field):** 2-D U-Net, total ventricles on neurite-OASIS, Dice 0.934; 4 ventricles on
  OpenBrain, Dice 0.896 (OpenBrain labels are model-generated). These need redoing on one frozen split (step 1).
- **What 64 mT looks like next to 3 T** (paired data; `image-reconstruction/results/summary_3T_plus_noise.md`): the
  noise is about 13–16 % of local brightness (10–12 % in CSF), Rician and slightly smoothed; most of the 64 mT − 3 T
  difference is contrast and resolution, not noise. So training data should be resampled to 64 mT resolution with
  64 mT contrast, not only noised.

## Steps

**0. Fix the data (by Dec 9)**
- Inventory: counts, contrasts, resolutions and sample figures (local) for every dataset above.
- Decide T1 vs T2 and lateral-only vs all four ventricles.
- Labels for the real low-field test set: each paired person's 3 T ventricle mask (FreeSurfer or SynthSeg),
  registered onto their 64 mT scan; hand-check 5.
- Freeze the split: ds006557 people 1–18 train/validate, 19–23 test (as in the noise work); LUMC paired as a second
  test site.

**1. Baseline segmentation (by Dec 23)**
- nnU-Net on neurite-OASIS 3 T, held-out 3 T Dice (R1 ceiling).
- The same model applied to real 64 mT (how bad without adapting to 64 mT: arm A0).
- SynthSeg zero-shot on 64 mT (no training at all), and MedSAM if cheap.

**2. Noise generation model: make 3 T brains look like 64 mT (Jan 13)**

Turns an OASIS 3 T scan (and its ventricle labels) into a 64 mT-like one during training. Unlike the hand, paired
64 mT/3 T brains exist, so it is fitted on pairs: ds006557 people 1–18 (and LUMC's paired people), never the test people.

*2a. Measure 64 mT* (mostly done in `image-reconstruction`; redo in this repo on the frozen split)
- Noise: from each person's two 64 mT scans (scanner C − E, registered, ÷ √2): SD per tissue as a fraction of
  brightness (≈ 13–16 % white/grey matter, 10–12 % CSF), the 2-D spectrum (≈ 1 px smoothing, direction-dependent),
  Rician.
- Resolution: 1.5 × 1.5 × 5 mm voxels; the real blur by fitting a point-spread function between each person's 3 T
  (blurred) and 64 mT scans.
- Contrast: CSF / grey / white matter brightness ratios at 64 mT vs 3 T, from SynthSeg tissue masks on the paired
  people (CSF is much brighter at 64 mT on T2: that's most of the 64 mT − 3 T difference).

*2b. The model*
1. Map 3 T tissue brightness to 64 mT contrast (per-tissue ratios from 2a; tissues from OASIS's FreeSurfer labels).
2. Blur with the fitted point-spread function, resample images and labels to the 64 mT grid (5 mm slice profile).
3. Add complex noise with the measured 2-D spectrum, SD scaled with local brightness per tissue; take the magnitude.

*2c. Fit and check*
- Fit on people 1–18; numeric check on 19–23: per-tissue noise SD, spectrum and contrast ratios of generated scans
  (from their own 3 T) within ~10 % of their real 64 mT scans. The deciding test is ventricle Dice (2e).

*2d. Code*
- The same `noise_model.py` as the hand plan (`fit`, `apply`, JSON parameters per scanner: here "Hyperfine Swoop
  64 mT T2"); applied as an nnU-Net augmentation with jittered parameters (noise ±20 %, blur ±25 %, contrast ±10 %).

*2e. Choose by segmentation*
- Arms A0–A6 below compare: no model, noise only, resample + blur, + contrast (full model), domain randomization,
  a learned translation (only if the full model falls short). The version with the best ventricle Dice on real
  64 mT validation scans is used.

**2f. Segmentation model choices**
- nnU-Net (3-D low-resolution or 2-D, since 64 mT slices are 5 mm): classes background, left/right lateral, third,
  fourth ventricle; Dice + cross-entropy; 5-fold cross-validation, fold ensemble at test time.
- Compare against SynthSeg (zero-shot and fine-tuned) and MedSAM2 fine-tuned on the same labels.

**3. Train on 64 mT-like data and run the comparisons (Feb 3–17)**

| Arm | Train on → test on real 64 mT | Question |
|---|---|---|
| A0 | 3 T only | how bad with no adaptation to 64 mT? |
| A1 | 3 T + Gaussian | does plain noise help? |
| A2 | 3 T resampled to 64 mT resolution + 64 mT contrast + scaled Rician noise | does matching the scanner beat noise alone? |
| A3 | 3 T + learned translation (if built) | is a learned model worth it? |
| A4 | sweep noise level | how much is right? |
| A5 | sweep amount of training data | does more keep helping? |
| A6 | SynthSeg-style domain randomization | does randomization match a fitted model? |

Same model and training budget for every arm; test set used once at the end; paired Wilcoxon across subjects,
bootstrap 95 % CIs, ≥ 3 seeds.

## Requirements (from the design review)

| Requirement | Metric |
|---|---|
| Accurate ventricle masks | Dice ≥ 0.85 on real 64 mT (a published Swoop T2 result is 0.82) |
| Accurate ventricle volume | median volume error ≤ 10 % (3 T scan-rescan is 2–5 %; hydrocephalus changes 15–25 %/year) |
| 64 mT-like training data helps | beats A0 on real 64 mT, p < 0.05 |

## Timeline (Wednesdays, buffer at the end)

| Milestone | By |
|---|---|
| Data inventory, contrast and label decisions, frozen split | Dec 9 |
| Baseline 3 T segmentation + A0 on real 64 mT + SynthSeg zero-shot | Dec 23 |
| Noise generation model fitted on people 1–18, numeric check on 19–23 | Jan 13 |
| nnU-Net vs SynthSeg vs MedSAM2 on it | Jan 27 |
| Ablations A0–A3 | Feb 3 |
| A4–A6, one-shot test, write-up | Feb 17 |
| Buffer | to Mar 3 |

## Risks

| Risk | Impact | Plan |
|---|---|---|
| Models trained on 3 T-derived data still fail on real 64 mT | High | arms A0–A6 show which step helps; domain randomization (A6) and SynthSeg need no fitting; label a few real 64 mT scans as a last resort |
| T1 labels vs T2 low-field scans | Med | decide in step 0; SynthSeg labels work on any contrast |
| Few paired people (23 + 11) | Med | simple models, bootstrap CIs, two test sites |
| Public 64 mT ≠ our scanner | High for the hand transfer | the brain is the method testbed; the hand plan fits to our scanner's data |

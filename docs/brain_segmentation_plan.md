# Plan: brain (ventricle) segmentation on low-field MRI

Status: plan; the noise-model checks in "Done so far" exist as scripts in `image-reconstruction`, nothing is in this
repo yet. Code will go in `brain_segmentation.py`. Companion to the [hand/wrist plan](hand_segmentation_plan.md).

## Why the brain, when the 12 cm scanner images hands

Paired low-field/high-field scans of the same people only exist for brains, so the brain is where we can fit and
test the degradation model and the train-on-synthetic approach end to end. What carries over to the hand is the
method (degradation model, realism checks, training on synthetic data, ablations); the brain model itself is also
useful for portable 64 mT brain scanners.

**Target:** the ventricles (lateral, third, fourth; total volume). Ventricle size is what hydrocephalus and
NPH follow-up measure, and CSF is high-contrast on both T1 and T2, so it's the most reachable brain target at low
field.

## Data

| Role | Dataset | What | Status |
|---|---|---|---|
| Labeled high-field (training labels) | neurite-OASIS | 414 subjects, 3 T Siemens, T1 MP-RAGE 1 mm, FreeSurfer labels incl. all ventricles, ages 18–96 (~100 with Alzheimer's) | used before (Dice 0.934, total ventricles) |
| Paired low/high field (fit + test the degradation) | ds006557 (KCL, OpenNeuro) | 23 adults, 3 T GE Premier + two 64 mT Hyperfine Swoops (scanners C and E), T1/T2; 64 mT 1.5 × 1.5 × 5 mm | downloaded; used for all noise work below |
| Paired low/high field | LUMC (Leiden, Zenodo) | 65 adults, 87 × 64 mT sessions (Swoop), 11 with 3 T Philips | downloaded |
| Unpaired low field (what synthetic data should look like) | LUMC 64 mT (54 without 3 T); M4Raw (0.3 T, 183 adults, k-space, repeats); LISA (64 mT, infants) | | LUMC and M4Raw available |
| Same-scanner low field | OSI² ONE (47 mT Halbach, LUMC) | 5 volunteers × 5 sessions, raw k-space | downloaded |

Rules: data stays outside the repo; no scans or images of people committed or posted; identifiers in the LUMC 3 T
sidecars are never read.

**Contrast mismatch to resolve:** OASIS labels are on T1 MP-RAGE, the paired sets' 64 mT scans we used are T2. Pick
one: T1 throughout (the paired sets have 64 mT T1 too), or labels carried to T2 by registering each paired person's
3 T T1 (SynthSeg on any contrast also works: we have SynthSeg labels for ds006557).

## Pipeline

```
OASIS 3 T + ventricle labels ──► degradation model (fit on paired 64 mT/3 T) ──► synthetic 64 mT + labels
                                                                                        │
                                                                                 segmentation model
                                                                                        │
real 64 mT scans with labels (from the paired 3 T, registered) ──────────────────► Dice, volume error
```

## Done so far (on paired 64 mT / 3 T data; details in `image-reconstruction/results/summary_3T_plus_noise.md`)

- **Gaussian noise alone does not make 3 T look like 64 mT.** Real 64 mT noise is about 13–16 % of local
  brightness in white and grey matter and 10–12 % in CSF (not one σ), smoothed about 1 px, Rician; but the
  64 mT − 3 T difference is 2–5× the noise in every tissue: it is mostly contrast and resolution.
- **Likelihood test (18 train / 5 test, per tissue):** a single Gaussian σ fails both the level and the shape tests.
- **Classifier (real 64 mT vs fake, site-matched):** every Gaussian-based fake is caught at AUC ≈ 1.0, against
  ≈ 0.8 for two real 64 mT scans; an ablation showed the giveaway is fine texture and resolution, not coarse contrast.
- **Graded realism (learning curve + feature Fréchet distance):** best fake so far (matched contrast + 2-D-spectrum
  Rician noise + histogram matching) is 2.5–3.2 from real, down from 63–98 for 3 T + Gaussian; two real scanners
  are 0.4–0.6 apart. That gap is the work left on the degradation model.
- **Segmentation baselines (high field):** 2-D U-Net, total ventricles on neurite-OASIS, Dice 0.934; 4 ventricles on
  OpenBrain, Dice 0.896 (OpenBrain labels are model-generated).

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
- The same model applied to real 64 mT (how bad is it without any degradation: arm A0).
- SynthSeg zero-shot on 64 mT (no training at all), and MedSAM if cheap.

**2. Degradation model (Jan 13, learned model only if needed by Jan 27)**
- Start from the best fake so far and close the gap: tissue contrast at 64 mT (CSF/grey/white ratios), the
  resolution and slice profile, brightness-scaled Rician noise with the real 2-D spectrum.
- Realism gate before using it: graded realism within 2× of the real-vs-real control, held-out on test people.
- If it can't get there: learned degradation trained on unpaired LUMC 64 mT (CycleGAN-style, with a check that
  ventricles don't move), or physics simulation of the Hyperfine protocol.

**3. Train on synthetic 64 mT and run the ablations (Feb 3–17)**

| Arm | Train on → test on real 64 mT | Question |
|---|---|---|
| A0 | 3 T only | how bad with no degradation? |
| A1 | 3 T + Gaussian | does plain noise help? |
| A2 | 3 T + physics/spectrum-fitted degradation | does modelling the scanner beat Gaussian? |
| A3 | 3 T + learned degradation (if built) | is a learned model worth it? |
| A4 | sweep noise level | how much is right? |
| A5 | sweep amount of synthetic data | does more keep helping? |
| A6 | SynthSeg-style domain randomization | does randomization match a fitted model? |

Same model and training budget for every arm; test set used once at the end; paired Wilcoxon across subjects,
bootstrap 95 % CIs, ≥ 3 seeds.

## Requirements (from the design review)

| Requirement | Metric |
|---|---|
| Accurate ventricle masks | Dice ≥ 0.85 on real 64 mT (a published Swoop T2 result is 0.82) |
| Accurate ventricle volume | median volume error ≤ 10 % (3 T scan-rescan is 2–5 %; hydrocephalus changes 15–25 %/year) |
| Synthetic data looks real | graded realism within 2× of real-vs-real (a plain real-vs-fake classifier saturates at 1.0) |
| Synthetic data helps | beats A0 on real 64 mT, p < 0.05 |

## Timeline (Wednesdays, buffer at the end)

| Milestone | By |
|---|---|
| Data inventory, contrast and label decisions, frozen split | Dec 9 |
| Baseline 3 T segmentation + A0 on real 64 mT + SynthSeg zero-shot | Dec 23 |
| Degradation model v2 passing the realism gate (or go/no-go on a learned one) | Jan 13 |
| Learned degradation, if needed | Jan 27 |
| Ablations A0–A3 | Feb 3 |
| A4–A6, one-shot test, write-up | Feb 17 |
| Buffer | to Mar 3 |

## Risks

| Risk | Impact | Plan |
|---|---|---|
| Degradation model never looks real (fine texture, vendor reconstruction) | High | graded realism tells us how far off; domain randomization (A6) needs no realism; learned model as fallback |
| T1 labels vs T2 low-field scans | Med | decide in step 0; SynthSeg labels work on any contrast |
| Few paired people (23 + 11) | Med | simple models, bootstrap CIs, two test sites |
| Public 64 mT ≠ our scanner | High for the hand transfer | the brain is the method testbed; the hand plan fits to our scanner's data |

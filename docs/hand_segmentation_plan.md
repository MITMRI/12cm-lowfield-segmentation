# Plan: hand and wrist segmentation on the 12 cm low-field MRI

> **Spec version:** the requirements, acceptance criteria and tasks now live in OpenSpec: [`openspec/changes/add-hand-wrist-segmentation`](../openspec/changes/add-hand-wrist-segmentation/), plus the shared [`add-noise-generation-model`](../openspec/changes/add-noise-generation-model/) and [`add-data-and-evaluation`](../openspec/changes/add-data-and-evaluation/). This file keeps the background and data notes.

Status: plan only, nothing implemented yet. Companion to the [brain plan](brain_segmentation_plan.md), which
develops the method on brain data where paired low/high-field scans exist; code will go in `wrist_segmentation.py`
(the hand and wrist share one pipeline).

## Why the hand

A 12 cm bore fits a hand or wrist, not a head. The brain work so far uses public brain data because that's where
paired low/high-field scans exist; the scanner itself will mostly see hands and wrists. Clinical targets there:

- **Rheumatoid arthritis (RA):** synovitis, joint effusion and bone erosions in the wrist and finger joints.
  Low-field extremity MRI (0.2 T) is already used and partly validated for this.
- **Trauma:** occult scaphoid fractures and bone bruising, which X-ray misses.
- **Carpal tunnel:** median nerve swelling (harder: the nerve is a few mm across, near our resolution).

## What we segment (first version)

1. **Bones:** distal radius, ulna, the 8 carpals, metacarpals (phalanges if the field of view allows). Bone is the
   anatomy that every hand protocol shows, it gives the most robust first target, and erosions are measured on it.
2. **Fluid / synovitis:** joint fluid and inflamed synovium around the wrist and MCP joints, on a fluid-sensitive
   (fat-suppressed T2-like) scan. This is the clinically useful one for RA, and comes second.

Tendons and the median nerve wait until we know the scanner's resolution.

## Data: where it comes from

There is no public high-field hand MRI set with segmentation labels that we could confirm (searched Dec 6). What
exists, in order of how much it helps:

| # | Source | What it is | Use | Access |
|---|---|---|---|---|
| 1 | Our 12 cm scanner | the real target; no scans yet | test set, noise model, the point of the project | hardware team (sample scans + specs by Dec 16, per the design review) |
| 2 | Rheumatic-disease hand/wrist database (ICIAP 2015, doi 10.1007/978-3-319-23222-5_18) | 100 T1 volumes from a 0.2 T Esaote ARTOSCAN extremity scanner, 30 RA patients + 10 healthy, segmented by rheumatologists (RheumaSCORE) | the only labeled **low-field** hand set we found: real low-field test set, and labels to train on | hosted on Softeco Sismat's Patient Browser; request access |
| 3 | Leiden (LUMC) 46 mT hand protocol (ISMRM 2025 #4239, Lena, Webb et al.) | T1 + fat-suppressed T2 hand scans on the portable Halbach scanner, volunteers | closest scanner to ours (same group as OSI² ONE and the paired 64 mT/3 T brain set we already use) | email the authors; ask whether any hands were also scanned at 3 T |
| 4 | PIANO hand MRI (arXiv 2106.10893) | 200 hand volumes, 35 people, 50 postures, 3 T, bones modelled | high-field source images (bone masks if they share them) | data release unconfirmed; contact authors |
| 5 | Team's existing wrist data (design review notes) | wrist scans, no pairing | unpaired images; inventory first | internal |
| 6 | Our own paired scans | volunteers scanned on our scanner and at 3 T (MIT/Martinos) | the only way to get paired hand data at our field | needs IRB and scanner time: start the request now, it's the long pole |
| — | Not MRI: wrist radiographs with bone labels (RAM-W600/W1K), wrist CT with carpal labels | 2-D X-ray or CT | bone shape priors at most; not for training the MRI model | public / on request |

Rules carried over from the brain work: data stays outside the repo (paths in a local config), no scans or images of
people committed or posted, and identifiers in vendor sidecars are never read.

## Pipeline

Label 3 T hand/wrist scans with AI help, make them look like our scanner during training, train a segmentation
model, and test it on real low-field scans.

```
3 T hand/wrist scans ──► AI-drafted + corrected masks ──► noise generation model (our scanner) ──► nnU-Net
                                                                                                          │
real 12 cm / 0.2 T / 46 mT scans ─────────────────────────────────────────────────────────► Dice, volumes
```

## Steps

**0. Decisions and inventory (by Dec 9, same as the brain data inventory)**
- Confirm with the hardware team: field strength, in-plane resolution and slice thickness, sequences (T1? fat-
  suppressed fluid-sensitive?), image vs k-space output, field of view (one wrist? a whole hand?), coil.
- Inventory every dataset above that we can get: count, scanner, field, sequence, resolution, labels, healthy vs
  disease. A sample-image figure per dataset, kept local.
- Send the access requests for sources 2, 3, 4, and start the IRB/scanner-time request for source 6.

**1. Labels: AI-assisted segmentation of a 3 T hand/wrist set**

The training labels come from a 3 T hand/wrist set we segment ourselves with AI help, then check by hand. A chat
model can't draw accurate 3-D masks itself; what works is a script it writes and runs around promptable
segmentation models, with people correcting a sample:

- **Get unlabeled 3 T hand/wrist volumes.** No open set turned up (searched Dec 6). In order: PIANO (source 4,
  200 volumes); authors of 3 T/7 T wrist studies that may share on request (e.g. 24 arthroscopy patients at 3 T and
  7 T, PMC12559061; 25 controls + 25 wrist-pain patients, PMC10719234; 86 TFCC patients, doi 10.1007/s00256-017-2739-x);
  a TCIA/OpenNeuro/Zenodo search with wrist terms; our own 3 T scans under the IRB in source 6 (also gives pairs).
  Masks from source 2 (0.2 T) or 4 are used directly where shared.
- **Draft masks automatically.** Per volume: TotalSegmentator (MRI) where it covers the forearm/hand; MedSAM2 (or
  SAM2) for everything else, prompted with a box or a few clicks on 2–3 slices per bone and propagated through the
  volume. Prompts are placed once per volume by a person, or from a bone atlas registered to the volume.
- **Check them automatically.** Flag a volume when a bone's volume is outside the population range, a mask has
  more than one connected piece, neighbouring bones overlap, or masks jump between slices.
- **Correct a sample by hand.** Two people correct the same 10 volumes in 3D Slicer or ITK-SNAP: Dice between them
  is the ceiling for any model, and Dice between draft and corrected masks says how much the drafts can be trusted.
  If drafts are within a few points of inter-rater Dice, keep them for the rest (with flagged volumes corrected);
  otherwise correct every volume.
- **Write a labeling protocol** (which bones, partial volume at joints, fluid vs synovium) before anyone labels.
- **Keep label provenance:** every mask records whether it is AI draft, corrected, or expert, and models report
  results per provenance.

**2. Segmentation models**
- **Classes:** background, distal radius, ulna, the 8 carpals, metacarpals 1–5 (phalanges if in the field of view);
  later a fluid/synovitis class on fluid-sensitive scans. Merge classes the scanner can't separate (e.g. whole
  carpus) if per-bone Dice on the validation set says so.
- **Zero-shot baselines (no training):** MedSAM2 / SAM2 with box prompts, TotalSegmentator MRI where it covers the
  anatomy. These set the floor and double as the labeling tool in step 1.
- **Main model: nnU-Net.** 3-D full-resolution if the scanner's slices are thin, 2-D (or 3-D low-resolution) if
  they're thick; nnU-Net picks patch size, spacing and augmentation from the data. Dice + cross-entropy loss, 5-fold
  cross-validation on the training people, ensemble of folds at test time.
- **Alternatives if nnU-Net struggles:** fine-tuning MedSAM2 on our masks (few labels needed); a SynthSeg-style
  model trained only on label maps with random contrast, resolution and noise (no real images needed at all).

**3. Noise generation model: make 3 T hand scans look like our scanner**

The 3 T masks only help if the model trains on images that look like the 12 cm scanner's. The noise generation model
turns a 3 T hand scan into a 12 cm-like one, applied on the fly during training. There are no paired hand scans at
our field, so it is fitted to measurements of our scanner, not to pairs.

*3a. Measure our scanner (needs the hardware team; by Jan 6)*
- **Noise level and shape:** scan a phantom (and later a volunteer's hand) twice back to back without moving it; the
  difference ÷ √2 is the noise alone. Also record a noise-only scan (RF off) and the air around the hand, if the
  reconstruction keeps it. From these: noise SD as a fraction of local brightness in each tissue, the 2-D noise
  spectrum (how smoothed, and whether differently along readout and phase encode), and the distribution (Rician vs
  heavier-tailed).
- **Resolution:** voxel size and slice thickness from the protocol; the real blur (point-spread function) from a sharp
  phantom edge, since effective resolution is usually coarser than the voxel size.
- **Contrast:** bone / muscle / fat / fluid brightness ratios on our scans of hands, against the same tissues on 3 T
  hands (tissue masks from step 1); our sequences' TE/TR for a physics cross-check.
- Until our scans exist: start from Leiden's 46 mT hand scans (source 3) and the 0.2 T database (source 2), and
  from sim6480's simulation of our scanner.

*3b. The model* (each step a parameter fitted in 3a)
1. Map 3 T tissue brightness to our scanner's contrast (per-tissue ratios, using the step-1 masks; a smooth
   intensity curve between tissues).
2. Blur with the measured point-spread function and resample images and masks to our voxel grid (slice profile
   along z).
3. Add complex noise with the measured 2-D spectrum, its SD scaled with local brightness per tissue; take the
   magnitude (Rician, never negative, correct in dark regions like cortical bone).
4. Optional: heavier tails (Student-t) if 3a shows them; vendor-reconstruction effects only if our scanner applies any.

*3c. Fit and check*
- Fit on the train people / phantom scans only. Quick numeric check on held-out scans: per-tissue noise SD, 2-D
  spectrum and tissue brightness ratios of generated scans within ~10 % of real. No image classifier: the deciding
  test is segmentation (3e).

*3d. Code*
- `noise_model.py` (to write): `fit(real_scans, masks) -> params` and `apply(image_3t, masks, params, rng) ->
  image_lowfield, masks_lowfield`; parameters saved as JSON per scanner, so the same code serves our 12 cm scanner,
  the 46 mT and 0.2 T stand-ins, and the 64 mT brain work.
- Used as an nnU-Net data-augmentation transform: each training sample gets a fresh noise draw, with parameters
  jittered (e.g. noise level ±20 %, blur ±25 %) to cover scan-to-scan and person-to-person variation.

*3e. Choose by segmentation*
- Train the same nnU-Net with: 3 T as is; resample + blur only; + noise; + contrast mapping (the full model);
  physics simulation (sim6480); domain randomization. Keep what gives the best Dice on real low-field validation scans.

**4. Evaluation (segmentation only)**
- Test sets, used once at the end: our 12 cm scans (once labeled), source 2 (0.2 T, rheumatologist masks), source 3
  (46 mT, if we label a few). A validation set of low-field scans from different people picks models and settings.
- Metrics: Dice and 95 % Hausdorff distance per bone; bone and fluid volume error; per-subject results with
  bootstrap 95 % CIs; paired Wilcoxon between training setups; at least 3 seeds.
- Comparisons (same model, same budget): zero-shot MedSAM2 / TotalSegmentator → nnU-Net on 3 T as is → + resampled
  to our resolution → + scanner-like noise → + physics simulation → + domain randomization → + real low-field labels
  (if any). Each answers whether that step improves segmentation on real low-field scans.

## Requirements (proposed, to revise with clinical input)

| Requirement | Metric | Why |
|---|---|---|
| Bone masks are accurate | mean Dice ≥ 0.85 on real low-field test scans (per-bone reported) | carpals are small; 0.85 is about what high-field carpal segmentation reaches; inter-rater Dice from step 1 sets the real ceiling |
| Fluid / synovitis is measurable | volume error ≤ 20 % against expert masks | RA scoring is semi-quantitative; needs clinical input |
| Scanner-like training data helps | beats training on 3 T as is, on real low-field test scans, p < 0.05 | otherwise the extra step isn't worth it |

## Timeline (proposed, Wednesdays, buffer at the end)

| Milestone | By | Done when |
|---|---|---|
| Scanner specs + data access requests sent | Dec 9 | specs table filled; emails/IRB request sent |
| Dataset inventory + sample figures | Dec 16 | counts, resolutions, labels for every source we have |
| Our scanner measured (noise, blur, contrast) | Jan 6 | 3a table from repeat phantom scans |
| AI-drafted 3 T masks + hand-corrected subset | Jan 6 | drafts for every volume we have; 10 corrected by two people; draft-vs-corrected and inter-rater Dice |
| Noise generation model v1 (`noise_model.py`) + numeric check | Jan 13 | held-out noise SD / spectrum / contrast within ~10 % |
| Baselines: MedSAM2 / TotalSegmentator zero-shot, nnU-Net on 3 T as is | Jan 13 | Dice on the labeled low-field validation scans |
| nnU-Net with scanner-like training data, all comparisons | Feb 10 | Dice / volume table per setup with paired stats |
| One-shot test, write-up | Feb 24 | final report |
| Buffer | to Mar 3 | |

## Risks and open questions

| Risk | Impact | Plan |
|---|---|---|
| No labeled hand MRI we can get | High | label our own (step 1); domain randomization needs only label maps |
| No paired hand data at our field | Med | resample + noise + physics simulation need no pairs; IRB for our own pairs |
| Our scanner's resolution is too coarse for carpals | High | get specs first; fall back to coarser targets (whole carpus, radius, effusion) |
| 0.2 T / 46 mT data ≠ our scanner | Med | use them as stand-ins, report per-scanner; switch to our scans as soon as they exist |
| Licensing (non-commercial, data-use agreements) | Med | record terms per dataset in the inventory |

Open questions for the team:
- Which first: bones or RA fluid? (This plan says bones, then fluid.)
- What is the 12 cm scanner's field of view: one wrist, or the whole hand?
- Who can sponsor an IRB for scanning volunteers' hands at 3 T and on our scanner?
- What wrist data does the team already have, from where, and under what terms?

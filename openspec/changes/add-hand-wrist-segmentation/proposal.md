# Proposal: hand and wrist segmentation on the 12 cm low-field scanner

## Why

The 12 cm bore fits a hand or wrist, not a head, so this is what the scanner will actually image. Clinical targets:
rheumatoid arthritis (erosions on bone, synovitis/effusion), occult scaphoid fractures, carpal tunnel. No public
high-field hand MRI set with segmentation labels could be confirmed (searched Dec 6, 2026), and there are no paired
hand scans at our field, so we have to make our own 3 T labels and train on 3 T made to look like our scanner.

## What Changes

- AI-assisted labeling of a 3 T hand/wrist set: automatic draft masks (TotalSegmentator MRI, MedSAM2 / SAM2 with
  prompts), automatic quality flags, a hand-corrected subset with inter-rater agreement, and label provenance.
- Bone segmentation first (distal radius, ulna, 8 carpals, metacarpals 1–5; phalanges if in view), then a
  fluid/synovitis class on fluid-sensitive scans.
- nnU-Net trained on 3 T made 12 cm-like with the noise generation model, against zero-shot baselines.
- Evaluation on real low-field hand scans: our scanner once labeled, the 0.2 T Esaote rheumatology database, Leiden
  46 mT.

## Capabilities

### New Capabilities
- `hand-wrist-segmentation`: segmenting hand/wrist bones (then joint fluid) on low-field scans and its evaluation.
- `assisted-labeling`: producing, checking and tracking 3 T hand/wrist training masks with AI drafts and human
  correction.

### Modified Capabilities
(none)

## Real low-field data used

- 0.2 T Esaote ARTOSCAN rheumatology database (100 T1 volumes, rheumatologist masks) — on request.
- Leiden 46 mT hand scans — on request.
- Our 12 cm scanner's hand scans, once they exist and are labeled; they become the main test set.

## Out of scope

- Classification (RA vs healthy, fracture yes/no).
- Tendons and the median nerve until the scanner's resolution is known.
- Brain work (separate change).

## Impact

- `wrist_segmentation.py`, `labeling/` scripts; nnU-Net dataset folders outside the repo.
- Depends on `add-noise-generation-model` (hand scanner profiles).
- [external] data access requests, IRB and scanner time for paired 3 T / 12 cm scans.

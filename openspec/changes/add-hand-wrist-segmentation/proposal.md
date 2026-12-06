# Proposal: hand and wrist segmentation on the 12 cm low-field scanner

## Why

The 12 cm bore fits a hand or wrist, not a head, so this is what our scanner will actually image. Clinical targets:

- **Rheumatoid arthritis (RA):** bone erosions, synovitis and joint effusion in the wrist and finger joints; low-field
  extremity MRI (0.2 T) is already used and partly validated for RA.
- **Trauma:** occult scaphoid fractures and bone bruising that X-ray misses.
- **Carpal tunnel:** median nerve swelling (later; the nerve is a few mm across, near our resolution).

No public high-field hand MRI set with segmentation labels could be confirmed (searched Dec 6, 2026), and there are no
paired hand scans at our field. So we must (1) make our own 3 T hand/wrist labels with AI help and human
correction, (2) train on 3 T made to look like our scanner with the noise generation model, and (3) test on real
low-field hand scans. The brain change proves the method where pairs exist; this change carries it to the hand.

## What Changes

- **Assisted labeling** of a 3 T hand/wrist set: labeling protocol, AI-drafted masks (TotalSegmentator MRI, MedSAM2 /
  SAM2 with prompts or atlas-placed prompts), automatic quality flags, two-person correction of a subset with
  agreement statistics, and provenance on every mask.
- **Bone segmentation first** (distal radius, ulna, 8 carpals, metacarpals 1–5; phalanges if in view), then a
  **joint fluid / synovitis** class on fluid-sensitive scans.
- **Training on 3 T made 12 cm-like** with the noise generation model, against zero-shot baselines and ablations
  including the `sim6480` physics simulation.
- **Evaluation on real low-field hand scans** per site: our 12 cm scanner (once labeled), 0.2 T Esaote rheumatology
  database, Leiden 46 mT.

## Capabilities

### New Capabilities
- `hand-wrist-segmentation`: segmenting hand/wrist bones (then joint fluid) on low-field scans, how the recipe is
  chosen, and its acceptance targets.
- `assisted-labeling`: producing, checking and tracking 3 T hand/wrist training masks with AI drafts and human
  correction.

### Modified Capabilities
(none)

## Data sources

| # | Source | What | Role | Access |
|---|---|---|---|---|
| 1 | Our 12 cm scanner | no scans yet | main test set, noise profile | hardware team (samples + specs by Dec 16) |
| 2 | Rheumatic-disease hand/wrist database (ICIAP 2015) | 100 T1 volumes, 0.2 T Esaote ARTOSCAN, 30 RA + 10 healthy, rheumatologist masks | labeled low-field test set; labels to train on | request via Softeco Sismat |
| 3 | Leiden 46 mT hand protocol (ISMRM 2025 #4239) | T1 + fat-suppressed T2 hands, portable Halbach | closest scanner to ours | email authors |
| 4 | PIANO (arXiv 2106.10893) | 200 hand volumes, 35 people, 3 T | unlabeled 3 T source for assisted labeling | contact authors |
| 5 | 3 T / 7 T wrist study authors | wrist volumes on request | unlabeled 3 T source | email authors |
| 6 | Our own paired scans (IRB) | volunteers on our scanner + 3 T (MIT / Martinos) | the only paired hand data at our field | IRB + scanner time; long pole |
| 7 | Team's existing wrist data | unknown | inventory first | internal |

## Real low-field data used

Sources 1, 2 and 3; results always reported per source.

## Out of scope

- Classification (RA vs healthy, fracture yes/no, scoring).
- Tendons and the median nerve until the scanner's resolution is known.
- Non-MRI data (radiographs, CT) except as shape priors for prompt placement.
- Brains (separate change).

## Success criteria (proposed; to revise with clinical input)

| Target | Threshold | Why |
|---|---|---|
| Mean bone Dice on real low-field test scans | ≥ 0.85 (per-bone reported) | ~ high-field carpal segmentation; inter-rater Dice sets the real ceiling |
| Joint fluid volume error vs expert masks | median ≤ 20 % | RA scoring is semi-quantitative |
| Scanner-like training beats 3 T as is | p < 0.05, paired Wilcoxon | otherwise the extra step isn't worth it |
| AI drafts usable without full correction | within 0.03 Dice of inter-rater agreement | decides labeling effort |

## Timeline

| Milestone | By |
|---|---|
| Scanner specs + data access requests + IRB request sent | Dec 9 |
| Dataset inventory | Dec 16 |
| Our scanner measured; AI drafts + 10 corrected volumes | Jan 6 |
| Hand noise profile v1; zero-shot and 3 T-only baselines | Jan 13 |
| Scanner-like training, all comparisons | Feb 10 |
| One-time test, write-up | Feb 24 |
| Buffer | to Mar 3 |

## Dependencies

`add-data-and-evaluation`, `add-noise-generation-model` (hand profiles). External: hardware team (specs, scans),
dataset owners, IRB.

## Impact

- New: `hand/` package (`prepare.py`, `train.py`, `evaluate.py`), `labeling/` (`draft.py`, `flags.py`,
  `agreement.py`, `provenance.py`), `docs/labeling_protocol.md`, `docs/scanner_specs.md`, `docs/hand_results.md`.
- Tools: TotalSegmentator, MedSAM2 / SAM2, 3D Slicer or ITK-SNAP for correction, nnU-Net.

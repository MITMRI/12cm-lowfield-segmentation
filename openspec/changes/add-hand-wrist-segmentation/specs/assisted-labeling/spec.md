# Spec Delta

## Purpose

Produces 3 T hand/wrist training masks with AI-drafted segmentations, automatic quality flags and human correction,
and records how trustworthy each mask is.

## ADDED Requirements

### Requirement: Draft masks
The system SHALL produce a draft bone mask for every unlabeled 3 T hand/wrist volume, from TotalSegmentator MRI where
it covers the anatomy and from a promptable model (MedSAM2 / SAM2) with box or point prompts on 2–3 slices per bone
otherwise.

#### Scenario: Draft for a new volume
- **WHEN** a 3 T wrist volume and its prompts are given
- **THEN** a label map with the bone classes is written next to a record of the model and prompts used

### Requirement: Automatic quality flags
The system SHALL flag a mask when a bone's volume is outside the 1st–99th percentile of the labeled population, a bone
has more than one connected component, two bones overlap, or a bone's area changes by more than 50 % between adjacent
slices.

#### Scenario: Fragmented bone
- **WHEN** a draft scaphoid has two connected components
- **THEN** the volume is listed in the flag report with the reason "fragmented: scaphoid"

### Requirement: Agreement on a corrected subset
Two people SHALL correct the same 10 volumes; the system SHALL report inter-rater Dice and draft-vs-corrected Dice per
bone. Drafts SHALL be used uncorrected only if their mean Dice to corrected masks is within 0.03 of inter-rater Dice.

#### Scenario: Drafts good enough
- **WHEN** draft-vs-corrected Dice is 0.88 and inter-rater Dice is 0.90
- **THEN** the remaining drafts are accepted (flagged ones corrected) and the decision is recorded

#### Scenario: Drafts not good enough
- **WHEN** draft-vs-corrected Dice is 0.80 and inter-rater Dice is 0.90
- **THEN** every volume is marked as needing correction

### Requirement: Label provenance
Every mask SHALL carry a provenance value of `ai_draft`, `corrected` or `expert`, and the labeling protocol version.

#### Scenario: Provenance recorded
- **WHEN** any mask is saved
- **THEN** its sidecar JSON holds provenance, protocol version, annotator ID (team member, not patient) and date

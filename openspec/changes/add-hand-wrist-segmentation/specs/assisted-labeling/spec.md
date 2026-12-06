# Spec Delta

## Purpose

Produces 3 T hand/wrist training masks with AI-drafted segmentations, automatic quality flags and human correction,
and records how trustworthy each mask is.

## ADDED Requirements

### Requirement: Labeling protocol first
A versioned labeling protocol SHALL define every class, boundary rules (cortical vs marrow bone, partial volume at
joints, fluid vs synovium) and examples, and no mask SHALL be corrected before protocol v1 exists.

#### Scenario: Protocol version on masks
- **WHEN** a corrected mask is saved
- **THEN** its sidecar names the protocol version it was corrected under

### Requirement: Draft masks
The system SHALL produce a draft bone mask for every unlabeled 3 T hand/wrist volume, using TotalSegmentator MRI for
bones it covers and a promptable model (MedSAM2 / SAM2) with box or point prompts on 2–3 slices per bone otherwise,
propagated through the volume.

#### Scenario: Draft for a new volume
- **WHEN** a 3 T wrist volume and its prompts are given
- **THEN** a label map with the bone classes is written, with a record of model versions and prompts

### Requirement: Prompt sources
Prompts SHALL come either from a person (recorded with their initials and time) or from a bone atlas registered to the
volume, and the source SHALL be recorded per bone.

#### Scenario: Atlas prompts
- **WHEN** atlas registration places prompts automatically
- **THEN** each bone's prompt record says `atlas` and the atlas version

### Requirement: Automatic quality flags
The system SHALL flag a mask when a bone's volume is outside the 1st–99th percentile of accepted masks (or of
published ranges before 20 accepted masks exist), a bone has more than one connected component, two bones overlap by
any voxel, or a bone's cross-sectional area changes by more than 50 % between adjacent slices.

#### Scenario: Fragmented bone
- **WHEN** a draft scaphoid has two connected components
- **THEN** the volume is listed in the flag report with reason `fragmented: scaphoid`

#### Scenario: Overlap
- **WHEN** draft lunate and capitate share voxels
- **THEN** the flag report lists `overlap: lunate/capitate` with the voxel count

### Requirement: Agreement on a corrected subset
Two people SHALL independently correct the same 10 volumes; the system SHALL report per-bone inter-rater Dice and
draft-vs-corrected Dice.

#### Scenario: Agreement report
- **WHEN** both corrections of the 10 volumes are saved
- **THEN** a table lists per-bone inter-rater Dice, draft-vs-corrected Dice and HD95 for each

### Requirement: Accept-or-correct rule
Drafts SHALL be used uncorrected (except flagged ones, which are always corrected) only if mean draft-vs-corrected Dice
is within 0.03 of mean inter-rater Dice; otherwise every volume SHALL be corrected.

#### Scenario: Drafts good enough
- **WHEN** draft-vs-corrected Dice is 0.88 and inter-rater Dice is 0.90
- **THEN** unflagged drafts are accepted, flagged ones are queued for correction, and the decision is logged

#### Scenario: Drafts not good enough
- **WHEN** draft-vs-corrected Dice is 0.80 and inter-rater Dice is 0.90
- **THEN** every volume is queued for correction

### Requirement: Label provenance
Every mask SHALL have a sidecar JSON with provenance (`ai_draft`, `corrected` or `expert`), protocol version, model and
prompt record, annotator (team member initials, never patient data) and date.

#### Scenario: Provenance recorded
- **WHEN** any mask is saved
- **THEN** its sidecar contains all listed fields, or the save fails naming the missing one

### Requirement: Correction tool round-trip
Masks SHALL be exportable to and importable from 3D Slicer / ITK-SNAP without changing geometry or label values.

#### Scenario: Round-trip
- **WHEN** a mask is exported, opened and saved unchanged in the tool, and imported
- **THEN** the imported mask is voxel-identical to the original

# Spec Delta

## Purpose

Segments hand and wrist bones, and later joint fluid, on low-field scans from the 12 cm scanner and its stand-ins
using models trained on 3 T labels, and defines how the training recipe is chosen and what the model must achieve.

## ADDED Requirements

### Requirement: Accepted input
The segmenter SHALL accept a low-field hand/wrist scan as NIfTI in any orientation, with a declared scanner profile
name, and SHALL return results on the input's original grid.

#### Scenario: Profile declared
- **WHEN** a 0.2 T Esaote scan is segmented with profile `esaote_0p2T_T1`
- **THEN** the output label map has the input's exact shape and affine and the profile name is in the summary

#### Scenario: Unknown scanner
- **WHEN** no profile name is given
- **THEN** the segmenter refuses and lists the available profiles

### Requirement: Bone classes and volumes
The output SHALL contain background, distal radius, ulna, scaphoid, lunate, triquetrum, pisiform, trapezium,
trapezoid, capitate, hamate and metacarpals 1–5 (phalanges only if in view), with per-bone volume in mL.

#### Scenario: Volumes reported
- **WHEN** a scan is segmented
- **THEN** a JSON summary lists each present label with its volume in mL, and bones outside the field of view are marked `not_in_view`

### Requirement: Class merging rule
A bone class SHALL be merged into a coarser class (e.g. carpus) only if its mean validation Dice is < 0.5 across 3
seeds, and every merge SHALL be logged with the Dice that justified it.

#### Scenario: Merging a carpal
- **WHEN** the pisiform's validation Dice is 0.41
- **THEN** it may be merged into "carpus" and the merge is logged in `docs/decisions.md` with that Dice

### Requirement: Field-of-view handling
Bones partly outside the scan's field of view SHALL be excluded from Dice for that scan and reported separately.

#### Scenario: Cut-off metacarpal
- **WHEN** a reference metacarpal touches the edge of the scan volume
- **THEN** it is excluded from that scan's Dice and counted in a `truncated` column

### Requirement: Training uses only training-split people
No scan or label from a test person SHALL be used for training, validation, noise fitting, prompt tuning or
hyperparameter choice.

#### Scenario: Leak check
- **WHEN** a training run starts
- **THEN** its manifest is checked against the frozen splits and the run aborts if any test person appears

### Requirement: Baselines
The change SHALL report on low-field validation scans: MedSAM2 / SAM2 zero-shot with box prompts, TotalSegmentator MRI
where it covers the anatomy, and nnU-Net trained on 3 T as is.

#### Scenario: Baseline table
- **WHEN** baselines finish
- **THEN** a per-site table lists per-bone Dice, HD95 and volume error with CIs for each baseline

### Requirement: Recipe chosen by ablation on validation scans
The training recipe SHALL be chosen by mean bone Dice on real low-field validation scans, comparing with the same model
and budget: 3 T as is, resample + blur only, + noise, full noise model, `sim6480` physics simulation and domain
randomization.

#### Scenario: Arm table
- **WHEN** ablations finish
- **THEN** each arm's validation Dice (mean, 95 % CI, seeds) and paired difference vs 3 T as is are listed, and the best mean is chosen

### Requirement: Bone accuracy target
The final model SHALL reach mean bone Dice ≥ 0.85 on real low-field test scans, with per-bone Dice and HD95 reported per
site.

#### Scenario: Dice target
- **WHEN** the final model is evaluated once on the low-field test scans
- **THEN** mean and per-bone Dice with bootstrap 95 % CIs and HD95 are reported per site, marked met only if mean Dice ≥ 0.85

### Requirement: Comparison with human agreement
Test Dice SHALL be reported next to the inter-rater Dice from assisted labeling, per bone.

#### Scenario: Ceiling shown
- **WHEN** the results table is written
- **THEN** each bone row has model Dice and inter-rater Dice side by side

### Requirement: Fluid volume target
Once the fluid/synovitis class exists, the model SHALL estimate per-joint fluid volume with median absolute error ≤ 20 %
against expert masks on fluid-sensitive scans.

#### Scenario: Fluid volume
- **WHEN** the fluid model is evaluated on expert-labeled fluid-sensitive scans
- **THEN** per-person and per-joint volume errors and their median are reported, marked met only if ≤ 20 %

### Requirement: Scanner-like training must help
The model trained with the noise generation model SHALL beat the same model trained on 3 T as is, on real low-field
test scans, by paired Wilcoxon on per-person mean bone Dice, p < 0.05.

#### Scenario: Paired comparison
- **WHEN** both setups are evaluated on the same people with ≥ 3 seeds
- **THEN** the paired difference, its 95 % CI and the p-value are reported per site

### Requirement: Results per site and label provenance
Results SHALL be reported separately per scanner (12 cm, 0.2 T, 46 mT) and per training-label provenance (AI draft,
corrected, expert).

#### Scenario: Mixed test sites
- **WHEN** test scans come from more than one scanner
- **THEN** no pooled number is reported without per-scanner numbers beside it

### Requirement: Inference cost
Segmenting one hand/wrist scan SHALL take ≤ 60 s on one GPU including the fold ensemble.

#### Scenario: Timing
- **WHEN** 10 scans are segmented
- **THEN** the median time per scan is reported and is ≤ 60 s

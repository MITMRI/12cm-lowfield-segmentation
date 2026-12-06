# Spec Delta

## Purpose

Segments hand and wrist bones, and later joint fluid, on low-field scans from the 12 cm scanner and its stand-ins,
using models trained on 3 T labels, and defines how that is measured.

## ADDED Requirements

### Requirement: Bone classes
The segmentation SHALL output background, distal radius, ulna, the 8 carpals and metacarpals 1–5 on the input
scan's grid; classes the scanner cannot separate MAY be merged only when validation per-bone Dice is < 0.5, and the
merge SHALL be recorded.

#### Scenario: Output on a low-field hand scan
- **WHEN** a model segments a 0.2 T or 12 cm hand scan
- **THEN** the label map has the scan's shape and affine and per-bone volumes in mL are reported

#### Scenario: Merging a class
- **WHEN** a carpal's validation Dice is below 0.5
- **THEN** it may be merged into a "carpus" class and the merge is logged with the Dice that justified it

### Requirement: Bone accuracy on real low field
The final model SHALL reach mean bone Dice ≥ 0.85 on real low-field test scans, with per-bone Dice and 95 % Hausdorff
distance reported.

#### Scenario: Dice target
- **WHEN** the final model is evaluated on the low-field test set
- **THEN** mean and per-bone Dice with bootstrap 95 % CIs and HD95 are reported per test site, marked met only if mean Dice ≥ 0.85

### Requirement: Fluid volume accuracy
Once the fluid/synovitis class is added, the model SHALL estimate joint fluid volume within 20 % of expert masks.

#### Scenario: Fluid volume
- **WHEN** the fluid model is evaluated on expert-labeled fluid-sensitive scans
- **THEN** per-person absolute volume error is reported and the target is met only if the median is ≤ 20 %

### Requirement: Scanner-like training must help
The model trained with the noise generation model SHALL beat the same model trained on 3 T as is, on real low-field
test scans, by paired Wilcoxon on per-person Dice, p < 0.05.

#### Scenario: Paired comparison
- **WHEN** both setups are evaluated on the same people with ≥ 3 seeds
- **THEN** the paired Dice difference, its 95 % CI and the p-value are reported

### Requirement: Results per site and per label source
Results SHALL be reported separately per scanner (12 cm, 0.2 T, 46 mT) and per training-label provenance.

#### Scenario: Mixed test sites
- **WHEN** test scans come from more than one scanner
- **THEN** no pooled number is reported without the per-scanner numbers beside it

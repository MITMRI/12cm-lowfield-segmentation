# Spec Delta

## Purpose

Segments the brain ventricles on real 64 mT scans using models trained on 3 T labels, and defines how that is
measured, so the low-field training method can be tested where paired ground truth exists.

## ADDED Requirements

### Requirement: Ventricle classes
The segmentation SHALL output background, left lateral, right lateral, third and fourth ventricle on the input 64 mT
scan's voxel grid, and report total ventricular volume in mL.

#### Scenario: Output on a 64 mT scan
- **WHEN** a model segments a ds006557 64 mT T2 scan
- **THEN** the label map has the scan's shape and affine and only the five label values
- **AND** a per-class and total volume in mL is reported

### Requirement: Low-field test labels from paired 3 T
Each paired person's 64 mT test label SHALL be their 3 T ventricle mask registered onto their 64 mT scan, and 5
people SHALL be checked by hand before any result is reported.

#### Scenario: Hand check passes
- **WHEN** 5 registered labels are reviewed
- **THEN** each is recorded as accepted or corrected, and the Dice between transferred and corrected labels is reported

### Requirement: Frozen person-level split
Training and model choices SHALL use only ds006557 people 1–18 (and non-test LUMC people); people 19–23 and the LUMC
paired test people SHALL be evaluated once, after every choice is fixed.

#### Scenario: Test set used once
- **WHEN** the final evaluation is run
- **THEN** a log records the date, model version and noise-profile version, and a second run on the test set is refused unless the log entry is removed by a person

### Requirement: Accuracy on real 64 mT
The final model SHALL reach mean total-ventricle Dice ≥ 0.85 on the real 64 mT test people.

#### Scenario: Dice target
- **WHEN** the final model is evaluated on ds006557 people 19–23
- **THEN** mean total-ventricle Dice and its bootstrap 95 % CI are reported, and the target is marked met only if the mean is ≥ 0.85

### Requirement: Volume accuracy
The final model SHALL reach median absolute total-ventricle volume error ≤ 10 % against the transferred 3 T labels.

#### Scenario: Volume target
- **WHEN** the final model is evaluated on the test people
- **THEN** per-person volume errors and their median are reported, marked met only if the median is ≤ 10 %

### Requirement: 64 mT-like training must beat no adaptation
The model trained with the noise generation model SHALL beat the same model trained on 3 T as is (arm A0) on real
64 mT, by paired Wilcoxon on per-person Dice, p < 0.05.

#### Scenario: Paired comparison
- **WHEN** both arms are evaluated on the same people with ≥ 3 seeds
- **THEN** per-person Dice for both, the paired difference with a bootstrap 95 % CI and the Wilcoxon p-value are reported

### Requirement: Ablation arms decide the training data
The training-data recipe SHALL be chosen by ventricle Dice on real 64 mT validation people, comparing at least: 3 T
only (A0), 3 T + Gaussian (A1), the full noise model (A2), a noise-level sweep (A4), a training-size sweep (A5) and
domain randomization (A6), with the same model and budget per arm.

#### Scenario: Arm table
- **WHEN** the ablations finish
- **THEN** a table lists each arm's validation Dice (mean, 95 % CI, seeds) and the chosen arm is the one with the best mean Dice

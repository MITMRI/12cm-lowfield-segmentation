# Spec Delta

## Purpose

Scores segmentations against reference labels the same way in every experiment, compares training setups with
paired statistics, and protects test sets so each is used once.

## ADDED Requirements

### Requirement: Per-person, per-class metrics
For each person and class, the evaluator SHALL report Dice, 95 % Hausdorff distance in mm (HD95), reference volume,
predicted volume and signed and absolute volume error in percent, computed in the reference label's voxel space.

#### Scenario: Metrics table
- **WHEN** predictions and reference labels for 5 people are evaluated
- **THEN** a CSV is written with one row per person × class and the listed columns

#### Scenario: Grid mismatch
- **WHEN** a prediction's shape or affine differs from its reference by more than 1e-3 mm
- **THEN** the evaluator stops with an error naming the person

### Requirement: Empty-structure handling
When a class is absent in both prediction and reference, Dice SHALL be recorded as not applicable rather than 0 or 1;
when absent in exactly one, Dice SHALL be 0 and HD95 SHALL be recorded as not finite.

#### Scenario: Structure missing from prediction
- **WHEN** the reference has a fourth ventricle and the prediction has none
- **THEN** that row shows Dice 0 and HD95 "inf", and the summary counts it as a miss

### Requirement: Uncertainty over people
Summary values SHALL be means (and medians for volume error) over people with bootstrap 95 % CIs from 10 000 resamples
of people, with the random seed recorded.

#### Scenario: Summary with CIs
- **WHEN** a setup is summarized
- **THEN** each summary value is shown as value [lower, upper] and the number of people

### Requirement: Paired comparison between setups
Two setups SHALL be compared only on the same people, reporting the mean paired difference with its bootstrap 95 % CI
and the two-sided Wilcoxon signed-rank p-value; with more than two setups, p-values SHALL be Holm-corrected.

#### Scenario: Different people
- **WHEN** two setups are compared and their person lists differ
- **THEN** the comparison stops and lists the unmatched people

#### Scenario: Several arms
- **WHEN** six arms are each compared with the baseline arm
- **THEN** both raw and Holm-corrected p-values are reported

### Requirement: Seeds
Every training setup SHALL be run with at least 3 seeds; per-person metrics SHALL be averaged over seeds before
statistics across people, and the seed spread SHALL be reported.

#### Scenario: Too few seeds
- **WHEN** a comparison is requested for a setup with 2 seeds
- **THEN** the report marks it as preliminary and does not state a significance result

### Requirement: Per-site reporting
Results from different scanners or sites SHALL be reported separately; a pooled number SHALL only appear next to the
per-site numbers.

#### Scenario: Two sites
- **WHEN** ds006557 and LUMC test people are evaluated together
- **THEN** the report has a row per site and a pooled row

### Requirement: Test-set lock
Each test set SHALL be evaluable once per change; the first evaluation writes a lock entry (date, git commit, model
checkpoint hash, noise profile version), and later evaluations SHALL be refused until a person deletes the entry in a
commit that explains why.

#### Scenario: Second test run
- **WHEN** the final evaluation is run again on a locked test set
- **THEN** it exits non-zero and prints the existing lock entry

### Requirement: Run log
Every evaluation SHALL append a run-log entry with git commit, config, dataset registry versions, split hashes, noise
profile version, seeds and output paths; metric tables SHALL be stored as CSV with no images.

#### Scenario: Traceable number
- **WHEN** a Dice value appears in a results document
- **THEN** it can be found in a CSV referenced by exactly one run-log entry

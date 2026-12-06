# Spec Delta

## Purpose

Segments the brain ventricles on real 64 mT scans using models trained on 3 T labels, and defines how the training
recipe is chosen and what the model must achieve, so the low-field training method is proven where paired ground
truth exists.

## ADDED Requirements

### Requirement: Accepted input
The segmenter SHALL accept a 64 mT brain scan as NIfTI in any orientation, in the contrast chosen in the
decisions log (T2 by default), and SHALL return results in the input's original orientation and grid.

#### Scenario: Oblique or reoriented input
- **WHEN** a scan stored in LPS orientation is segmented
- **THEN** the output label map has the input's exact shape and affine

#### Scenario: Wrong contrast
- **WHEN** the scan's sidecar sequence does not match the model's contrast
- **THEN** the segmenter refuses with a message naming the expected contrast

### Requirement: Ventricle classes and volumes
The output SHALL contain only background, left lateral, right lateral, third and fourth ventricle labels, and the
segmenter SHALL report each class's volume and the total in mL.

#### Scenario: Volumes reported
- **WHEN** a scan is segmented
- **THEN** a JSON summary lists the five label values and the volume in mL of each ventricle and of their total

### Requirement: Test labels from paired 3 T
Each paired person's 64 mT reference label SHALL be their 3 T ventricle segmentation registered onto each of their
64 mT scans by rigid registration and majority-vote resampling onto that scan's grid.

#### Scenario: Reference written on the scan's own grid
- **WHEN** a person passes the registration gate
- **THEN** a label map with values 0–4 is written for each 64 mT scan with that scan's exact shape and affine

### Requirement: Reference registration gate
A person SHALL be excluded and logged when the 3 T → scanner C and 3 T → scanner E → scanner C registrations disagree
by more than 2 mm RMS over the brain, when less than 98 % of the registered 3 T brain lies inside the 64 mT head, or
when the two 64 mT head masks overlap with Dice < 0.9.

#### Scenario: Registration gate
- **WHEN** a person's two registration routes to scanner C disagree by 2.17 mm RMS
- **THEN** that person is excluded from evaluation and the exclusion is written to the run log

### Requirement: Volume reference
Each reference SHALL record the person's 3 T ventricle volumes in mL, which are the reference for volume error,
alongside the majority-vote label's volumes (majority vote onto 5 mm slices shrinks thin ventricles).

#### Scenario: Volumes recorded
- **WHEN** a reference label is written
- **THEN** its summary lists the 3 T volumes, the majority-vote volumes and their percentage difference per class

### Requirement: Hand-checked reference subset
At least 5 transferred reference labels SHALL be reviewed by a person and recorded as accepted or corrected before any
result is reported, and the Dice between transferred and corrected labels SHALL be reported.

#### Scenario: Review recorded
- **WHEN** the 5 reviews are done
- **THEN** each person's status, reviewer (team member) and transferred-vs-corrected Dice are in the review log

### Requirement: Training uses only training-split people
No scan or label from a test person SHALL be used for training, validation, noise fitting, normalization statistics or
hyperparameter choice.

#### Scenario: Leak check
- **WHEN** a training run starts
- **THEN** its dataset manifest is checked against the frozen splits and the run aborts if any test person appears

### Requirement: Baselines
The change SHALL report on real 64 mT validation people: nnU-Net trained and tested on 3 T (ceiling), the same model on
64 mT (A0), and SynthSeg zero-shot.

#### Scenario: Baseline table
- **WHEN** baselines finish
- **THEN** a table lists per-class Dice, HD95 and volume error for each baseline with CIs

### Requirement: Recipe chosen by ablation on validation people
The training recipe SHALL be chosen by mean total-ventricle Dice on real 64 mT validation people, comparing with the
same model and budget at least: A0 3 T only, A1 3 T + Gaussian, A2 full noise model, A3 learned translation (only if
built), A4 noise-level sweep, A5 training-size sweep, A6 domain randomization.

#### Scenario: Arm table
- **WHEN** the ablations finish
- **THEN** each arm's validation Dice (mean, 95 % CI, seeds) and paired difference vs A0 are listed, and the chosen arm is the best mean

#### Scenario: Stage attribution
- **WHEN** A2 beats A1
- **THEN** the stage-switch runs (noise only, + resample/blur, + contrast) are reported so the gain is attributed to stages

### Requirement: Model comparison on the chosen recipe
On the chosen recipe, nnU-Net SHALL be compared with SynthSeg fine-tuned and MedSAM2 fine-tuned on the same training
data and validation people.

#### Scenario: Comparison table
- **WHEN** the three models are trained
- **THEN** a paired comparison table with Holm-corrected p-values is reported

### Requirement: Ventricle Dice target
The final model SHALL reach mean total-ventricle Dice ≥ 0.85 on the real 64 mT test people, with per-class Dice and
HD95 reported.

#### Scenario: Dice target
- **WHEN** the final model is evaluated once on ds006557 people 19–23
- **THEN** the mean total-ventricle Dice and its bootstrap 95 % CI are reported, marked met only if the mean is ≥ 0.85

### Requirement: Volume accuracy target
The final model SHALL reach median absolute total-ventricle volume error ≤ 10 %, measured against each person's 3 T
ventricle volume (not the majority-vote reference label's), with a Bland–Altman bias and 95 % limits of agreement
reported.

#### Scenario: Volume target
- **WHEN** the final model is evaluated on the test people
- **THEN** per-person volume errors, their median and the Bland–Altman bias and limits are reported, marked met only if the median is ≤ 10 %

### Requirement: Beats no adaptation
The model trained with the noise generation model SHALL beat A0 on real 64 mT test people by paired Wilcoxon on
per-person total-ventricle Dice, p < 0.05.

#### Scenario: Paired test
- **WHEN** the chosen arm and A0 are evaluated on the same people with ≥ 3 seeds
- **THEN** the paired difference, its 95 % CI and the p-value are reported

### Requirement: Scan-rescan agreement
For people with scans from both 64 mT scanners, the median absolute difference in total-ventricle volume between the
two scans SHALL be ≤ 7 %.

#### Scenario: C vs E
- **WHEN** the final model segments both 64 mT scans of each test person
- **THEN** per-person volume differences and their median are reported, marked met only if ≤ 7 %

### Requirement: Second site
Results on LUMC paired test people SHALL be reported separately from ds006557.

#### Scenario: LUMC results
- **WHEN** the one-time test runs
- **THEN** LUMC Dice, volume error and CIs appear in their own row

### Requirement: Inference cost
Segmenting one 64 mT scan SHALL take ≤ 60 s on one GPU including the fold ensemble.

#### Scenario: Timing
- **WHEN** 10 scans are segmented
- **THEN** the median time per scan is reported and is ≤ 60 s

### Requirement: Failure review
The worst 3 test people by Dice SHALL be reviewed and the likely cause recorded (registration, motion, anatomy,
model), using local figures only.

#### Scenario: Failure notes
- **WHEN** the test results are written up
- **THEN** `docs/brain_results.md` lists the worst 3 people by anonymized ID with a cause, and no images

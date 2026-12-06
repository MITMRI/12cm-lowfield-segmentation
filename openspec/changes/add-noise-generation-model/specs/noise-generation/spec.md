# Spec Delta

## Purpose

Turns 3 T scans and their labels into low-field-like training pairs for a named scanner, using parameters fitted to
that scanner's real scans, so segmentation models trained on 3 T labels work on real low-field scans.

## ADDED Requirements

### Requirement: Scanner profile format
A scanner profile SHALL be a JSON file with: profile name and version, scanner and sequence, voxel size (mm),
per-tissue noise SD as a fraction of brightness, background noise SD, 2-D noise spectrum, noise distribution family
and its parameters, point-spread function and slice profile, per-tissue contrast ratios to 3 T, and provenance.

#### Scenario: Profile is complete
- **WHEN** a profile is loaded
- **THEN** every listed field is present, units are stated, and loading fails naming any missing field

#### Scenario: Provenance recorded
- **WHEN** a profile is written by fit
- **THEN** it records the datasets, people IDs, split file hash, git commit and date used to fit it

### Requirement: Noise measured from repeat scans
Fit SHALL measure noise from two scans of the same object on the same scanner, registered, as (scan A − scan B)/√2,
inside eroded tissue masks so that edges and misregistration do not count as noise.

#### Scenario: Paired brain scanners
- **WHEN** fit is run on ds006557 training people with scanner C and E scans
- **THEN** noise SD per tissue (white matter, grey matter, CSF) and in background is reported as a fraction of local brightness

#### Scenario: Synthetic check of the scaling
- **WHEN** fit is run on two copies of a uniform image with independent Gaussian noise of SD 0.1
- **THEN** the fitted SD is 0.1 ± 0.005

### Requirement: Noise spectrum and distribution
Fit SHALL estimate the 2-D noise power spectrum (separately along readout and phase-encode directions where known) and
choose the noise distribution (Rician from complex Gaussian, or a heavier-tailed variant) by held-out log-likelihood.

#### Scenario: Smoothed noise
- **WHEN** the noise has a correlation of ~1 pixel
- **THEN** the profile's spectrum reproduces the measured neighbour correlation within 0.05

#### Scenario: Distribution choice
- **WHEN** both distribution families are fitted
- **THEN** the profile records both held-out log-likelihoods and the chosen family

### Requirement: Resolution fitted, not assumed
Fit SHALL estimate an in-plane point-spread function and a through-plane slice profile, from registered 3 T vs
low-field pairs (minimizing their difference after blurring the 3 T) or from a phantom edge when no pairs exist.

#### Scenario: Fitted blur beats nominal voxel size
- **WHEN** the fitted PSF and plain resampling to the nominal voxel size are compared on training pairs
- **THEN** the report shows the mean squared difference to real low field for both, and the fitted PSF is kept only if lower

### Requirement: Contrast fitted per tissue
Fit SHALL estimate the brightness ratio of each tissue at low field to the same tissue at 3 T, from registered pairs
and tissue masks, with a bootstrap 95 % CI over people; without 3 T data, contrast SHALL be marked not fitted.

#### Scenario: Brain contrast
- **WHEN** fit runs on paired brain scans
- **THEN** ratios for CSF, grey matter and white matter are reported with CIs

#### Scenario: No 3 T data
- **WHEN** fit runs only on repeat low-field scans
- **THEN** the contrast fields are null with status `not_fitted`, and apply refuses to run the contrast stage with that profile

### Requirement: Parameter uncertainty
Fit SHALL report a bootstrap 95 % CI over people for every fitted scalar parameter, and SHALL warn when a CI is wider
than ±25 % of the value.

#### Scenario: Wide CI
- **WHEN** the CSF noise fraction CI is wider than ±25 %
- **THEN** a warning names the parameter and the number of people used

### Requirement: Profiles never use test people
Fit SHALL refuse any input scan belonging to a person in a frozen test split.

#### Scenario: Test person passed to fit
- **WHEN** fit is given a scan from ds006557 person 19–23
- **THEN** it stops with an error naming the person and writes no profile

### Requirement: Input checks
Apply and fit SHALL reject inputs whose image and label map differ in shape or affine, whose label map has
non-integer values, or whose image has NaN or negative values.

#### Scenario: Mismatched label map
- **WHEN** a label map's affine differs from its image by more than 1e-3 mm
- **THEN** apply stops with an error naming both files

### Requirement: Generate a low-field-like pair
Given a 3 T image, its label map and a profile, apply SHALL run, in order: contrast mapping, point-spread blur and
slice profile, resampling to the profile's grid, and complex noise with the profile's spectrum and brightness-scaled
SD, returning the magnitude image and the resampled label map.

#### Scenario: Output geometry
- **WHEN** a 1 mm isotropic 3 T brain and its labels are generated with the 64 mT T2 profile
- **THEN** both outputs have 1.5 × 1.5 × 5 mm voxels, cover the same field of view, and share one affine

#### Scenario: Labels stay categorical
- **WHEN** a label map is resampled to the profile grid
- **THEN** every output value exists in the input label map

#### Scenario: Small structures survive resampling
- **WHEN** a label map is resampled from 1 mm to 5 mm slices
- **THEN** each class's volume changes by less than 10 %, or the change is reported as a warning for that class

#### Scenario: No negative intensities
- **WHEN** any image is generated
- **THEN** every voxel is ≥ 0, including dark regions such as cortical bone and air

### Requirement: Noise level follows brightness
The added noise SD SHALL equal the profile's per-tissue fraction times the local brightness inside tissues, and the
profile's background SD outside them.

#### Scenario: Measured on output
- **WHEN** 50 generated scans of one 3 T image are compared voxel-wise
- **THEN** the per-tissue noise fraction measured on them is within 5 % of the profile value

### Requirement: Reproducible generation
Generation SHALL be deterministic given the same input, profile, stage switches and random seed.

#### Scenario: Same seed twice
- **WHEN** the same image is generated twice with seed 7
- **THEN** the outputs are bit-identical

### Requirement: Stage switches and baselines
Apply SHALL let contrast, blur/resample and noise be enabled independently, and SHALL offer two baselines: plain
Gaussian noise at a given SD (magnitude domain) and histogram matching to a reference low-field scan.

#### Scenario: Noise only
- **WHEN** contrast and blur are disabled and noise is enabled
- **THEN** the output is on the input grid and differs from the input only by the noise

#### Scenario: Gaussian baseline
- **WHEN** the Gaussian baseline with SD σ is chosen
- **THEN** the output equals the input plus independent zero-mean Gaussian noise of SD σ, clipped at 0

### Requirement: Training-time augmentation
The system SHALL provide an nnU-Net-compatible augmentation that draws fresh noise per sample and jitters parameters
uniformly within configured ranges (default noise ±20 %, blur ±25 %, contrast ±10 %), applied with a configurable
probability (default 1.0).

#### Scenario: Fresh draw per sample
- **WHEN** the same training image is drawn twice in one epoch
- **THEN** the two augmented images differ

#### Scenario: Jitter range respected
- **WHEN** 1000 augmentations are drawn with the default ranges
- **THEN** every sampled noise scale lies within 0.8–1.2 × the profile value

### Requirement: Fast enough for training
Applying the full model to one 3-D volume of up to 256³ voxels SHALL take under 1 s on one CPU core.

#### Scenario: Timing
- **WHEN** the timing benchmark runs 20 volumes
- **THEN** the median time per volume is reported and is below 1 s

### Requirement: Numeric fit check
Check SHALL compare generated scans with real held-out scans of the same people, reporting per tissue: noise SD,
radially averaged noise spectrum, neighbour correlation, contrast ratios and edge sharpness; a profile passes when
every value is within 10 % of real.

#### Scenario: Brain profile check
- **WHEN** the 64 mT profile is checked with person-level cross-validation on the training split
- **THEN** a table of generated vs real per tissue and quantity is written with pass or fail per row

#### Scenario: Failing profile
- **WHEN** any value differs from real by more than 10 %
- **THEN** check exits non-zero and names the tissue and quantity

### Requirement: Generated data stays out of the repo
Apply, augment and check SHALL write images only under the data root from the local path config, and SHALL write
only numeric tables to the repo.

#### Scenario: Output path inside the repo
- **WHEN** apply is given an output path inside the repository
- **THEN** it refuses and names the configured data root

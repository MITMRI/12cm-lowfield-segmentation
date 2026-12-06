# Spec Delta

## Purpose

Turns 3 T scans and their labels into low-field-like training pairs for a named scanner, using parameters fitted to
that scanner's real scans, so segmentation models trained on 3 T labels work on real low-field scans.

## ADDED Requirements

### Requirement: Scanner profile fitting
The system SHALL fit a scanner profile from real low-field scans and tissue masks, and save it as one JSON file
holding: noise SD as a fraction of local brightness per tissue, the 2-D noise power spectrum, the noise distribution
family, voxel size, a point-spread function, and per-tissue brightness ratios to 3 T.

#### Scenario: Fit from paired brain scans
- **WHEN** fit is run on ds006557 people 1–18 (64 mT scanners C and E, 3 T, SynthSeg tissue masks)
- **THEN** a profile JSON is written with all listed fields filled for white matter, grey matter and CSF
- **AND** the noise SD comes from the registered C − E difference divided by √2

#### Scenario: Fit from repeat scans without pairs
- **WHEN** fit is run on two back-to-back scans of the same object on one scanner and no 3 T scan is given
- **THEN** noise and resolution fields are filled and contrast ratios are marked as not fitted

### Requirement: Profiles never use test people
The fitting step SHALL refuse input that includes any person from a frozen test split.

#### Scenario: Test person passed to fit
- **WHEN** fit is given a scan from ds006557 person 19–23
- **THEN** it stops with an error naming the person and writes no profile

### Requirement: Generate a low-field-like pair
Given a 3 T image, its label map and a profile, the system SHALL return an image and label map on the profile's voxel
grid, after (in order) contrast mapping, point-spread blur and resampling, and complex noise with the profile's
spectrum and brightness-scaled SD, ending in a magnitude image.

#### Scenario: Output geometry
- **WHEN** a 1 mm isotropic 3 T brain and its labels are generated with the 64 mT T2 profile
- **THEN** both outputs have the profile's 1.5 × 1.5 × 5 mm voxels and share one affine

#### Scenario: Labels stay categorical
- **WHEN** a label map is resampled to the profile grid
- **THEN** every output label value exists in the input label map (nearest-neighbour or majority resampling)

#### Scenario: No negative intensities
- **WHEN** any image is generated
- **THEN** every output voxel is ≥ 0, including in dark regions such as cortical bone and air

### Requirement: Reproducible generation
Generation SHALL be deterministic given the same input, profile and random seed.

#### Scenario: Same seed twice
- **WHEN** the same image is generated twice with seed 7
- **THEN** the two outputs are bit-identical

### Requirement: Stage switches for ablations
The system SHALL let each stage (contrast mapping, blur and resample, noise) be enabled or disabled independently, and
SHALL support plain Gaussian noise at a given SD as a baseline.

#### Scenario: Noise only
- **WHEN** contrast and blur are disabled and noise is enabled
- **THEN** the output is on the input grid and differs from the input only by the noise draw

### Requirement: Training-time augmentation
The system SHALL provide an augmentation for the segmentation training loop that draws fresh noise per sample and
jitters profile parameters within configured ranges (default: noise ±20 %, blur ±25 %, contrast ±10 %).

#### Scenario: Fresh draw per sample
- **WHEN** the same training image is drawn twice in one epoch
- **THEN** the two augmented images differ

#### Scenario: Jitter range respected
- **WHEN** 1000 augmentations are drawn with the default ranges
- **THEN** every sampled noise scale lies within 0.8–1.2 × the profile value

### Requirement: Numeric fit check
The system SHALL compare generated scans with held-out real scans of the same people and report per-tissue noise SD,
radially averaged noise spectrum and tissue brightness ratios; a profile passes when each is within 10 % of real.

#### Scenario: Brain profile check
- **WHEN** the 64 mT profile is checked on held-out paired people
- **THEN** a table of generated vs real values per tissue is written, with pass or fail per row

#### Scenario: Failing profile is flagged
- **WHEN** any per-tissue value differs from real by more than 10 %
- **THEN** the check exits non-zero and names the failing tissue and quantity

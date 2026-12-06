# Tasks

## 1. Setup

- [ ] 1.1 Add local, git-ignored `config/paths.yaml` (dataset roots) with a committed example file; verify `git check-ignore config/paths.yaml` passes
- [ ] 1.2 Freeze the ds006557 split (people 1–18 train/validate, 19–23 test) in `splits/ds006557.json`; verify the file lists 23 people, no overlap

## 2. Measurement (fit)

- [ ] 2.1 Register each paired person's scanner C, E and 3 T scans; verify by checking a local overlay figure for 3 people
- [ ] 2.2 Fit per-tissue noise SD / brightness, 2-D noise spectrum and distribution from C − E; verify WM/GM values land near the earlier 13–16 % and a unit test checks the √2 scaling on synthetic noise
- [ ] 2.3 Fit the point-spread function and slice profile from 3 T vs 64 mT pairs; verify residual drops vs no blur
- [ ] 2.4 Fit per-tissue contrast ratios; verify CSF/WM ratio is reported for every training person
- [ ] 2.5 Write `scanner_profiles/hyperfine_swoop_64mT_T2.json`; verify the test-person guard with a unit test that passes person 19 and expects an error

## 3. Generation (apply)

- [ ] 3.1 Implement contrast → blur/resample → complex noise → magnitude in `noise_model.py`; verify geometry, label-value and non-negativity unit tests pass
- [ ] 3.2 Add stage switches and a Gaussian baseline; verify a unit test where noise-only output keeps the input grid
- [ ] 3.3 Add seeding; verify a bit-identical test for repeated seeds
- [ ] 3.4 Add the training augmentation with jitter ranges; verify the 1000-draw jitter test and a timing test (< 1 s per volume)
- [ ] 3.5 Document `fit` / `apply` / augmentation usage in `docs/noise_model.md`; verify the documented command runs on one training person

## 4. Numeric check

- [ ] 4.1 Implement the generated-vs-real table (noise SD, spectrum, contrast per tissue) with the 10 % pass rule; verify it exits non-zero on a deliberately wrong profile
- [ ] 4.2 Run the check for the 64 mT profile on held-out training-split people (not the test people); record the table locally

## 5. Hand profiles

- [ ] 5.1 [external] Get repeat phantom and hand scans from the hardware team (12 cm scanner)
- [ ] 5.2 [external] Request the Leiden 46 mT hand scans and the 0.2 T Esaote database
- [ ] 5.3 Fit stand-in profiles from whichever hand data arrives first; verify the profile JSON validates and the numeric check runs

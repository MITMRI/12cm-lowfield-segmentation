# Tasks

## 1. Package and profile format

- [x] 1.1 Create the `noise_model/` package and CLI skeleton (`fit`, `apply`, `check`, `describe`); verify `noise_model --help` lists all four
- [x] 1.2 Define the profile JSON schema with units and provenance; verify loading a profile with a missing field fails naming it
- [x] 1.3 Add input checks (shape/affine match, integer labels, no NaN/negative); verify unit tests for each rejection

## 2. Fit: brain 64 mT profile

- [x] 2.1 Register C, E and 3 T per training person with the quality gate; verify the gate log and local overlay figures for 3 people
- [x] 2.2 Fit per-tissue and background noise fractions from (C − E)/√2; verify the synthetic SD-0.1 test and that WM/GM land near 13–16 %
- [x] 2.3 Fit the 2-D noise spectrum and choose the distribution by held-out log-likelihood; verify neighbour correlation reproduced within 0.05
- [x] 2.4 Fit PSF and slice profile; verify fitted blur gives lower squared difference than nominal resampling
- [x] 2.5 Fit per-tissue contrast ratios with bootstrap CIs; verify CSF/GM/WM ratios and CIs in the fit report
- [x] 2.6 Add the test-person guard and CI-width warnings; verify unit tests (person 19 rejected; wide-CI warning raised)
- [x] 2.7 Write `scanner_profiles/hyperfine_swoop_64mT_T2.json`; verify it loads and its provenance lists only training people

## 3. Apply and augmentation

- [x] 3.1 Implement contrast → blur → resample → complex noise → magnitude; verify geometry, categorical-label, small-structure and non-negativity tests
- [x] 3.2 Verify noise follows brightness: 50 draws, per-tissue fraction within 5 % of the profile
- [x] 3.3 Add stage switches, Gaussian and histogram-matching baselines; verify noise-only and Gaussian baseline unit tests
- [x] 3.4 Add seeding; verify the bit-identical repeat test
- [x] 3.5 Implement the nnU-Net augmentation with jitter and probability; verify the 1000-draw jitter test and the fresh-draw test
- [x] 3.6 Benchmark speed; verify median < 1 s per 256³ volume on one core (as built: 0.73 s on a mostly empty volume, 1.05 s worst case with no empty space; 0.32 s per training draw; see docs/noise_model.md)
- [x] 3.7 Add the output-path guard; verify apply refuses a path inside the repo

## 4. Numeric check

- [x] 4.1 Implement the generated-vs-real table (noise SD, spectrum, neighbour correlation, contrast, edge sharpness) with the 10 % rule; verify non-zero exit on a deliberately wrong profile
- [x] 4.2 Run the check on the 64 mT profile with person-level cross-validation on the training split; verify every row passes or the failures are logged in `docs/noise_model.md`

## 5. Hand profiles

- [ ] 5.1 [external] Get repeat phantom scans and back-to-back hand scans from the 12 cm scanner, plus its protocol (voxel size, TE/TR, readout direction)
- [ ] 5.2 [external] Obtain Leiden 46 mT hand scans and the 0.2 T Esaote database (registered in `data/registry.yaml`)
- [x] 5.3 Fit the phantom-edge PSF and repeat-scan noise path; verify on a synthetic blurred edge with known σ
- [ ] 5.4 Fit stand-in profiles `lumc_46mT_hand_T1` and `esaote_0p2T_T1`; verify they load and pass the parts of the check that apply
- [ ] 5.5 Fit `mit_12cm_v1` when our scans arrive and compare with `sim6480`'s simulated noise and blur; verify the comparison table

## 6. Documentation

- [x] 6.1 Write `docs/noise_model.md` (model, parameters, fitting, CLI, how to add a scanner); verify the documented commands run on one training person

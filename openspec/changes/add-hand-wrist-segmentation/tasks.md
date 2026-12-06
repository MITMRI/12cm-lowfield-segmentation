# Tasks

## 1. Specs and data access

- [ ] 1.1 [external] Get scanner specs from the hardware team (field, resolution, slice thickness, sequences, FOV, image vs k-space); verify the specs table in `docs/scanner_specs.md` is filled
- [ ] 1.2 [external] Request the 0.2 T Esaote database, Leiden 46 mT hand scans and PIANO; verify requests and licence terms are logged in `docs/data_access.md`
- [ ] 1.3 [external] Start the IRB and scanner-time request for paired 3 T / 12 cm hand scans; verify submission date is logged
- [ ] 1.4 Inventory whatever arrives (counts, field, sequence, resolution, labels); verify the local inventory table

## 2. Assisted labeling

- [ ] 2.1 Write the labeling protocol (bones, joint partial volume, fluid vs synovium) in `docs/labeling_protocol.md`; verify it is versioned
- [ ] 2.2 Draft masks with TotalSegmentator MRI / MedSAM2; verify every volume has a draft and a prompt record
- [ ] 2.3 Implement the quality flags; verify unit tests for each flag rule on synthetic masks
- [ ] 2.4 Two people correct 10 volumes; verify inter-rater and draft-vs-corrected Dice per bone are reported
- [ ] 2.5 Apply the accept/correct rule and write provenance sidecars; verify every mask has a sidecar

## 3. Segmentation (needs add-noise-generation-model hand profile)

- [ ] 3.1 Zero-shot MedSAM2 / TotalSegmentator on low-field validation scans; verify Dice table
- [ ] 3.2 nnU-Net on 3 T as is; verify validation Dice per site
- [ ] 3.3 nnU-Net with the noise-model augmentation and the ablation setups (resample only, + noise, full model, sim6480 physics, domain randomization), 3 seeds; verify the comparison table with CIs
- [ ] 3.4 Add the fluid/synovitis class if fluid-sensitive scans exist; verify fluid volume error table
- [ ] 3.5 Document results in `docs/hand_results.md`; verify numbers match the tables

## 4. Final test

- [ ] 4.1 One-time evaluation on low-field test scans per site; verify bone Dice ≥ 0.85, HD95, fluid volume and paired-test results are reported

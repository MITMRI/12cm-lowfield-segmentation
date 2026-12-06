# Tasks

## 1. Specs and data access

- [ ] 1.1 [external] Get scanner specs from the hardware team (field, voxel size, slice thickness, sequences, FOV, coil, image vs k-space); verify `docs/scanner_specs.md` has every field
- [ ] 1.2 [external] Request sources 2 (0.2 T Esaote), 3 (Leiden 46 mT), 4 (PIANO) and 5 (wrist study authors); verify each request and its terms in `data/registry.yaml`
- [ ] 1.3 [external] Submit the IRB and scanner-time request for paired 3 T / 12 cm hand scans; verify the submission is logged
- [ ] 1.4 Inventory the team's existing wrist data and whatever arrives; verify `docs/data_inventory.md` rows
- [ ] 1.5 Freeze per-site splits as data arrives (before any training); verify split hashes

## 2. Assisted labeling

- [ ] 2.1 Write labeling protocol v1 in `docs/labeling_protocol.md`; verify a version number and an example per class
- [ ] 2.2 Draft masks with TotalSegmentator MRI / MedSAM2 from manual prompts (first ~10 volumes); verify each has a draft and prompt record
- [ ] 2.3 Add atlas-placed prompts; verify on 3 manually prompted volumes that atlas drafts are within 0.05 Dice of manual-prompt drafts
- [ ] 2.4 Implement the quality flags; verify unit tests per rule on synthetic masks
- [ ] 2.5 Two people correct 10 volumes (2 from scratch); verify the agreement table (inter-rater, draft-vs-corrected, HD95)
- [ ] 2.6 Apply the accept-or-correct rule; verify the decision log and correction queue
- [ ] 2.7 Implement provenance sidecars and the Slicer / ITK-SNAP round-trip; verify the missing-field and voxel-identical tests

## 3. Segmentation (needs a hand profile from add-noise-generation-model)

- [ ] 3.1 Add the segmenter's input and profile checks, volume JSON and field-of-view handling; verify unit tests
- [ ] 3.2 Zero-shot MedSAM2 / TotalSegmentator on low-field validation scans; verify per-site table
- [ ] 3.3 nnU-Net on 3 T as is; verify per-site validation table
- [ ] 3.4 Ablation arms (resample+blur, + noise, full model, sim6480 physics, domain randomization), 3 seeds; verify the arm table and chosen arm
- [ ] 3.5 Apply the class-merging rule; verify merges (if any) are logged with their Dice
- [ ] 3.6 Retrain the chosen arm with the 12 cm profile once it exists; verify a separate row in the results
- [ ] 3.7 Add the fluid/synovitis class if fluid-sensitive scans with expert masks exist; verify the fluid volume table

## 4. One-time test and write-up

- [ ] 4.1 Run the locked test per site; verify lock entries and per-site, per-provenance tables
- [ ] 4.2 Report bone Dice ≥ 0.85 with inter-rater ceiling, fluid ≤ 20 %, Wilcoxon vs 3 T as is, inference ≤ 60 s; verify each target is marked met or not met
- [ ] 4.3 Write `docs/hand_results.md`; verify numbers match run-log CSVs and no images are committed

# Tasks

## 1. Data, decisions and reference labels

- [x] 1.1 Register OASIS, ds006557, LUMC in the data registry and run the inventory; verify `docs/data_inventory.md` rows for all three (done 2026-12-06: full 414-person `neurite_oasis_3d` downloaded with approval, SHA-256 checked, inventoried)
- [x] 1.2 Map FreeSurfer labels to the 5 classes; verify a unit test on a synthetic FreeSurfer label map
- [ ] 1.3 Quick T2-vs-T1 nnU-Net comparison on validation people; record the decision in `docs/decisions.md` (progress: `docs/decisions.md` created, D1 pending; needs torch / nnunetv2 / GPU)
- [ ] 1.4 Transfer 3 T SynthSeg ventricle labels to each paired person's 64 mT scan with the registration gate; verify label values, geometry and the exclusion log (progress: ds006557 done, 22/23 people, both 64 mT scans; LUMC waits on SynthSeg for its 3 T scans)
- [ ] 1.5 Hand-check 5 transferred labels; verify the review log has status, reviewer and Dice for each (progress: figures, `brainseg review` and the review log built and tested; the 5 reviews need a team member)
- [x] 1.6 Add the training leak check against frozen splits; verify a run with a test person aborts

## 2. Baselines

- [x] 2.1 Prepare the OASIS nnU-Net dataset (5 classes); verify nnU-Net's dataset integrity check passes (done 2026-12-06: Dataset501, 414 cases, RAS, `nnUNetv2_extract_fingerprint --verify_dataset_integrity` passes with no errors, nnunetv2 2.8.1)
- [ ] 2.2 Train nnU-Net on OASIS 3 T and report held-out 3 T Dice (ceiling); verify the evaluator table (progress 2026-12-06: OASIS is 1.5 T; 5-fold 3d_fullres submitted on ORCD, see `docs/orcd_training.md`)
- [ ] 2.3 Apply it to real 64 mT validation people (A0); verify per-person Dice / HD95 / volume table with CIs
- [ ] 2.4 SynthSeg zero-shot on 64 mT validation people; verify the same table
- [x] 2.5 Add the segmenter's input orientation and contrast checks and volume JSON; verify the LPS-input and wrong-contrast tests (the nnU-Net predictor itself is untested until nnunetv2 is installed)

## 3. Ablations (needs the 64 mT profile from add-noise-generation-model)

- [ ] 3.1 Hook the noise-model augmentation into nnU-Net training; verify one epoch runs and augmented samples look degraded (local figure)
- [ ] 3.2 Train A1, A2 and stage switches A2a–c, 3 seeds; verify the arm table and stage attribution
- [ ] 3.3 Train A4 (noise 0.5×–2×) and A5 (25/50/100 % data) at reduced epochs; verify sweep curves with CIs (numbers in CSV)
- [ ] 3.4 Train A6 domain randomization; verify its row in the arm table
- [ ] 3.5 Decide whether A3 is needed (A2 below 0.85 on validation); record in `docs/decisions.md`
- [ ] 3.6 Pick the arm, retrain at full length with 3 seeds; verify checkpoints and validation Dice logged

## 4. Model comparison

- [ ] 4.1 Fine-tune SynthSeg and MedSAM2 on the chosen recipe; verify paired comparison table with Holm-corrected p-values
- [ ] 4.2 Benchmark inference time; verify median ≤ 60 s per scan

## 5. One-time test and write-up

- [ ] 5.1 Run the locked test on ds006557 19–23 and LUMC test people; verify the lock entry and per-site tables
- [ ] 5.2 Report Dice ≥ 0.85, volume ≤ 10 % with Bland–Altman, Wilcoxon vs A0, C-vs-E scan-rescan ≤ 7 %; verify each target is marked met or not met
- [ ] 5.3 Review the worst 3 people and write `docs/brain_results.md`; verify numbers match the run-log CSVs and no images are committed

# Tasks

## 1. Data and labels

- [ ] 1.1 Inventory OASIS, ds006557, LUMC (counts, contrasts, resolutions); verify a local table and sample figures exist (figures stay local)
- [ ] 1.2 Decide T2 vs T1 and the class list; record the decision in `docs/decisions.md`
- [ ] 1.3 Transfer each paired person's 3 T ventricle labels to their 64 mT scan; verify label values and geometry with a script
- [ ] 1.4 Hand-check 5 transferred labels; verify accepted/corrected status and transfer Dice are recorded
- [ ] 1.5 Implement the test-set lock (one logged run); verify a second run is refused in a unit test

## 2. Baselines

- [ ] 2.1 nnU-Net on OASIS 3 T, held-out 3 T Dice; verify the job log and Dice table on ORCD
- [ ] 2.2 Apply it to real 64 mT validation people (A0); verify per-person Dice table
- [ ] 2.3 SynthSeg zero-shot on 64 mT validation people; verify per-person Dice table

## 3. 64 mT-like training (needs add-noise-generation-model)

- [ ] 3.1 Plug the noise-model augmentation into nnU-Net; verify one training epoch runs and augmented samples look degraded (local figure)
- [ ] 3.2 Train arms A1, A2 (3 seeds); verify validation Dice tables
- [ ] 3.3 Train A4 (noise sweep), A5 (data-size sweep), A6 (domain randomization); verify the arm table with CIs
- [ ] 3.4 Compare nnU-Net vs SynthSeg fine-tuned vs MedSAM2 fine-tuned on the chosen arm; verify the table
- [ ] 3.5 Write up arm results and the chosen recipe in `docs/brain_results.md`; verify numbers match the tables

## 4. Final test

- [ ] 4.1 One-time evaluation on ds006557 19–23 and LUMC paired test people; verify the Dice ≥ 0.85, volume ≤ 10 % and A0 Wilcoxon results are reported with CIs

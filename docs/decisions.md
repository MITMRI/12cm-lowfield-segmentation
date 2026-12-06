# Decisions log (brain ventricle segmentation)

One entry per decision: what, why, evidence, date. Pending decisions say what will settle them.

| # | Decision | Status | Evidence / what settles it |
|---|---|---|---|
| D1 | Contrast: T2 at 64 mT (OASIS T1 mapped to 64 mT T2 contrast by the noise model) | **pending** (default T2) | task 1.3: quick nnU-Net on T2 vs T1 on validation people. Needs torch / nnunetv2 / GPU. |
| D2 | Classes: left lateral, right lateral, third, fourth; choroid plexus excluded | decided 2026-12-06 | design decision 3; left/right merged only if validation shows swaps |
| D3 | Reference labels: SynthSeg on 3 T, rigid registration (noise model's), majority vote; gate = route consistency ≤ 2 mm, brain in head ≥ 98 %, 64 mT head Dice ≥ 0.9 | decided 2026-12-06 | the planned brain-mask Dice gate rejected aligned people (64 mT masks blurred by 5 mm slices); affine diverged. 22/23 ds006557 people pass. |
| D4 | Volume reference = 3 T volume; Dice reference = majority-vote label | decided 2026-12-06 | majority vote shrinks ventricles 5.5–27 % (median 15 %) on ds006557. **Open:** how training labels on the 64 mT grid avoid the same shrinkage (fraction threshold < 0.5 vs soft labels); settle with the first baseline. |
| D5 | Training images keep the skull (`orig`, not skull-stripped `norm`) | decided 2026-12-06 | real 64 mT scans have skull; the noise model's "other head tissue" class needs it |
| D6 | OASIS-1 is 1.5 T, not 3 T | noted 2026-12-06 | registry; plan and design corrected. Does not change the method (high-field training labels). |

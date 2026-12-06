# 12cm lowfield segmentation
**Goal**: given a low-field image output from our 12cm MRI, we want to accurately segment anatomical regions of interest for disease and injury diagnosis.

[**Design review slides**](https://docs.google.com/presentation/d/1GBkcvaVXeecKPSQ7g8wzUNeus41meVM2ghSq1yVrnqc/edit?slide=id.h465e34ad93a3c8d9_0_0#slide=id.h465e34ad93a3c8d9_0_0)

## Specs and plans

Build in this order (each row depends on the ones above it). **Spec** = what it must do, with pass/fail targets and
test scenarios; **proposal** = why and scope; **design** = how, decisions and risks; **tasks** = the checklist.
Written with [OpenSpec](https://github.com/Fission-AI/OpenSpec); project-wide rules (data, splits, statistics) are in
[openspec/config.yaml](openspec/config.yaml). Tasks marked `[external]` need people outside the team.

| # | Piece | Spec | Proposal | Design | Tasks | Background | Key targets |
|---|---|---|---|---|---|---|---|
| 1 | **Data handling + evaluation** (built: [setup](docs/setup.md), [evaluation](docs/evaluation.md), [data inventory](docs/data_inventory.md)) | [data management](openspec/changes/add-data-and-evaluation/specs/data-management/spec.md)<br>[segmentation evaluation](openspec/changes/add-data-and-evaluation/specs/segmentation-evaluation/spec.md) | [proposal](openspec/changes/add-data-and-evaluation/proposal.md) | [design](openspec/changes/add-data-and-evaluation/design.md) | [tasks](openspec/changes/add-data-and-evaluation/tasks.md) | — | data never in the repo; frozen person-level splits; test sets used once; bootstrap CIs, paired Wilcoxon, ≥ 3 seeds |
| 2 | **Noise generation model (3 T → low field)** (brain 64 mT profile built: [model](docs/noise_model.md), [check](docs/noise_model_check.md), [profile](scanner_profiles/hyperfine_swoop_64mT_T2.json); hand profiles wait on data) | [noise generation](openspec/changes/add-noise-generation-model/specs/noise-generation/spec.md) | [proposal](openspec/changes/add-noise-generation-model/proposal.md) | [design](openspec/changes/add-noise-generation-model/design.md) | [tasks](openspec/changes/add-noise-generation-model/tasks.md) | — | generated noise / spectrum / contrast within 10 % of real; < 1 s per volume; never fitted on test people |
| 3 | **Brain ventricle segmentation (64 mT)** (in progress: [usage](docs/brain_segmentation.md), [decisions](docs/decisions.md); reference labels built; [ORCD training](docs/orcd_training.md) submitted) | [brain ventricle segmentation](openspec/changes/add-brain-ventricle-segmentation/specs/brain-ventricle-segmentation/spec.md) | [proposal](openspec/changes/add-brain-ventricle-segmentation/proposal.md) | [design](openspec/changes/add-brain-ventricle-segmentation/design.md) | [tasks](openspec/changes/add-brain-ventricle-segmentation/tasks.md) | [brain plan](docs/brain_segmentation_plan.md) | Dice ≥ 0.85; volume error ≤ 10 %; beats 3 T-only (p < 0.05); scan-rescan ≤ 7 % |
| 4 | **Hand / wrist segmentation (12 cm scanner)** | [hand/wrist segmentation](openspec/changes/add-hand-wrist-segmentation/specs/hand-wrist-segmentation/spec.md)<br>[assisted labeling](openspec/changes/add-hand-wrist-segmentation/specs/assisted-labeling/spec.md) | [proposal](openspec/changes/add-hand-wrist-segmentation/proposal.md) | [design](openspec/changes/add-hand-wrist-segmentation/design.md) | [tasks](openspec/changes/add-hand-wrist-segmentation/tasks.md) | [hand plan](docs/hand_segmentation_plan.md) | bone Dice ≥ 0.85; fluid volume error ≤ 20 %; beats 3 T as is (p < 0.05); AI drafts within 0.03 of inter-rater Dice |

When a piece is built and archived (`/openspec-archive-change`), its spec moves to `openspec/specs/<name>/spec.md`;
update the links then.

# 12cm lowfield segmentation
**Goal**: given a low-field image output from our 12cm MRI, we want to accurately segment anatomical regions of interest for disease and injury diagnosis.

[**Design review slides**](https://docs.google.com/presentation/d/1GBkcvaVXeecKPSQ7g8wzUNeus41meVM2ghSq1yVrnqc/edit?slide=id.h465e34ad93a3c8d9_0_0#slide=id.h465e34ad93a3c8d9_0_0)

## Specs (start here)

What we're building, with the acceptance criteria each piece has to meet. Written with
[OpenSpec](https://github.com/Fission-AI/OpenSpec); every requirement has a measurable target and test scenarios.

| Spec | What it covers | Key targets |
|---|---|---|
| [**Noise generation model**](openspec/changes/add-noise-generation-model/specs/noise-generation/spec.md) | Turn 3 T scans + labels into low-field-like training data for a given scanner (fit from real scans, then apply) | generated noise / spectrum / contrast within 10 % of real; never uses test people |
| [**Brain ventricle segmentation**](openspec/changes/add-brain-ventricle-segmentation/specs/brain-ventricle-segmentation/spec.md) | Ventricles on real 64 mT scans (the method testbed: paired 64 mT / 3 T data exists) | Dice ≥ 0.85, volume error ≤ 10 %, beats 3 T-only training (p < 0.05) |
| [**Hand / wrist segmentation**](openspec/changes/add-hand-wrist-segmentation/specs/hand-wrist-segmentation/spec.md) | Bones (then joint fluid) on the 12 cm scanner and low-field stand-ins | bone Dice ≥ 0.85, fluid volume error ≤ 20 % |
| [**Assisted labeling**](openspec/changes/add-hand-wrist-segmentation/specs/assisted-labeling/spec.md) | Making 3 T hand/wrist training masks with AI drafts + human correction | drafts used only if within 0.03 Dice of inter-rater agreement |

Order: the noise generation model comes first; both segmentation pieces depend on it.

### Full plan for each piece

| Piece | Why + scope | How (decisions, risks) | Tasks (checklist) |
|---|---|---|---|
| Noise generation model | [proposal](openspec/changes/add-noise-generation-model/proposal.md) | [design](openspec/changes/add-noise-generation-model/design.md) | [tasks](openspec/changes/add-noise-generation-model/tasks.md) |
| Brain ventricle segmentation | [proposal](openspec/changes/add-brain-ventricle-segmentation/proposal.md) | [design](openspec/changes/add-brain-ventricle-segmentation/design.md) | [tasks](openspec/changes/add-brain-ventricle-segmentation/tasks.md) |
| Hand / wrist segmentation | [proposal](openspec/changes/add-hand-wrist-segmentation/proposal.md) | [design](openspec/changes/add-hand-wrist-segmentation/design.md) | [tasks](openspec/changes/add-hand-wrist-segmentation/tasks.md) |

Tasks marked `[external]` need people outside the team (data access, IRB, scanner time, hardware specs).

### Background notes

- [Brain segmentation plan](docs/brain_segmentation_plan.md): datasets, what 64 mT looks like vs 3 T, timeline
- [Hand / wrist segmentation plan](docs/hand_segmentation_plan.md): where hand data can come from, clinical targets, timeline
- [Project context and rules](openspec/config.yaml): data rules (data stays out of the repo, no images of people), split and statistics rules

### Where specs live

Specs for work in progress sit in `openspec/changes/<change>/specs/`. When a change is built and archived
(`/openspec-archive-change`), its spec moves to `openspec/specs/<capability>/spec.md` and the links above should be
updated to point there. To read them from the terminal: `openspec list`, `openspec show <change>`.

# Tasks

## 1. Data management

- [ ] 1.1 Add `config/paths.example.yaml`, git-ignore `config/paths.yaml`, and a loader that errors on a missing file; verify with a unit test and `git check-ignore`
- [ ] 1.2 Write `data/registry.yaml` entries for neurite-OASIS, ds006557, LUMC, M4Raw, OSI² ONE (and placeholders with status `requested`/`todo` for hand sources); verify the registry check passes
- [ ] 1.3 Implement the registry check (required fields, `approved_by` for `have`); verify unit tests for a complete and an incomplete entry
- [ ] 1.4 Write `splits/ds006557.json` (1–18 / 19–23) and LUMC splits, with hashes in `splits/HASHES`; verify the split check catches a duplicated person and a changed file
- [ ] 1.5 Implement the sidecar allowlist reader; verify a unit test on a synthetic sidecar with fake identifier fields returns only allowlisted keys
- [ ] 1.6 Add the pre-commit guard and the matching GitHub Actions check; verify staging a dummy `.nii.gz` and a dummy `.png` is blocked and an allowlisted diagram is not
- [ ] 1.7 Generate `docs/data_inventory.md`; verify it has one row per registered dataset and no images
- [ ] 1.8 Document setup in `docs/setup.md` (config, registry, splits, hooks); verify a fresh clone follows it to a passing check

## 2. Segmentation evaluation

- [ ] 2.1 Implement Dice, HD95, volumes and empty-structure rules; verify unit tests on synthetic spheres with known overlap and distances
- [ ] 2.2 Implement bootstrap CIs, paired Wilcoxon and Holm correction; verify against scipy on fixed inputs and a seeded bootstrap reproducibility test
- [ ] 2.3 Implement seed averaging and the preliminary flag for < 3 seeds; verify unit test
- [ ] 2.4 Implement per-site and pooled reporting (CSV + Markdown); verify a two-site synthetic example
- [ ] 2.5 Implement the run log and test-set lock; verify a second test evaluation is refused and the log entry has all fields
- [ ] 2.6 Document the evaluator CLI in `docs/evaluation.md`; verify the documented command runs on the synthetic example

# Design: data handling and segmentation evaluation

## Context

See proposal.md. Earlier work (in `image-reconstruction`) kept data outside the repo and results in a git-ignored
`results/`, but splits, statistics and test-set use were set per script. Data in play: neurite-OASIS, ds006557,
LUMC 64 mT (paired and unpaired), M4Raw, OSI² ONE, and hand sources still to be obtained.

## Goals / Non-Goals

**Goals:** one config, one registry, one evaluator, one run log; guards that fail loudly.

**Non-Goals:** a database or web dashboard; data versioning tools (DVC etc.) — the registry and hashes are enough at
this size.

## Decisions

1. **Layout** (as built)
   ```
   config/paths.example.yaml   # committed; config/paths.yaml is git-ignored
   config/labels/*.yaml        # label values and groups per task (e.g. brain_ventricles.yaml)
   data/registry.yaml          # committed; metadata only
   splits/<dataset>.json       # committed; people only; sha256 in splits/HASHES
   lfseg/config.py registry.py splits.py sidecar.py guard.py inventory.py cli.py
   lfseg/evaluation/metrics.py # Dice, HD95, volumes
   lfseg/evaluation/stats.py   # bootstrap, Wilcoxon, Holm, seed averaging
   lfseg/evaluation/report.py  # CSV + Markdown summaries and comparisons
   lfseg/evaluation/runlog.py  # runs/log.jsonl and runs/test_locks.json
   runs/<run_id>/metrics.csv   # committed; numbers only
   ```
   Model checkpoints, generated images and figures go under `data_root` from `config/paths.yaml`.
2. **HD95 via surface distances** (scipy Euclidean distance transforms with voxel spacing, in mm; max of the two
   directed 95th percentiles, as MONAI). Alternatives: SimpleITK or MedPy; scipy is already a dependency.
3. **Bootstrap over people, not voxels or slices,** because people are the independent unit; 10 000 resamples,
   percentile intervals.
4. **Wilcoxon + Holm** for paired arms: non-parametric, robust with 5–20 people. Alternative: paired t-test;
   reported alongside only if residuals look normal.
5. **Pre-commit guard** as a local `pre-commit` hook plus a CI check on GitHub, so a missing local hook is still
   caught on push.
6. **Sidecar allowlist reader** returns a new dict built from allowlisted keys only; it never logs the raw file.

## Risks / Trade-offs

- [Test lock is bypassable by a determined person] → it is a guard against accidents, backed by the run log being
  committed; reviewers check lock commits.
- [Small test sets (5 people in ds006557)] → CIs are wide by design; second sites and per-person tables are required.
- [Guard blocks a legitimate diagram] → allowlist file, reviewed in PRs.
- [Sidecars can be wrong] → ds006557's 64 mT sidecars say 0.006 T; the registry value wins and the inventory shows
  sidecar values only as a cross-check.

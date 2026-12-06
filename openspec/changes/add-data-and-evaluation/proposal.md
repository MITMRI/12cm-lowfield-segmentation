# Proposal: data handling and segmentation evaluation (shared foundations)

## Why

The brain and hand work both read the same kinds of data (public and team scans of people, under licences and
data-use terms) and both have to answer the same question the same way: does this training recipe segment real
low-field scans better? If each piece invents its own paths, splits and statistics, results can't be compared and
it is easy to leak test people into training or commit an image of a person. This change fixes those rules once,
before any model is trained.

## What Changes

- **Data management:** a local, git-ignored path config; a dataset registry (source, licence, counts, field,
  sequence, resolution, labels, access status); frozen person-level split files; guards that keep scans, images of
  people and vendor identifier fields out of the repo; a data inventory report.
- **Segmentation evaluation:** one evaluation tool used by every experiment: Dice, 95 % Hausdorff distance and volume
  error per class and per person; bootstrap 95 % CIs over people; paired Wilcoxon between setups; ≥ 3 seeds;
  per-site reporting; a one-time lock on test sets; a run log tying every number to its code, data and profile
  versions.

## Capabilities

### New Capabilities
- `data-management`: where data lives, how datasets are registered, how splits are frozen, and what must never enter
  the repo.
- `segmentation-evaluation`: how a segmentation is scored, compared and reported, and how test sets are protected.

### Modified Capabilities
(none)

## Real low-field data used

None directly; this is the frame the other changes are tested in. Its own checks run on synthetic label maps and on
ds006557 metadata (file lists, not images).

## Out of scope

- Any model, any noise model, any figure of a person.
- Hosting data anywhere other than the team's own machines / ORCD.

## Success criteria

- `git status` can never show a scan or figure of a person (pre-commit guard blocks it).
- Every reported result in the repo can be traced to a run log entry.

## Dependencies and order

First change to implement; `add-noise-generation-model`, `add-brain-ventricle-segmentation` and
`add-hand-wrist-segmentation` all use it.

## Impact

- New: `config/paths.example.yaml`, `data/registry.yaml`, `splits/*.json`, `evaluation/` module, a pre-commit hook,
  `runs/` log (metrics only, git-tracked; no images).
- Dependencies: numpy, scipy, nibabel, SimpleITK (surface distances), pyyaml, pre-commit.

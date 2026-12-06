# Setup

Everything here is metadata and code; datasets stay outside the repo.

## 1. Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## 2. Dataset paths (local, never committed)

```bash
cp config/paths.example.yaml config/paths.yaml
```

Edit `config/paths.yaml`: set `data_root` (where generated images, checkpoints and figures go; must be outside the
repo) and one path per dataset key. Keys are the ones in `data/registry.yaml`. `config/paths.yaml` is git-ignored.

## 3. Commit guard

```bash
.venv/bin/pre-commit install
```

Blocks committing scans or images (`.nii`, `.nii.gz`, `.dcm`, `.mgz`, `.npz`, `.h5`, `.png`, `.jpg`, `.tif`, `.gif`)
and files over 5 MB. The same check runs on GitHub for every push (`.github/workflows/checks.yml`). A diagram with no
person data can be listed in `.guard-allowlist` (reviewed in its pull request).

## 4. Checks

```bash
.venv/bin/python -m lfseg check        # registry complete, splits unchanged and person-level
.venv/bin/pytest -q                    # unit tests (no data needed)
.venv/bin/python -m lfseg inventory    # needs the datasets: rewrites docs/data_inventory.md
```

## Rules this enforces

| Rule | Where |
|---|---|
| Dataset paths only from `config/paths.yaml` (git-ignored) | `lfseg/config.py` |
| Every dataset registered with source, licence, who approved the download | `data/registry.yaml`, `lfseg/registry.py` |
| Splits list people, are frozen by SHA-256, and no person is in two sets | `splits/`, `lfseg/splits.py` |
| Test people never in a training manifest | `lfseg.splits.assert_no_test_people` |
| Sidecars read for acquisition fields only (never patient identifiers) | `lfseg/sidecar.py` |
| No scans / images of people committed | `lfseg/guard.py`, pre-commit, CI |
| Outputs written only under `data_root` | `lfseg.config.output_path` |

## Adding a dataset

1. Get the team's approval for the download, and record the licence.
2. Add an entry to `data/registry.yaml` (status `have`, `approved_by`, all fields) and a path in your
   `config/paths.yaml`.
3. If it will be used for testing, freeze a person-level split in `splits/<key>.json` before any training, and add
   its hash: `shasum -a 256 splits/<key>.json >> splits/HASHES` (edit the line to `hash  <key>.json`).
4. `python -m lfseg check` and `python -m lfseg inventory`.

## Changing a frozen split

Only in a commit whose message says why; update its line in `splits/HASHES` in the same commit.

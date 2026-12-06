# Spec Delta

## Purpose

Keeps every dataset outside the repo, records where each came from and on what terms, freezes person-level splits,
and blocks scans or images of people and vendor identifiers from entering the repo.

## ADDED Requirements

### Requirement: Dataset paths come from a local config
Code SHALL read dataset locations only from `config/paths.yaml`, which is git-ignored; a committed
`config/paths.example.yaml` SHALL list every key with placeholder paths.

#### Scenario: Missing config
- **WHEN** any script runs and `config/paths.yaml` does not exist
- **THEN** it exits non-zero with a message pointing to `config/paths.example.yaml`

#### Scenario: Config is never committed
- **WHEN** `git check-ignore config/paths.yaml` is run
- **THEN** it reports the file as ignored

### Requirement: Dataset registry
Every dataset used SHALL have an entry in `data/registry.yaml` with: name, source URL or contact, licence / data-use
terms, access status, date obtained, number of people and scans, field strength, scanner, sequences, voxel size,
label type and label provenance.

#### Scenario: Unregistered dataset
- **WHEN** a script is pointed at a dataset key that has no registry entry
- **THEN** it exits non-zero naming the missing entry

#### Scenario: Registry completeness check
- **WHEN** the registry check runs
- **THEN** every entry with access status `have` has all fields filled, or the check fails listing the empty fields

### Requirement: New downloads need team approval
A dataset SHALL NOT be marked `have` unless its registry entry records who on the team approved the download and the
licence terms it was obtained under.

#### Scenario: Missing approval
- **WHEN** an entry has status `have` and an empty `approved_by` field
- **THEN** the registry check fails for that entry

### Requirement: Frozen person-level splits
Splits SHALL be stored as JSON files in `splits/`, list people (not scans), and be frozen by a recorded SHA-256 hash;
ds006557 SHALL use people 1–18 for train/validate and 19–23 for test.

#### Scenario: Split changed after freezing
- **WHEN** a split file's contents no longer match its recorded hash
- **THEN** every training and evaluation script refuses to run until the hash is updated in a commit that says why

#### Scenario: Person in two sets
- **WHEN** a split lists the same person in train and test
- **THEN** the split check fails naming the person

#### Scenario: All scans of a person stay together
- **WHEN** a person has several scans (e.g. 64 mT scanners C and E, and 3 T)
- **THEN** all of them are in the same split set

### Requirement: No scans or images of people in the repo
A pre-commit guard SHALL block committing files with medical-image or image extensions (`.nii`, `.nii.gz`, `.dcm`,
`.mgz`, `.npz`, `.h5`, `.png`, `.jpg`, `.tif`, `.gif`) and any file over 5 MB, except paths listed in an allowlist for
diagrams that contain no person data.

#### Scenario: Figure of a scan staged
- **WHEN** `results/sub-01_overlay.png` is staged for commit
- **THEN** the commit is blocked with a message naming the file

#### Scenario: Allowlisted diagram
- **WHEN** `docs/figures/pipeline.png` is on the allowlist and staged
- **THEN** the commit proceeds

### Requirement: Vendor identifier fields are never read
Readers of JSON/DICOM sidecars SHALL load only an allowlist of acquisition fields (e.g. field strength, TE, TR, flip
angle, voxel size, sequence name) and SHALL never load, print or copy patient-identifier fields.

#### Scenario: Sidecar with identifiers
- **WHEN** a LUMC 3 T sidecar containing patient name and ID fields is read
- **THEN** the returned record holds only allowlisted acquisition fields

### Requirement: Data inventory report
The system SHALL produce an inventory table per dataset (people, scans, field, sequences, voxel sizes, label classes,
split assignment) as Markdown that contains no images and no identifiers.

#### Scenario: Inventory generated
- **WHEN** the inventory command runs with all registered datasets present
- **THEN** `docs/data_inventory.md` is written with one row per dataset and per-sequence counts

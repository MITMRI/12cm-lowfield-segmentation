# Brain ventricle segmentation

Code for [`add-brain-ventricle-segmentation`](../openspec/changes/add-brain-ventricle-segmentation/) (spec,
design, tasks); background in the [plan](brain_segmentation_plan.md); decisions in [decisions.md](decisions.md).
Package `brainseg/`; run it as `python -m brainseg ...` or `python brain_segmentation.py ...`.

## Classes

0 background, 1 left lateral, 2 right lateral (both incl. the inferior lateral horn), 3 third, 4 fourth ventricle.
Choroid plexus and sulcal CSF are not ventricle. Mappings: `brainseg.labels.from_freesurfer` (FreeSurfer / SynthSeg
numbers 4, 5, 43, 44, 14, 15) and `from_seg35` (neurite-OASIS seg35 numbers 3, 4, 22, 23, 11, 12).

## Reference labels on real 64 mT (ds006557)

```bash
python -m brainseg reference --dataset ds006557          # all people in the split, 5 workers
python -m brainseg figures --people sub-HYPE05 --scan HFC  # local review figure, under data_root
```

Each person's 3 T SynthSeg ventricles are registered (rigid, the noise model's brain-masked multi-start registration
and gate, transforms shared with the noise model) onto both 64 mT scans (scanner C = `HFC`, scanner E = `HFE`) and
resampled by majority vote. Output under `data_root/brainseg/reference/ds006557/<person>/`: one label map per scan on
that scan's own grid, and `reference.json` with the gate numbers and volumes.

Result (2026-12-06): 22 of 23 people pass the gate; sub-HYPE03 is excluded (routes disagree by 2.17 mm) and logged in
`runs/log.jsonl`. All 5 test people pass; no model has seen them.

**Volumes:** majority vote onto 1.5 × 1.5 × 5 mm shrinks the ventricles by 5.5–27 % (median 15 %); small ventricles
lose most (people with < 15 mL lose 15–27 %, people with > 35 mL lose 6–9 %). Volume-from-fractions matches the 3 T
volume to within 1 %, so this is resampling, not registration. Hence:

- **Volume error is measured against the 3 T volume** (`volume_ml_3T` in `reference.json`), not against the
  reference label's voxel count.
- **Dice is measured against the majority-vote label**, the best label available on the 64 mT grid.
- A model trained on majority-vote labels would learn the same shrinkage. Training labels on the 64 mT grid should
  therefore come from fractions (e.g. threshold below 0.5, or nnU-Net's region / soft-label options) — to be decided
  with the first baseline (see decisions.md, D4).

## Hand check (needs a person)

At least 5 transferred labels must be reviewed before any result is reported (`brainseg.review.require_reviews`).

```bash
python -m brainseg figures --people sub-HYPE01 sub-HYPE05 sub-HYPE09 sub-HYPE12 sub-HYPE16
# look at each figure; if a label needs fixing, correct it in ITK-SNAP / 3D Slicer and save it on the same grid
python -m brainseg review --person sub-HYPE05 --scan HFC --status accepted --reviewer "Name"
python -m brainseg review --person sub-HYPE09 --scan HFC --status corrected --corrected fixed.nii.gz --reviewer "Name"
python -m brainseg reviews          # exit 0 once 5 scans are reviewed
```

The log (`runs/label_review.csv`) holds IDs, status, reviewer and Dice only. Review training people, not test people.

## Training data and leak check

```bash
python -m brainseg prepare-nnunet --out /path/to/nnUNet_raw --dataset-id 501      # full neurite_oasis_3d, 414 people
python -m brainseg check-manifest /path/to/nnUNet_raw/Dataset501_OASISVentricles/manifest.json
nnUNetv2_extract_fingerprint -d 501 --verify_dataset_integrity                     # nnU-Net's own check
```

`prepare-nnunet` writes `orig.nii.gz` (with skull, as the real 64 mT scans have), the 5-class labels, the noise
model's tissue map (`tissueTr/`, for the contrast stage) and a manifest. Everything is reoriented to RAS: OASIS is
stored LIA, the 64 mT scans are RAS, and `segment()` gives the model RAS. `check-manifest` aborts if any person is in
a test set or missing from a frozen split.

The full 414-person set (`neurite_oasis_3d`) came from the Hugging Face mirror (the FTP link in the neurite README is
404); the tar's SHA-256 matches the published one, and only `orig` and `seg35` were kept (2.3 GB).

## Segmenting a scan

```python
from brainseg.segment import segment, nnunet_predictor
lab, summary = segment("sub-X_acq-axi_T2w.nii.gz", nnunet_predictor("model_dir"), "/data_root/pred.nii.gz",
                       "/data_root/pred.json")
```

Any orientation goes in (reoriented to RAS for the model, mapped back to the input's exact grid); the contrast is
checked from the BIDS suffix or the sidecar (FLAIR / T1 refused when the model expects T2); output values are checked
to be 0–4; the JSON lists each ventricle's volume and the total in mL. `nnunet_predictor` (torch and nnunetv2, installed in `.venv`) feeds
the model exactly as nnU-Net's NibabelIO does in training: axes transposed (2, 1, 0), spacing reversed (`to_nnunet`).

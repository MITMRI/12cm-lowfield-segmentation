"""nnU-Net v2 raw dataset from neurite-OASIS (task 2.1).

Writes, outside the repo:
  DatasetXXX_OASISVentricles/imagesTr/OASIS_<id>_0000.nii.gz   orig.nii.gz (FreeSurfer-conformed, skull on: the real
                                                               64 mT scans have skull, so skull-stripped `norm` is not used)
  DatasetXXX_OASISVentricles/labelsTr/OASIS_<id>.nii.gz        seg35 -> 5 ventricle classes
  DatasetXXX_OASISVentricles/tissueTr/OASIS_<id>.nii.gz        noise-model tissue map (CSF / GM / WM / other head tissue)
  DatasetXXX_OASISVentricles/dataset.json, manifest.json       nnU-Net metadata; leak-check manifest

All three are reoriented to RAS (OASIS is stored LIA), the orientation `segment()` gives the model. dataset.json
selects nnU-Net's NibabelIO; `segment.nnunet_predictor` applies NibabelIO's axis convention (`to_nnunet`), so
training and inference see the same axis order.
"""
import json
from pathlib import Path

import numpy as np

from lfseg import LfsegError
from lfseg.config import dataset_path, inside_repo, load_paths
from noise_model import tissues
from noise_model.fit import head_mask

from . import labels as L
from .manifest import check_manifest


def oasis_people(root):
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / "seg35.nii.gz").exists())


def person_id(folder):
    """OASIS_OAS1_0001_MR1 -> OAS1_0001."""
    parts = Path(folder).name.split("_")
    return "_".join(parts[1:3]) if len(parts) >= 3 else Path(folder).name


def prepare_oasis(out, dataset_id=501, source="neurite_oasis_3d", limit=None, cfg=None):
    import nibabel as nib
    out = Path(out).expanduser()
    if inside_repo(out):
        raise LfsegError(f"nnU-Net data must live outside the repo: {out}")
    cfg = cfg or load_paths()
    root = dataset_path(source, cfg)
    folders = oasis_people(root)[:limit] if limit else oasis_people(root)
    if not folders:
        raise LfsegError(f"no OASIS person folders with seg35.nii.gz under {root}")
    ds = out / f"Dataset{dataset_id:03d}_OASISVentricles"
    for sub in ("imagesTr", "labelsTr", "tissueTr"):
        (ds / sub).mkdir(parents=True, exist_ok=True)
    ids = []
    for f in folders:
        pid = person_id(f)
        img = nib.load(str(f / "orig.nii.gz"))
        seg = nib.load(str(f / "seg35.nii.gz"))
        if img.shape != seg.shape or not np.allclose(img.affine, seg.affine, atol=1e-3):
            raise LfsegError(f"{pid}: orig and seg35 are on different grids")
        x = np.asarray(img.dataobj, np.float32)
        s35 = np.asarray(seg.dataobj).astype(np.int32)
        vent = L.from_seg35(s35)
        hm = head_mask(x, 2) | (s35 > 0)
        tis = tissues.from_freesurfer(L.seg35_to_freesurfer(s35), hm)
        case = f"OASIS_{pid}"
        # OASIS is stored LIA (FreeSurfer-conformed); segment() feeds the model RAS, so training images are RAS too.
        ras = nib.as_closest_canonical(nib.Nifti1Image(x, img.affine))
        ornt = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine),
                                               nib.orientations.axcodes2ornt("RAS"))
        reo = lambda a: np.ascontiguousarray(nib.orientations.apply_orientation(a, ornt))
        nib.save(nib.Nifti1Image(np.asarray(ras.dataobj, np.float32), ras.affine),
                 str(ds / "imagesTr" / f"{case}_0000.nii.gz"))
        nib.save(nib.Nifti1Image(reo(vent), ras.affine), str(ds / "labelsTr" / f"{case}.nii.gz"))
        nib.save(nib.Nifti1Image(reo(tis), ras.affine), str(ds / "tissueTr" / f"{case}.nii.gz"))
        ids.append(pid)
    meta = {
        "channel_names": {"0": "MRI"},
        "labels": {name: k for k, name in L.CLASSES.items()},
        "numTraining": len(ids),
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": "NibabelIO",
        "description": f"neurite-OASIS ({source}) orig + seg35 ventricles (lfseg brainseg.nnunet)",
    }
    (ds / "dataset.json").write_text(json.dumps(meta, indent=1))
    manifest = {"run": ds.name, "datasets": {source: ids}}
    check_manifest(manifest)
    (ds / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"dataset": str(ds), "cases": len(ids), "label_values": sorted(L.CLASSES)}

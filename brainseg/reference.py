"""Reference ventricle labels on real 64 mT scans, from each paired person's 3 T SynthSeg
(spec: "Test labels from paired 3 T").

For each ds006557 person: 3 T SynthSeg ventricles -> rigid registration (the noise model's brain-masked multi-start
registration, shared cache) -> each 64 mT scan's own grid (scanner C and scanner E) by majority vote over the 64 mT
voxel's footprint. The registration gate is the noise model's: a person failing it is excluded and the exclusion is
written to the run log.

Two volumes are stored per scan: the majority-vote label's (what Dice is computed against) and the true 3 T volume
(rigid registration keeps volume; majority vote onto 5 mm slices shrinks thin ventricles, by over 20 % in some people).
Volume error is measured against the true 3 T volume.
"""
import json
from pathlib import Path

import numpy as np

from lfseg import LfsegError
from lfseg.config import data_root, dataset_path, load_paths
from lfseg.evaluation.runlog import append_log, base_entry, new_run_id
from lfseg.splits import load_split, set_of
from noise_model import grid, io
from noise_model.fit import ds006557_files, load_or_register, registration_gate

from . import labels as L

SCANS = {"HFC": "C", "HFE": "E"}


def registration_cache(dataset, person, cfg=None):
    """Shared with the noise model (same transforms; the noise fit itself never reads test people)."""
    return data_root(cfg) / "noise_model" / dataset / person


def out_dir(dataset, person, cfg=None):
    return data_root(cfg) / "brainseg" / "reference" / dataset / person


def transfer_person(person, dataset="ds006557", cfg=None, redo=False, redo_registration=False, log=None):
    if dataset != "ds006557":
        raise LfsegError("reference labels are implemented for ds006557; LUMC's 3 T scans need SynthSeg labels first")
    cfg = cfg or load_paths()
    split = load_split(dataset)
    if set_of(split, person) is None:
        raise LfsegError(f"{person} is not in the {dataset} split")
    out = out_dir(dataset, person, cfg)
    summary_path = out / "reference.json"
    if summary_path.exists() and not redo:
        return json.loads(summary_path.read_text())
    files = ds006557_files(dataset_path("ds006557", cfg), dataset_path("ds006557_synthseg", cfg), person)
    C, E, T, S, tE, tT, tTE = load_or_register(files, registration_cache(dataset, person, cfg), redo_registration)
    aC, aE, aT = io.affine(C), io.affine(E), io.affine(T)
    c, e, t, s = io.arr(C), io.arr(E), io.arr(T), io.arr(S).astype(np.int32)
    gate = registration_gate(c, e, t, s, aC, aE, aT, tE, tT, tTE)
    res = {"person": person, "dataset": dataset, "set": set_of(split, person), "gate": gate,
           "registration": "rigid, brain-masked, multi-start (noise_model.io.register_rigid_multistart)",
           "label_source": "SynthSeg on 3 T GE T2 (ses-GE)", "scans": {}}
    out.mkdir(parents=True, exist_ok=True)
    if not gate["passed"]:
        entry = base_entry(new_run_id("reference-exclusion"), kind="reference_label_exclusion", dataset=dataset,
                           person=person, set=res["set"], reason="registration gate", gate=gate)
        append_log(entry, log)
        res["excluded"] = True
        summary_path.write_text(json.dumps(res, indent=1))
        return res
    vent3t = L.from_freesurfer(s)
    true_vol = L.volumes_ml(vent3t, aT)
    # each 64 mT grid expressed in the 3 T frame: C directly, E via 3 T -> E
    grids = {"HFC": (c.shape, aC, io.transform_matrix(tT) @ aC, files["C"]),
             "HFE": (e.shape, aE, io.transform_matrix(tTE) @ aE, files["E"])}
    import nibabel as nib
    for scan, (shape, a_native, a_in_t, src) in grids.items():
        lab = grid.resample_labels(vent3t, aT, shape, a_in_t, values=np.arange(5, dtype=np.uint8))
        fr = grid.resample_fractions_int(vent3t, [0, 1, 2, 3, 4], aT, shape, a_in_t)
        ref_img = nib.load(str(src))          # write on the scan's own grid and header geometry
        p = out / f"{person}_ses-{scan}_ventricles.nii.gz"
        nib.save(nib.Nifti1Image(np.ascontiguousarray(lab), ref_img.affine), str(p))
        mv = L.volumes_ml(lab, a_native)
        res["scans"][scan] = {
            "label_file": str(p), "image_file": str(src),
            "volume_ml_majority_vote": mv,
            "volume_ml_fractions": L.fraction_volumes_ml(fr, a_native),
            "volume_ml_3T": true_vol,
            "majority_vote_change_pct": {k: (round((mv[k] - true_vol[k]) / true_vol[k] * 100, 1)
                                             if true_vol[k] else None) for k in true_vol},
        }
    res["excluded"] = False
    summary_path.write_text(json.dumps(res, indent=1))
    return res


def transfer_all(people, dataset="ds006557", redo=False, log=None):
    return [transfer_person(p, dataset, redo=redo, log=log) for p in people]


def overlay(person, dataset="ds006557", scan="HFC", out=None, cfg=None):
    """Local review figure: ventricle reference outline (red) on the 64 mT scan, 6 slices. Written under data_root."""
    from lfseg.config import inside_repo
    from noise_model.figures import _edge, _gray, _upsample, write_png
    cfg = cfg or load_paths()
    r = json.loads((out_dir(dataset, person, cfg) / "reference.json").read_text())
    if r.get("excluded"):
        raise LfsegError(f"{person} was excluded by the registration gate")
    s = r["scans"][scan]
    img_sitk = io.read(s["image_file"])
    img, lab = io.arr(img_sitk), io.arr(io.read(s["label_file"])).astype(np.uint8)
    s_ax = grid.slice_axis(io.affine(img_sitk))
    idx = np.where((lab > 0).any(axis=tuple(a for a in range(3) if a != s_ax)))[0]
    if len(idx) == 0:
        raise LfsegError(f"{person} {scan}: empty reference label")
    picks = sorted(set(int(i) for i in np.linspace(idx[0], idx[-1], 6).round()))
    vox = grid.spacing(io.affine(img_sitk))
    ip = [a for a in range(3) if a != s_ax]
    fy, fx = [max(1, int(round(3 * vox[a] / min(vox[i] for i in ip)))) for a in ip]
    tiles = []
    for i in picks:
        sl = [slice(None)] * 3; sl[s_ax] = i; sl = tuple(sl)
        g = _gray(img[sl], img[sl] > 0)
        raw = g.copy()
        g[_edge(lab[sl] > 0)] = (255, 40, 40)
        tiles.append(np.concatenate([_upsample(raw, fy, fx), np.zeros((raw.shape[0] * fy, 4, 3), np.uint8),
                                     _upsample(g, fy, fx)], axis=1))
    sep = np.zeros((4, tiles[0].shape[1], 3), np.uint8)
    pic = np.concatenate([x for t in tiles for x in (t, sep)][:-1], axis=0)
    out = Path(out) if out else data_root(cfg) / "brainseg" / "review_figures"
    if inside_repo(out):
        raise LfsegError(f"review figures show people's scans and must stay outside the repo: {out}")
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{person}_ses-{scan}_reference.png"
    write_png(p, np.ascontiguousarray(pic[::-1]))
    return p

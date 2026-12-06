import json

import nibabel as nib
import numpy as np
import pytest

from lfseg import LfsegError
from brainseg import labels as L
from brainseg.manifest import check_manifest
from brainseg import review as R
from brainseg import segment as SG


# --- labels (task 1.2) ------------------------------------------------------------------------------------------
def test_freesurfer_to_classes():
    fs = np.array([0, 2, 3, 4, 5, 43, 44, 14, 15, 24, 31, 63, 41]).reshape(1, 1, -1)
    out = L.from_freesurfer(fs).ravel().tolist()
    #           bg WM ctx LV ILV RLV RILV 3rd 4th CSF CP-L CP-R WM
    assert out == [0, 0, 0, 1, 1, 2, 2, 3, 4, 0, 0, 0, 0]          # choroid plexus and sulcal CSF excluded
    assert out and set(out) <= set(L.CLASSES)


def test_seg35_to_classes_and_freesurfer():
    s35 = np.arange(36).reshape(1, 1, -1)
    c = L.from_seg35(s35).ravel()
    assert c[3] == c[4] == 1 and c[22] == c[23] == 2 and c[11] == 3 and c[12] == 4
    assert c[19] == c[35] == 0                                      # choroid plexus
    assert (c > 0).sum() == 6
    fs = L.seg35_to_freesurfer(s35).ravel()
    assert np.array_equal(L.from_freesurfer(fs.reshape(1, 1, -1)).ravel(), c)   # both routes agree


def test_non_integer_labels_refused():
    with pytest.raises(LfsegError, match="not integer"):
        L.from_freesurfer(np.array([[[0.5, 4.0]]]))


def test_volumes_ml():
    lab = np.zeros((10, 10, 10), np.uint8)
    lab[:2, :, :] = 1          # 200 voxels
    lab[2, :5, :] = 3          # 50 voxels
    v = L.volumes_ml(lab, np.diag([1.5, 1.5, 5.0, 1.0]))      # 11.25 uL per voxel
    assert v["left_lateral"] == pytest.approx(2.25) and v["third"] == pytest.approx(0.5625, abs=1e-3)
    assert v["right_lateral"] == 0 and v["total"] == pytest.approx(2.8125, abs=1e-3)
    with pytest.raises(LfsegError, match="not ventricle classes"):
        L.volumes_ml(lab + 5, np.eye(4))


# --- leak check (task 1.6) --------------------------------------------------------------------------------------
def test_manifest_with_test_person_aborts():
    with pytest.raises(LfsegError, match="test people"):
        check_manifest({"datasets": {"ds006557": ["sub-HYPE00", "sub-HYPE19"]}})


def test_manifest_unknown_or_unregistered_aborts():
    with pytest.raises(LfsegError, match="not in the frozen"):
        check_manifest({"datasets": {"ds006557": ["sub-NOBODY"]}})
    with pytest.raises(LfsegError, match="no entry"):
        check_manifest({"datasets": {"not_a_dataset": ["x"]}})
    with pytest.raises(LfsegError, match="no 'datasets'"):
        check_manifest({})


def test_manifest_training_people_pass():
    s = check_manifest({"datasets": {"ds006557": ["sub-HYPE00", "sub-HYPE17"],
                                     "neurite_oasis_3d_sample": ["OAS1_0001"]}})
    assert s["ds006557"]["split"] == "checked" and s["neurite_oasis_3d_sample"]["people"] == 1


# --- review log (task 1.5) --------------------------------------------------------------------------------------
@pytest.fixture
def fake_reference(tmp_path):
    cfg = {"data_root": str(tmp_path / "data"), "datasets": {}}
    lab = np.zeros((20, 20, 8), np.uint8)
    lab[5:10, 5:10, 2:5] = 1
    lab[11:15, 5:10, 2:5] = 2
    people = []
    for i in range(6):
        p = f"sub-T{i}"
        d = tmp_path / "data" / "brainseg" / "reference" / "ds006557" / p
        d.mkdir(parents=True)
        f = d / f"{p}_ses-HFC_ventricles.nii.gz"
        nib.save(nib.Nifti1Image(lab, np.diag([1.5, 1.5, 5, 1])), str(f))
        (d / "reference.json").write_text(json.dumps({"excluded": False, "scans": {"HFC": {"label_file": str(f)}}}))
        people.append(p)
    return cfg, people, lab, tmp_path


def test_review_rules_and_dice(fake_reference):
    cfg, people, lab, tmp = fake_reference
    log = tmp / "review.csv"
    with pytest.raises(LfsegError, match="reviewer"):
        R.record_review(people[0], "HFC", "accepted", "  ", log=log, cfg=cfg)
    with pytest.raises(LfsegError, match="required"):
        R.record_review(people[0], "HFC", "corrected", "Krishna", log=log, cfg=cfg)
    corr = lab.copy(); corr[5:10, 5:10, 4] = 0                     # remove one slice of class 1
    cf = tmp / "corr.nii.gz"
    nib.save(nib.Nifti1Image(corr, np.diag([1.5, 1.5, 5, 1])), str(cf))
    row = R.record_review(people[0], "HFC", "corrected", "Krishna", str(cf), log=log, cfg=cfg)
    per = json.loads(row["dice_per_class"])
    assert per["left_lateral"] == pytest.approx(2 * 50 / (75 + 50), abs=1e-4) and per["right_lateral"] == 1.0
    bad = tmp / "bad.nii.gz"
    nib.save(nib.Nifti1Image(corr, np.diag([1, 1, 1, 1])), str(bad))
    with pytest.raises(LfsegError, match="same shape and affine"):
        R.record_review(people[1], "HFC", "corrected", "Krishna", str(bad), log=log, cfg=cfg)


def test_results_blocked_until_five_reviews(fake_reference):
    cfg, people, _, tmp = fake_reference
    log = tmp / "review.csv"
    for p in people[:4]:
        R.record_review(p, "HFC", "accepted", "Krishna", log=log, cfg=cfg)
    R.record_review(people[0], "HFC", "accepted", "Krishna", log=log, cfg=cfg)    # same scan again: still 4
    with pytest.raises(LfsegError, match="only 4 of 5"):
        R.require_reviews(log)
    R.record_review(people[4], "HFC", "accepted", "Krishna", log=log, cfg=cfg)
    assert R.require_reviews(log)["reviewed_scans"] == 5


# --- segmenter input (task 2.5) ---------------------------------------------------------------------------------
def _lps_scan(tmp_path, name="sub-X_acq-axi_T2w.nii.gz"):
    rng = np.random.default_rng(0)
    x = rng.random((24, 20, 10)).astype(np.float32)
    aff = np.array([[-1.5, 0, 0, 30], [0, -1.5, 0, 20], [0, 0, 5, -10], [0, 0, 0, 1.0]])   # LPS-stored
    p = tmp_path / name
    nib.save(nib.Nifti1Image(x, aff), str(p))
    return p, x, aff


def test_lps_input_returns_exact_grid_and_right_voxels(tmp_path):
    p, x, aff = _lps_scan(tmp_path)
    seen = {}

    def predictor(arr, a):                      # labels voxels by brightness, so the mapping back can be checked
        seen["codes"] = nib.aff2axcodes(a)
        return np.where(arr > 0.8, 1, 0) + np.where(arr < 0.05, 3, 0)

    lab, summ = SG.segment(p, predictor, tmp_path / "out.nii.gz", tmp_path / "out.json")
    out = nib.load(str(tmp_path / "out.nii.gz"))
    assert seen["codes"] == ("R", "A", "S")
    assert out.shape == x.shape and np.allclose(out.affine, aff)
    assert np.array_equal(np.asarray(out.dataobj), np.where(x > 0.8, 1, 0) + np.where(x < 0.05, 3, 0))
    j = json.loads((tmp_path / "out.json").read_text())
    assert set(j["volume_ml"]) == {"left_lateral", "right_lateral", "third", "fourth", "total"}
    assert j["labels"] == {"0": "background", "1": "left_lateral", "2": "right_lateral", "3": "third", "4": "fourth"}


def test_wrong_contrast_refused(tmp_path):
    p, *_ = _lps_scan(tmp_path, "sub-X_T1w.nii.gz")
    with pytest.raises(LfsegError, match="expects T2"):
        SG.segment(p, lambda a, b: np.zeros_like(a, np.uint8), tmp_path / "o.nii.gz")
    q, *_ = _lps_scan(tmp_path, "scan.nii.gz")
    (tmp_path / "scan.json").write_text(json.dumps({"SeriesDescription": "AXI FLAIR", "PatientName": "x"}))
    with pytest.raises(LfsegError, match="looks like FLAIR"):
        SG.segment(q, lambda a, b: np.zeros_like(a, np.uint8), tmp_path / "o.nii.gz")
    r, *_ = _lps_scan(tmp_path, "unknown.nii.gz")
    with pytest.raises(LfsegError, match="cannot tell"):
        SG.segment(r, lambda a, b: np.zeros_like(a, np.uint8), tmp_path / "o.nii.gz")


def test_bad_prediction_values_refused(tmp_path):
    p, *_ = _lps_scan(tmp_path)
    with pytest.raises(LfsegError, match="not ventricle classes"):
        SG.segment(p, lambda a, b: np.full(a.shape, 7, np.uint8), tmp_path / "o.nii.gz")


def test_segment_refuses_repo_output(tmp_path):
    from lfseg import REPO
    p, *_ = _lps_scan(tmp_path)
    with pytest.raises(LfsegError, match="inside the repository"):
        SG.segment(p, lambda a, b: np.zeros_like(a, np.uint8), REPO / "x.nii.gz")


# --- nnU-Net dataset (task 2.1, without nnU-Net's own check) ----------------------------------------------------
def test_prepare_oasis(tmp_path, monkeypatch):
    from brainseg import nnunet
    src = tmp_path / "oasis"
    lia = np.array([[-1, 0, 0, 16], [0, 0, 1, -16], [0, -1, 0, 16], [0, 0, 0, 1.0]])
    for pid in ("0001", "0002"):
        d = src / f"OASIS_OAS1_{pid}_MR1"; d.mkdir(parents=True)
        x = np.zeros((32, 32, 32), np.float32); x[4:28, 4:28, 4:28] = 50; x[8:24, 8:24, 8:24] = 100
        s = np.zeros((32, 32, 32), np.uint8); s[8:24, 8:24, 8:24] = 1; s[14:16, 12:20, 12:20] = 3
        s[16:18, 12:20, 12:20] = 22; s[15:17, 20:22, 14:16] = 11; s[10:12, 10:12, 10:12] = 19
        aff = np.diag([1, 1, 1, 1.0]) if pid == "0001" else lia
        nib.save(nib.Nifti1Image(x, aff), str(d / "orig.nii.gz"))
        nib.save(nib.Nifti1Image(s, aff), str(d / "seg35.nii.gz"))
    cfg = {"data_root": str(tmp_path / "data"), "datasets": {"neurite_oasis_3d_sample": str(src)}}
    info = nnunet.prepare_oasis(tmp_path / "nnunet_raw", 999, "neurite_oasis_3d_sample", cfg=cfg)
    ds = tmp_path / "nnunet_raw" / "Dataset999_OASISVentricles"
    assert info["cases"] == 2
    meta = json.loads((ds / "dataset.json").read_text())
    assert meta["labels"] == {"background": 0, "left_lateral": 1, "right_lateral": 2, "third": 3, "fourth": 4}
    lab = np.asarray(nib.load(str(ds / "labelsTr" / "OASIS_OAS1_0001.nii.gz")).dataobj)
    assert set(np.unique(lab)) == {0, 1, 2, 3}
    tis = np.asarray(nib.load(str(ds / "tissueTr" / "OASIS_OAS1_0001.nii.gz")).dataobj)
    assert tis[15, 15, 15] == 1 and tis[9, 9, 9] == 3 and tis[5, 5, 5] == 4    # CSF, WM, other head tissue
    for sub, name in (("imagesTr", "OASIS_OAS1_0002_0000"), ("labelsTr", "OASIS_OAS1_0002"), ("tissueTr", "OASIS_OAS1_0002")):
        assert nib.aff2axcodes(nib.load(str(ds / sub / f"{name}.nii.gz")).affine) == ("R", "A", "S")
    assert json.loads((ds / "manifest.json").read_text())["datasets"]["neurite_oasis_3d_sample"] == ["OAS1_0001",
                                                                                                    "OAS1_0002"]
    from lfseg import REPO
    with pytest.raises(LfsegError, match="outside the repo"):
        nnunet.prepare_oasis(REPO / "nn", 999, "neurite_oasis_3d_sample", cfg=cfg)


def test_prepare_oasis_lia_labels_stay_on_their_voxels(tmp_path):
    """LIA input: after reorienting to RAS, each label must still sit on the same world position as its image."""
    from brainseg import nnunet
    src = tmp_path / "oasis" / "OASIS_OAS1_0009_MR1"; src.mkdir(parents=True)
    lia = np.array([[-1, 0, 0, 16], [0, 0, 1, -16], [0, -1, 0, 16], [0, 0, 0, 1.0]])
    x = np.zeros((32, 32, 32), np.float32); x[4:28, 4:28, 4:28] = 50
    s = np.zeros((32, 32, 32), np.uint8); s[8:12, 10:20, 6:9] = 3                 # asymmetric block
    x[s == 3] = 7
    nib.save(nib.Nifti1Image(x, lia), str(src / "orig.nii.gz")); nib.save(nib.Nifti1Image(s, lia), str(src / "seg35.nii.gz"))
    cfg = {"data_root": str(tmp_path / "data"), "datasets": {"neurite_oasis_3d_sample": str(tmp_path / "oasis")}}
    nnunet.prepare_oasis(tmp_path / "raw", 998, "neurite_oasis_3d_sample", cfg=cfg)
    ds = tmp_path / "raw" / "Dataset998_OASISVentricles"
    im = nib.load(str(ds / "imagesTr" / "OASIS_OAS1_0009_0000.nii.gz")); lb = nib.load(str(ds / "labelsTr" / "OASIS_OAS1_0009.nii.gz"))
    assert np.allclose(im.affine, lb.affine)
    img, lab = np.asarray(im.dataobj), np.asarray(lb.dataobj)
    assert (lab == 1).sum() == 120 and np.all(img[lab == 1] == 7)
    world_in = lia @ np.r_[np.argwhere(s == 3).mean(0), 1]
    world_out = im.affine @ np.r_[np.argwhere(lab == 1).mean(0), 1]
    assert np.allclose(world_in, world_out)


def test_to_nnunet_matches_nibabelio(tmp_path):
    nnio = pytest.importorskip("nnunetv2.imageio.nibabel_reader_writer")
    rng = np.random.default_rng(1)
    x = rng.random((12, 10, 8)).astype(np.float32)
    aff = np.diag([1.5, 1.2, 5.0, 1.0])
    f = tmp_path / "c_0000.nii.gz"
    nib.save(nib.Nifti1Image(x, aff), str(f))
    ref, props = nnio.NibabelIO().read_images([str(f)])
    arr, mine = SG.to_nnunet(x, aff)
    assert arr.shape == ref.shape and np.allclose(arr, ref)
    assert np.allclose(mine["spacing"], props["spacing"])
    assert np.array_equal(SG.from_nnunet(arr[0]), x)

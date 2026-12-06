import json
import subprocess

import pytest

from lfseg import LfsegError, REPO
from lfseg import config, guard, registry, sidecar, splits


# --- config ---------------------------------------------------------------------------------------------------
def test_missing_config_points_to_example(tmp_path):
    with pytest.raises(LfsegError, match="paths.example.yaml"):
        config.load_paths(tmp_path / "paths.yaml")


def test_config_is_git_ignored():
    r = subprocess.run(["git", "check-ignore", "config/paths.yaml"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0 and "config/paths.yaml" in r.stdout


def test_data_root_and_outputs_refuse_repo(tmp_path):
    cfg = {"data_root": str(REPO / "outputs"), "datasets": {}}
    with pytest.raises(LfsegError, match="inside the repository"):
        config.data_root(cfg)
    cfg = {"data_root": str(tmp_path), "datasets": {}}
    assert config.output_path("gen/a.nii.gz", cfg) == tmp_path / "gen/a.nii.gz"
    with pytest.raises(LfsegError, match="inside the repository"):
        config.output_path(REPO / "x.nii.gz", cfg)


def test_unregistered_dataset_is_an_error():
    with pytest.raises(LfsegError, match="no entry in data/registry.yaml"):
        config.dataset_path("not_a_dataset", cfg={"data_root": "/tmp", "datasets": {}}, registry={})


# --- registry -------------------------------------------------------------------------------------------------
FULL = {f: "x" for f in registry.REQUIRED} | {"access_status": "have", "field_T": [3.0], "sequences": ["T1"],
                                              "voxel_mm": [1], "labels": ["a"], "people": 3, "scans": 3}


def test_committed_registry_passes():
    assert registry.check_registry() == []


def test_complete_entry_passes():
    assert registry.check_registry({"d": FULL}) == []


def test_incomplete_entry_fails_listing_fields():
    e = dict(FULL, licence="", voxel_mm=[])
    probs = registry.check_registry({"d": e})
    assert len(probs) == 1 and "licence" in probs[0] and "voxel_mm" in probs[0]


def test_have_without_approval_fails():
    probs = registry.check_registry({"d": dict(FULL, approved_by="")})
    assert probs and "approved_by" in probs[0]


def test_todo_entry_only_needs_name_and_source():
    assert registry.check_registry({"d": {"name": "n", "source": "s", "access_status": "todo"}}) == []
    assert registry.check_registry({"d": {"name": "n", "access_status": "maybe"}})


# --- splits ---------------------------------------------------------------------------------------------------
def _split(tmp_path, sets, record=True):
    f = tmp_path / "ds.json"
    f.write_text(json.dumps({"dataset": "ds", "unit": "person", "sets": sets}))
    h = tmp_path / "HASHES"
    h.write_text(f"{splits.file_hash(f)}  ds.json\n" if record else "")
    return f, h


def test_committed_splits_pass():
    assert splits.check_all() == []
    d = splits.load_split("ds006557")
    assert len(d["sets"]["train_validate"]) == 18 and len(d["sets"]["test"]) == 5


def test_person_in_two_sets_fails(tmp_path):
    f, h = _split(tmp_path, {"train": ["sub-1", "sub-2"], "test": ["sub-2"]})
    assert any("sub-2" in p and "both" in p for p in splits.check_split(f, h))


def test_changed_split_fails(tmp_path):
    f, h = _split(tmp_path, {"train": ["sub-1"], "test": ["sub-2"]})
    assert splits.check_split(f, h) == []
    f.write_text(f.read_text().replace("sub-2", "sub-3"))
    assert any("changed" in p for p in splits.check_split(f, h))


def test_load_split_refuses_changed_file(tmp_path):
    f, h = _split(tmp_path, {"train": ["sub-1"], "test": ["sub-2"]})
    f.write_text(f.read_text().replace("sub-2", "sub-3"))
    with pytest.raises(LfsegError, match="split check failed"):
        splits.load_split("ds", tmp_path, h)


def test_all_scans_of_a_person_share_a_set():
    d = splits.load_split("ds006557")
    scans = ["sub-HYPE19/ses-GE/anat/sub-HYPE19_ses-GE_T2w.nii.gz",
             "sub-HYPE19/ses-HFC/anat/sub-HYPE19_ses-HFC_acq-axi_T2w.nii.gz",
             "sub-HYPE19/ses-HFE/anat/sub-HYPE19_ses-HFE_acq-axi_T2w.nii.gz"]
    assert {splits.set_of(d, splits.person_from_path(s)) for s in scans} == {"test"}


def test_training_manifest_with_test_person_aborts():
    d = splits.load_split("ds006557")
    with pytest.raises(LfsegError, match="sub-HYPE20"):
        splits.assert_no_test_people(["sub-HYPE01", "sub-HYPE20"], d)
    splits.assert_no_test_people(["sub-HYPE01"], d)


# --- sidecar --------------------------------------------------------------------------------------------------
def test_sidecar_keeps_only_acquisition_fields(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps({
        "PatientName": "FAKE^NAME", "PatientID": "FAKE123", "PatientBirthDate": "19000101",
        "InstitutionName": "Fake Hospital", "MagneticFieldStrength": 0.064, "EchoTime": 0.2,
        "(0010, 0010)": {"vr": "PN", "value": "FAKE^NAME"}, "(0010,0020)": {"value": "FAKE123"},
        "(0018, 0087)": {"vr": "DS", "value": 3.0}, "(0028, 0030)": {"value": [1.5, 1.5]},
        "Nested": {"PatientName": "FAKE"}}))
    d = sidecar.read_sidecar(f)
    assert d == {"MagneticFieldStrength": 3.0, "EchoTime": 0.2, "PixelSpacing": [1.5, 1.5]}
    assert "FAKE" not in json.dumps(d)


# --- guard ----------------------------------------------------------------------------------------------------
def test_guard_blocks_scans_and_figures(tmp_path):
    for n in ("results/sub-01_overlay.png", "x.nii.gz", "y.dcm", "z.npz", "ok.py"):
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_text("x")
    bad = {f for f, _ in guard.blocked(["results/sub-01_overlay.png", "x.nii.gz", "y.dcm", "z.npz", "ok.py"],
                                       allow=[], root=tmp_path)}
    assert bad == {"results/sub-01_overlay.png", "x.nii.gz", "y.dcm", "z.npz"}


def test_guard_allows_allowlisted_diagram(tmp_path):
    (tmp_path / "docs/figures").mkdir(parents=True)
    (tmp_path / "docs/figures/pipeline.png").write_text("x")
    assert guard.blocked(["docs/figures/pipeline.png"], allow=["docs/figures/pipeline.png"], root=tmp_path) == []


def test_guard_blocks_large_files(tmp_path):
    (tmp_path / "big.csv").write_bytes(b"0" * (guard.MAX_BYTES + 1))
    assert guard.blocked(["big.csv"], allow=[], root=tmp_path)[0][1].startswith("larger")


def test_no_tracked_file_is_blocked():
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout.split()
    assert guard.blocked(files) == []

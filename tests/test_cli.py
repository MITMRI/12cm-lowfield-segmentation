"""End to end: evaluate a synthetic validation set, then a test set twice (second refused)."""
import json

import numpy as np

from lfseg import cli, splits
from lfseg.evaluation import runlog


def test_evaluate_and_lock(tmp_path, nifti, monkeypatch):
    monkeypatch.setattr(runlog, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(runlog, "LOCKS", tmp_path / "locks.json")
    labels = tmp_path / "labels.yaml"
    labels.write_text("classes: {a: 1, b: 2}\ngroups: {total: [1, 2]}\n")
    d = splits.load_split("ds006557")
    rng = np.random.default_rng(0)
    for set_name in ("train_validate", "test"):
        for p in d["sets"][set_name][:3]:
            ref = np.zeros((20, 20, 10)); ref[4:10, 4:10, 2:6] = 1; ref[12:16, 12:16, 2:6] = 2
            pred = ref.copy(); pred[4 + rng.integers(0, 2), 4:10, 2:6] = 0
            nifti(f"{set_name}/pred/{p}_pred.nii.gz", pred, (1.5, 1.5, 5))
            nifti(f"{set_name}/ref/{p}_ref.nii.gz", ref, (1.5, 1.5, 5))

    def run(set_name, *extra):
        return cli.main(["evaluate", "--pred-dir", str(tmp_path / set_name / "pred"),
                         "--ref-dir", str(tmp_path / set_name / "ref"), "--labels", str(labels),
                         "--dataset", "ds006557", "--set", set_name, "--setup", "A0", "--seed", "0",
                         "--out-dir", str(tmp_path / "runs"), *extra])

    assert run("train_validate") == 0
    assert run("test") == 2                                   # --change required for a test set
    assert run("test", "--change", "demo") == 0
    assert run("test", "--change", "demo") == 2               # locked
    log = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and log[1]["set"] == "test"
    assert "demo:ds006557:test" in json.loads((tmp_path / "locks.json").read_text())


def test_evaluate_refuses_people_from_another_set(tmp_path, nifti):
    labels = tmp_path / "labels.yaml"; labels.write_text("classes: {a: 1}\n")
    nifti("pred/sub-HYPE20_p.nii.gz", np.zeros((4, 4, 4))); nifti("ref/sub-HYPE20_r.nii.gz", np.zeros((4, 4, 4)))
    rc = cli.main(["evaluate", "--pred-dir", str(tmp_path / "pred"), "--ref-dir", str(tmp_path / "ref"),
                   "--labels", str(labels), "--dataset", "ds006557", "--set", "train_validate",
                   "--setup", "A0", "--seed", "0", "--out-dir", str(tmp_path / "runs")])
    assert rc == 2

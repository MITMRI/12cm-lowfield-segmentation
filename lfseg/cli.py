"""lfseg command line.

  lfseg check                      registry + split checks (no data needed)
  lfseg inventory [--out FILE]     count what is on disk -> docs/data_inventory.md
  lfseg guard FILE...              pre-commit guard (no scans / images of people)
  lfseg evaluate ...               score predictions against references, log the run, lock test sets
  lfseg compare CSV... --baseline  paired comparison of setups (Wilcoxon, Holm)
"""
import argparse
import sys
from pathlib import Path

from . import REPO, LfsegError


def cmd_check(a):
    from .registry import check_registry
    from .splits import check_all
    problems = check_registry() + check_all()
    for p in problems:
        print("FAIL", p)
    print("registry and splits OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_inventory(a):
    from .inventory import write_inventory
    write_inventory(a.out)
    print(f"wrote {a.out}")
    return 0


def cmd_guard(a):
    from .guard import main
    return main(a.files)


def _match(dir_, people_glob):
    from .splits import person_from_path
    out = {}
    for f in sorted(Path(dir_).glob(people_glob)):
        p = person_from_path(f)
        if p in out:
            raise LfsegError(f"two files for {p} in {dir_}: {out[p].name}, {f.name}")
        out[p] = f
    return out


def cmd_evaluate(a):
    from .evaluation import metrics, report, runlog
    from .registry import require_registered
    from .splits import load_split, assert_people_in_set, test_sets

    require_registered(a.dataset)
    split = load_split(a.dataset)
    if a.set not in split["sets"]:
        raise LfsegError(f"set '{a.set}' not in split for {a.dataset}: {list(split['sets'])}")
    is_test = a.set in test_sets(split)
    if is_test:
        if not a.change:
            raise LfsegError("--change is required when evaluating a test set (the lock is per change)")
        runlog.check_lock(a.change, a.dataset, a.set)
    import yaml
    labels = yaml.safe_load(Path(a.labels).read_text())
    preds, refs = _match(a.pred_dir, a.glob), _match(a.ref_dir, a.glob)
    excluded = dict(x.split(":", 1) for x in a.exclude)
    people = sorted((set(preds) | set(refs)) - set(excluded))
    missing = [p for p in people if p not in preds or p not in refs]
    if missing:
        raise LfsegError(f"no prediction or no reference for: {', '.join(missing)}")
    assert_people_in_set(people, split, a.set)
    rows = []
    for p in people:
        for r in metrics.evaluate_files(preds[p], refs[p], labels["classes"], labels.get("groups"), who=p):
            rows.append({"setup": a.setup, "seed": a.seed, "site": a.site or a.dataset, "dataset": a.dataset,
                         "set": a.set, "person": p, **r})
    run_id = runlog.new_run_id(a.setup)
    out = Path(a.out_dir or runlog.RUNS) / run_id
    out.mkdir(parents=True, exist_ok=True)
    report.write_csv(rows, out / "metrics.csv")
    summ = report.summarize(report.read_csv(out / "metrics.csv"))
    (out / "summary.md").write_text(report.summary_markdown(summ))
    entry = runlog.base_entry(run_id, kind="evaluate", change=a.change, dataset=a.dataset, set=a.set,
                              site=a.site or a.dataset, setup=a.setup, seed=a.seed, labels=a.labels,
                              noise_profile=a.noise_profile, model=a.model, people=people, excluded=excluded,
                              outputs=[str((out / n).relative_to(REPO) if REPO in out.resolve().parents else out / n)
                                       for n in ("metrics.csv", "summary.md")])
    runlog.append_log(entry)
    if is_test:
        runlog.write_lock(a.change, a.dataset, a.set, {k: entry[k] for k in
                          ("run_id", "time", "git", "model", "noise_profile")})
    print((out / "summary.md").read_text())
    print(f"run {run_id} logged" + (" (test set now locked)" if is_test else ""))
    return 0


def cmd_compare(a):
    from .evaluation import report, runlog
    rows = []
    for f in a.csvs:
        rows += report.read_csv(f)
    comps = report.compare_setups(rows, a.baseline, a.metric, a.cls)
    md = report.comparison_markdown(comps)
    print(md)
    if a.out:
        Path(a.out).write_text(md)
        runlog.append_log(runlog.base_entry(runlog.new_run_id("compare"), kind="compare", inputs=a.csvs,
                                            baseline=a.baseline, metric=a.metric, cls=a.cls, outputs=[a.out]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lfseg", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(f=cmd_check)
    s = sub.add_parser("inventory"); s.add_argument("--out", default=str(REPO / "docs" / "data_inventory.md"))
    s.set_defaults(f=cmd_inventory)
    s = sub.add_parser("guard"); s.add_argument("files", nargs="*"); s.set_defaults(f=cmd_guard)
    s = sub.add_parser("evaluate")
    s.add_argument("--pred-dir", required=True); s.add_argument("--ref-dir", required=True)
    s.add_argument("--labels", required=True, help="e.g. config/labels/brain_ventricles.yaml")
    s.add_argument("--dataset", required=True); s.add_argument("--set", required=True)
    s.add_argument("--setup", required=True, help="training setup / arm name, e.g. A0")
    s.add_argument("--seed", type=int, required=True); s.add_argument("--site")
    s.add_argument("--change", help="OpenSpec change name; required for test sets")
    s.add_argument("--model", help="checkpoint path or hash"); s.add_argument("--noise-profile")
    s.add_argument("--glob", default="*.nii.gz"); s.add_argument("--out-dir")
    s.add_argument("--exclude", nargs="*", default=[], help="person:reason (e.g. registration gate)")
    s.set_defaults(f=cmd_evaluate)
    s = sub.add_parser("compare")
    s.add_argument("csvs", nargs="+"); s.add_argument("--baseline", required=True)
    s.add_argument("--metric", default="dice"); s.add_argument("--class", dest="cls")
    s.add_argument("--out"); s.set_defaults(f=cmd_compare)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except LfsegError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

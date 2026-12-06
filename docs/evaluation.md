# Evaluation

One evaluator for every experiment (spec: `segmentation-evaluation`).

## Score a set of predictions

Prediction and reference files are matched by person ID (`sub-XXXX` in the file name); both must be on the same grid.

```bash
python -m lfseg evaluate \
  --pred-dir /data_root/preds/A2_seed0 --ref-dir /data_root/refs/ds006557_64mT \
  --labels config/labels/brain_ventricles.yaml \
  --dataset ds006557 --set train_validate --setup A2 --seed 0 \
  [--noise-profile hyperfine_swoop_64mT_T2@v1] [--model <checkpoint hash>] \
  [--exclude sub-HYPE05:registration-gate]
```

Writes `runs/<run_id>/metrics.csv` (one row per person × class: Dice, HD95 mm, reference / predicted volume mL,
signed and absolute volume error %, miss) and `summary.md`, and appends a line to `runs/log.jsonl` (git commit,
registry and split hashes, people, exclusions, outputs). Only numbers are written: no images.

- **Empty structures:** absent in both → Dice NA; absent in one → Dice 0, HD95 inf (counted as a miss).
- **HD95:** max of the two directed 95th-percentile surface distances, in mm.
- **Summaries:** mean Dice, mean HD95, median absolute volume error, each with a bootstrap 95 % CI over people
  (10 000 resamples). Seeds are averaged per person first; fewer than 3 seeds is marked preliminary.
- **Sites:** one row per site; a pooled row only next to them.

## Test sets: once per change

```bash
python -m lfseg evaluate ... --set test --change add-brain-ventricle-segmentation
```

The first run writes a lock in `runs/test_locks.json`; a second run is refused and prints the lock. To re-run, a person
removes the entry in a commit that says why.

## Compare setups

```bash
python -m lfseg compare runs/*/metrics.csv --baseline A0 --metric dice --class total_ventricles --out runs/compare_A.md
```

Per site: mean paired difference vs the baseline with a bootstrap 95 % CI, two-sided Wilcoxon signed-rank p, and
Holm-corrected p across setups. Setups must be scored on the same people; with < 3 seeds no significance is stated.

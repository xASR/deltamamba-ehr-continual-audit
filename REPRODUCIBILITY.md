# Reproduction guide

The public checkout contains the code, protocol receipts, and aggregate results. Use a separate, private worktree for raw records, split artifacts, predictions, and checkpoint files. The original study remains frozen. Training below is for an independent reproduction.

## 1. Verify the release and create a worktree

Use Python 3.10 or later. Install `requirements.txt` for CPU reproduction. For GPU execution, use the CUDA-enabled PyTorch provided by Kaggle or a compatible local build. The release verifier itself uses only the Python standard library and Git.

```powershell
python -B tools/verify_release.py --git-dry-run
$PrivateProject = Join-Path (Split-Path (Get-Location) -Parent) 'deltamamba_private_reproduction'
python -B tools/prepare_reproduction.py --destination $PrivateProject
Set-Location -LiteralPath $PrivateProject
```

Use `--with-results` to restore canonical aggregate tables as well. Keep one copy for read-only figure reproduction and a separate worktree for fresh scoring. `ARTIFACT_CHECKSUMS.json` gives public file sizes and SHA-256 values. `DATA_LOCK.json` identifies the audited sealed datasets and scorer receipts. Verify a file locally with `Get-FileHash -Algorithm SHA256 <file>` or `sha256sum <file>`.

## 2. Build the sealed datasets

The builder uses the official PhysioNet [2012 Challenge release 1.0.0](https://physionet.org/content/challenge-2012/1.0.0/) (Sets A, B and C with Outcomes) and [2019 Challenge release 1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) (Sets A and B). From the private worktree run:

```powershell
python -B build_datasets.py --raw_dir raw --out_dir processed --labels_dir processed_test_labels
```

Use `--no_download` with a previously populated `raw/` directory. Compare both `processed/*_audit.json` manifests and the SHA-256 of each sealed and outcome archive to `DATA_LOCK.json`. The sealed artifacts store test outcomes as `-1`. Keep `processed_test_labels/` offline. Only share sealed `processed/` and the pinned code with authorized Kaggle notebooks.

## 3. Phase 1 benchmark and offline scoring

The seed set is `11`, `23`, `47`. Each notebook runs one seed on two T4s. The common lock is the archived `lambda_lock.json` at `lambda_cl = 100`. Attach its byte-identical copy with `build_datasets.py`, `models.py`, `train_eval.py`, and `kaggle_launcher.py` as one private code input. Attach the sealed artifacts as a separate private input. Select `GPU T4 x2`, `Internet Off`, and replace the two versioned mount paths below with the paths from Kaggle's Input panel. Run one notebook per seed.

```bash
set -e
CODE=/kaggle/input/deltamamba-code
DATA=/kaggle/input/deltamamba-data
SEED=11
OUT=/kaggle/working/seed_${SEED}
for WAVE in p12 p19 diagnostics reverse_p12; do
  python -B "$CODE/kaggle_launcher.py" --data_dir "$DATA" --seed "$SEED" \
    --wave "$WAVE" --out_dir "$OUT" --lambda_lock "$CODE/lambda_lock.json" \
    --fisher_microbatch 4
done
python -B - "$CODE/lambda_lock.json" "$OUT" "$SEED" <<'PY'
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

lock, root = map(Path, sys.argv[1:3])
seed = int(sys.argv[3])
with ZipFile(root.parent / f"scored_inputs_seed_{seed}.zip", "w", ZIP_DEFLATED) as archive:
    archive.write(lock, "lambda_lock.json")
    for branch in ("runs", "diagnostics"):
        for name in ("metrics.json", "predictions.npz"):
            for path in sorted((root / branch).rglob(name)):
                archive.write(path, path.relative_to(root).as_posix())
PY
```

Download the three private bundles for scoring. Extract each into `seed_11/`, `seed_23/`, or `seed_47/` so `runs/`, `diagnostics/`, and `lambda_lock.json` appear directly beneath that seed folder. Retain the full Kaggle notebook outputs for follow-up checkpoints. The small bundles carry prediction arrays and their receipts, while the full outputs also carry `sources/` and `final.pt`.

```powershell
python -B score_results.py --data_dir processed --labels_dir processed_test_labels --runs_dir seed_11 --runs_dir seed_23 --runs_dir seed_47 --out_dir scored
```

Check `scored/score_audit.json` for complete status, zero coverage discrepancies, and all benchmark and rate-swap receipts. The benchmark predictions and manifests can be checked independently of having `.pt` files on the scoring machine.

## 4. Phase 2 and CPU diagnostics

Use `phase2/Phase2_Kaggle.ipynb` with two T4s and Internet off. Attach the same two private inputs, the three full Phase 1 notebook outputs, and the private Phase 2 input ZIP built in the following command. Upload the ZIP through Kaggle's private Datasets interface. The notebook verifies the original source checkpoint hashes. Review timing mode first, then set `RUN_TIMING_PROBE = False` and `RUN_FULL = True` if reproducing training.

```powershell
python -B -m zipfile -c phase2_kaggle_input.zip phase2/phase2_common.py phase2/phase2_run.py phase2/phase2_protocol.json phase2/phase1_targets.json
```

Put the returned `phase2_scored_inputs.zip` at `phase2_results/phase2_scored_inputs.zip`. Run each scorer offline with the matching Phase 1 aggregates and private artifacts available. The Stage 1 script writes its own aggregate receipts. Execute it only in a fresh private reproduction tree.

```powershell
python -B phase2/score_phase2.py --project_dir . --inputs phase2_results/phase2_scored_inputs.zip --out_dir phase2_results/phase2_scored
python -B manuscript_kit/addons/run_upgrades.py --code-dir .
```

Stage 1 distinguishes the first usable event hour from raw first ICULOS. Only the proxy can be derived from the sealed datasets. The phase after diagnostic discovery uses the same held-out cohorts and is exploratory.

## 5. Component transplant and threshold transport

Use `transplant/Transplant_Kaggle.ipynb` with one T4 and Internet off. Attach the same two private inputs and the three full Phase 1 seed outputs. The third private input is a ZIP containing `transplant_common.py`, `run_transplant.py`, `transplant_protocol.json`, and the private `logit_references.npz`. If the original file is unavailable, the command below rebuilds it from verified private Phase 1 prediction bundles and checks it against `private_transplant_logit_references` in `DATA_LOCK.json`. The notebook verifies all 18 original final checkpoint receipts and all references before inference. It performs forward passes only.

```powershell
python -B transplant/build_logit_references.py --project-dir . --out transplant/logit_references.npz
python -B -m zipfile -c transplant_kaggle_input.zip transplant/transplant_common.py transplant/run_transplant.py transplant/transplant_protocol.json transplant/logit_references.npz
```

Place `transplant_scored_inputs.zip` inside `transplant/` and score VAL before descriptive test. Then derive thresholds from VAL. Additional private archived VAL exports are optional and must name the final checkpoint SHA and data manifest. The path convention under `--val-dir` is `<stream>/<timing>/<method>/seed_<seed>/val_predictions.npz`. It expects one-dimensional `record_id`, `domain_id`, and `logits` arrays, plus scalar `manifest_sha256` and `checkpoint_sha256` strings. Coverage is explicit in the resulting CSV.

```powershell
python -B transplant/score_transplant.py --project_dir . --inputs transplant/transplant_scored_inputs.zip --val_only
python -B transplant/score_transplant.py --project_dir . --inputs transplant/transplant_scored_inputs.zip
python -B manuscript_kit/addons/clinical_workload_val_tuned.py --project-dir . --out-dir manuscript_kit/addons
```

## 6. Figure regeneration, numerical precision, and lineage

In the aggregate-only worktree prepared with `--with-results`, run:

```powershell
python -B manuscript_kit/make_figures.py --project_dir .
```

Use `--figure 4` to render only the seed overlay and write `fig04_transplant_qa.json` and the associated number lock in `manuscript_kit/figures/`. Rendering all seven writes a single combined QA file and number lock instead. The editable methodology schematic is a separate draw.io source file. Use Times New Roman when exporting it.

The Phase 1 code lock is SHA-256 of the concatenated ASCII hex digests of `train_eval.py`, `build_datasets.py`, and `models.py`, in that order after LF normalization. Protocol, archive, checkpoint, and result file receipts use exact bytes unless a field explicitly says `lf`. A new training run can be a scientific reproduction while producing new serialized checkpoints. The original Phase 2 and transplant scripts require the pinned historical checkpoint and audit bytes for direct replay. They fail closed if a substitute has a different digest.

Record Python, NumPy, PyTorch, CUDA, and device versions for a new build. The original Phase 1 and Stage 1 score receipts record NumPy 2.5.3. For last-bit comparisons, the P12 SGFC-minus-EWC upper interval endpoint is 2 binary64 ULPs apart in the original Phase 1 bootstrap and independently generated Stage 1 Holm tables (`0.009990590458122572` and `0.009990590458122568`). Rounded reporting agrees. This example is distinct from configured logit tolerances and file hash matching. For the transplant, `transplant_protocol.json` records the actual FP32 logit tolerances, which the runner applies to matched endpoint and rate-swap predictions.

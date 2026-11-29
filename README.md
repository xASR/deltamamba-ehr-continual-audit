# DeltaMamba-EHR continual ICU prediction audit

This repository contains the study code and audited aggregate outputs for *Where retention changes in continual ICU prediction with state space models*. The study compares continual updates on the PhysioNet 2012 ICU mortality task and PhysioNet 2019 hospital-shift sepsis task. Both use fixed prediction landmarks. The data preparation, training, and offline scoring steps have separate responsibilities and hash receipts.

## Results at a glance

| Analysis | Result | Source |
| --- | --- | --- |
| Phase 1 locked BWT family | 0 of 4 contrasts met Holm-adjusted α = 0.05. P19 B→A had the largest negative point estimate for SGFC minus EWC. -0.01329 (95% CI -0.02509 to -0.00456), Holm p = 0.06997. | [Holm table](results/stage1/holm_phase1_bwt.csv) |
| Phase 1 reciprocal rate swap | Largest absolute mean AP change on the tested source domains was 0.00019107. | [Rate-swap summary](results/phase1/rate_swap_summary.csv) |
| Phase 2 post-diagnostic scale search | 0 of 5 arrivals met the joint realized-scale criterion. | [Candidate table](results/phase2/scale_matching.csv) |
| Phase 2 post-diagnostic distillation | Paired minus LwF on the P19 composite was +0.00276 (95% CI -0.00371 to +0.00835), inconclusive. Paired minus shuffled was +0.01244 (95% CI +0.00520 to +0.02009) on the same endpoint. | [Paired contrasts](results/phase2/bootstrap_contrasts.csv) |
| Stage 2 B→A descriptive test | The retained-AP gap was -0.01329 (95% CI -0.02509 to -0.00456). The head and non-rate projections accounted for most of the signed gap. The rate Shapley share was 1.0% in this stream and split. | [Component effects](results/stage2/test_descriptive/effects.csv) |
| Stage 3C workload transport | 30 of 192 matched domain-by-seed cells had saved final VAL logits. The scored subset covers prior domains for Decoupled EWC and SGFC. | [Coverage and workload](results/stage3c/clinical_workload_val_tuned.csv) |

AP is average precision. BWT is final minus acquisition AP averaged over prior domains. Bootstrap intervals condition on the same fitted seeds. Phase 2 reuse of the holdout makes the comparisons exploratory. Stage 2 test swaps are descriptive. The two context-specific output-projection swaps use different receivers and are separate from the Shapley sum.

## Quick start from aggregate results

This path verifies the published receipts and regenerates all figures on CPU. It requires no dataset, checkpoint, or test outcome files.

```powershell
python -B tools/verify_release.py --git-dry-run
$FigureProject = (Join-Path (Split-Path (Get-Location) -Parent) 'deltamamba_figure_reproduction')
python -B tools/prepare_reproduction.py --destination $FigureProject --with-results
python -B (Join-Path $FigureProject 'manuscript_kit/make_figures.py') --project_dir $FigureProject
```

Install NumPy, Matplotlib, and Pillow from the versions in `requirements.txt` for figure reproduction. The release audit does not require PyTorch. Compare [`fig04_transplant_number_lock.csv`](results/figures/fig04_transplant_number_lock.csv) to the source `effects.csv` rows to trace the seed markers. The [editable methodology diagram](src/figures/deltamamba_methodology.drawio) can be opened in draw.io.

## Reproduce from the public releases

The [reproduction guide](REPRODUCIBILITY.md) gives the full command sequence and mount layout.

1. Build sealed P12 and P19 artifacts from the public releases with the locked builder. Keep test outcomes in the offline directory. Compare the manifests and artifact hashes to [`DATA_LOCK.json`](protocols/DATA_LOCK.json).
2. Run the Phase 1 source and update schedule on Kaggle if you are conducting a new reproduction. For byte-locked follow-up, use the original source and final checkpoint bytes from the completed Phase 1 outputs.
3. Score Phase 1 locally after the three private prediction bundles are available. Run the Phase 2 notebook using the exact source receipts, then score its export offline.
4. Run the CPU diagnostic script against the Phase 1 and Phase 2 exports. Use the transplant notebook for matched inference, then score VAL first and test second offline.
5. Run the VAL threshold transport analysis with frozen per-record VAL predictions wherever coverage exists. Keep missing comparisons visible. Regenerate the figures from the evidence files.

| Component | Runtime or hardware |
| --- | --- |
| Release verification | Python 3.10+ standard library and Git |
| Data building and offline scoring | Python 3.10+ and NumPy. The receipt records the exact original NumPy version for each score. |
| Training and checkpoint inference | PyTorch with CUDA and deterministic FP32 settings. Original benchmark and Phase 2 launch used Kaggle T4 workers. Stage 2 used one T4 for inference. |
| Figures | Matplotlib and Pillow on CPU. The editable schematic uses diagrams.net. |

The repository contains aggregate tables, source code, and hash receipts. Patient files, labels, per-record predictions, and checkpoints stay in the external worktree. Dataset access and reuse are governed by the PhysioNet releases for [P12](https://physionet.org/content/challenge-2012/1.0.0/) and [P19](https://physionet.org/content/challenge-2019/1.0.0/). MIT applies to the original repository code.

<details>
<summary>Repository tree</summary>

```text
.
├── notebooks/
│   ├── Phase2_Kaggle.ipynb
│   └── Transplant_Kaggle.ipynb
├── protocols/
│   ├── ARTIFACT_CHECKSUMS.json
│   ├── DATA_LOCK.json
│   ├── lambda_lock.json
│   ├── phase1_targets.json
│   ├── phase2_protocol.json
│   └── transplant_protocol.json
├── results/
│   ├── blueprint/
│   │   ├── blueprint_number_lock.csv
│   │   ├── claims_to_evidence.csv
│   │   └── design_settings.csv
│   ├── figures/
│   │   ├── deltamamba_methodology_audit.json
│   │   ├── fig04_transplant.pdf
│   │   ├── fig04_transplant.png
│   │   ├── fig04_transplant_number_lock.csv
│   │   └── fig04_transplant_qa.json
│   ├── paper/
│   │   ├── characteristics_receipts.csv
│   │   ├── cohort_receipts.csv
│   │   ├── eligibility_receipts.csv
│   │   ├── method_receipts.csv
│   │   ├── number_ledger.csv
│   │   └── predictor_receipts.csv
│   ├── phase1/
│   │   ├── bootstrap_contrasts.csv
│   │   ├── compute_by_seed.csv
│   │   ├── compute_summary.csv
│   │   ├── compute_tables.tex
│   │   ├── decay_drift_by_seed.csv
│   │   ├── decay_drift_summary.csv
│   │   ├── density_by_seed.csv
│   │   ├── density_summary.csv
│   │   ├── diagnostics_tables.tex
│   │   ├── metrics_by_seed.csv
│   │   ├── metrics_summary.csv
│   │   ├── rate_swap_by_seed.csv
│   │   ├── rate_swap_summary.csv
│   │   ├── results_tables.tex
│   │   └── score_audit.json
│   ├── phase2/
│   │   ├── bootstrap_contrasts.csv
│   │   ├── contrasts.tex
│   │   ├── curvature.csv
│   │   ├── endpoints_by_seed.csv
│   │   ├── endpoints_summary.csv
│   │   ├── metrics_by_seed.csv
│   │   ├── metrics_summary.csv
│   │   ├── performance.tex
│   │   ├── phase2_score_audit.json
│   │   ├── scale_matching.csv
│   │   ├── updates.csv
│   │   ├── updates_summary.csv
│   │   ├── val_drift_by_seed.csv
│   │   └── val_drift_summary.csv
│   ├── stage1/
│   │   ├── clinical_workload_by_domain.csv
│   │   ├── clinical_workload_by_seed.csv
│   │   ├── clinical_workload_stream_macro.csv
│   │   ├── holm_phase1_bwt.csv
│   │   ├── p19_first_usable_hour_counts.csv
│   │   ├── p19_hour2_by_seed.csv
│   │   ├── p19_hour2_composite_contrasts.csv
│   │   ├── p19_hour2_summary.csv
│   │   ├── parameter_counts.csv
│   │   ├── schedule_value_summary.csv
│   │   ├── seq_ft_forgetting_by_seed.csv
│   │   ├── seq_ft_forgetting_summary.csv
│   │   ├── sgfc_high_lambda.csv
│   │   ├── transplant_checkpoint_receipts.csv
│   │   ├── transplant_timing_reference.csv
│   │   └── upgrade_audit.json
│   ├── stage2/
│   │   ├── test_descriptive/
│   │   │   ├── acquisition_bridge.csv
│   │   │   ├── anova_totals.csv
│   │   │   ├── cell_ap.csv
│   │   │   ├── effects.csv
│   │   │   └── score_audit.json
│   │   └── val/
│   │       ├── acquisition_bridge.csv
│   │       ├── anova_totals.csv
│   │       ├── cell_ap.csv
│   │       ├── effects.csv
│   │       └── score_audit.json
│   └── stage3c/
│       ├── clinical_workload_val_tuned.csv
│       ├── clinical_workload_val_tuned_audit.json
│       └── p19_raw_availability.json
├── src/
│   ├── diagnostics/
│   │   ├── clinical_workload_val_tuned.py
│   │   └── run_upgrades.py
│   ├── figures/
│   │   ├── deltamamba_methodology.drawio
│   │   ├── make_figures.py
│   │   └── stage3_evidence.py
│   ├── phase2/
│   │   ├── phase2_common.py
│   │   ├── phase2_run.py
│   │   ├── score_phase2.py
│   │   ├── test_phase2.py
│   │   └── test_phase2_score.py
│   ├── transplant/
│   │   ├── build_logit_references.py
│   │   ├── run_transplant.py
│   │   ├── score_transplant.py
│   │   ├── test_transplant.py
│   │   └── transplant_common.py
│   ├── build_datasets.py
│   ├── kaggle_launcher.py
│   ├── models.py
│   ├── score_results.py
│   └── train_eval.py
├── tools/
│   ├── prepare_reproduction.py
│   └── verify_release.py
├── .gitattributes
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── REPRODUCIBILITY.md
└── requirements.txt
```

</details>

## Citation

```bibtex
@misc{deltamamba_ehr_software,
  author = {{DeltaMamba-EHR Study Team}},
  title = {DeltaMamba-EHR continual ICU prediction audit},
  year = {2026},
  url = {https://github.com/xASR/deltamamba-ehr-continual-audit},
  howpublished = {Software and audited aggregate results}
}
```

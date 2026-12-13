Analysis code for the AMP-SCZ Release 4.0 study of PROMIS Sleep Disturbance item-level clusters, baseline clinical correlates, actigraphic characteristics and cluster stability at Month 2.

## Execution order

Run each script in the following order from the repository root:

```bash
python scripts/01_preprocess_promis_data.py
python scripts/02_baseline_promis_clustering.py
python scripts/03_sample_demographics.py
python scripts/04_cluster_characteristics.py
python scripts/05_clinical_cluster_comparisons.py
python scripts/06_preprocess_chr_actigraphy.py
python scripts/07_preprocess_hc_actigraphy.py
python scripts/08_actigraphy_60day_comparisons.py
python scripts/09_actigraphy_effect_sizes.py
python scripts/10_longitudinal_cluster_stability.py
```

| Script | Analysis | Dependencies |
| --- | --- | --- |
| 01 | CHR master dataset, PROMIS item scoring, baseline clinical measures, missingness and clustering inputs | Authorized source exports; modified PSYCHS input |
| 02 | Complete-case baseline K-means clustering, k = 2–5; validity metrics and plots | 01 |
| 03 | Overall baseline sample demographic table | 02; SOCDEM |
| 04 | Cluster-level descriptive demographic and clinical table, unadjusted omnibus tests and post-hoc tests | 01, 02 |
| 05 | Baseline clinical ANCOVAs, robust inference, diagnostic checks, contrasts and effect sizes | 01, 02 |
| 06 | CHR daily actigraphy reconstruction, legacy window summaries and QC outputs | 02; ACTIREC, PROMIS baseline, IEC, daily actigraphy files |
| 07 | Healthy control daily actigraphy reconstruction, legacy window summaries and QC outputs | ACTIREC, PROMIS baseline, IEC, daily actigraphy files |
| 08 | Pooled 60-day CHR and HC actigraphy features and group comparisons | 01, 02, 06, 07; SOCDEM |
| 09 | Partial eta-squared for the 60-day CHR actigraphy comparisons | 08 |
| 10 | Baseline-to-Month 2 K-means stability, k = 2 and 3 | 01 |

### Final actigraphy analysis

Scripts 06 and 07 retain the original date reconstruction and legacy window-summary code. Their **full reconstructed daily files**, not their selected 28-day or participant-level feature summaries, are inputs to script 08. Script 08 pools all usable days from day +1 through day +60 after baseline PROMIS; it requires at least 14 usable days, not necessarily consecutive. Eligibility, circular timing calculations, age/sex adjustment, HC3 inference, Holm correction and BH-FDR correction are preserved from the original code. The ten substantive outcomes constitute the FDR family; the two off-wrist QC outcomes are excluded.

Script 09 calculates partial eta-squared from conventional Type II ANCOVA sums of squares, with the same outcome-specific complete cases and age/sex adjustment as script 08. It checks outcome-specific sample sizes and robust omnibus p-values against the saved omnibus results when available. Off-wrist outcomes are not plotted.

## Manuscript output mapping

Paths in this table are relative to `PROMIS_PROJECT_ROOT`. Manuscript tables may require formatting or combining source tables; the scripts retain their original output filenames and statistical procedures.


The supplied analysis scripts were preserved, apart from portable path configuration, file naming, whitespace and selected documentation edits. All ten scripts passed Python syntax and structural equivalence checks after allowing only the documented path and docstring changes. Scripts 08 and 09 were additionally compared against their originals on synthetic data. This does not substitute for rerunning all scripts on the original authorized data and comparing manuscript results. See [VALIDATION.md](VALIDATION.md) for the validation scope and outstanding provenance checks.

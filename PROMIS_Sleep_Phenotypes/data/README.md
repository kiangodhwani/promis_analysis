# Required data (not distributed here)

Use the authorized AMP-SCZ Release 4.0 data from the same release as the original analysis. Keep all participant-level data and outputs outside version control.

## Tabular inputs

The source export names are defined in `../scripts/paths.py`. The `AMP_SCZ_<KEY>` environment variable overrides the corresponding default. Use the same source export, not another visit or a different release.

| Key | Required source |
| --- | --- |
| `PROMIS_BASELINE` | Baseline PROMIS Sleep Disturbance (sri01), also provides baseline assessment date for actigraphy |
| `PROMIS_MONTH2` | Month 2 PROMIS (sri01) |
| `PSYCHS_BASELINE` | Study-specific `modified_baseline_psychs.csv` with participant identifiers and `psychs_sips_p1` through `psychs_sips_p4`; upstream creation code not supplied |
| `NSIPR_BASELINE` | Baseline NSI-PR (ampscz_nsipr01) |
| `CDSS_BASELINE` | Baseline CDSS (clgry01) |
| `OASIS_BASELINE` | Baseline OASIS (oasis01) |
| `PSS_BASELINE` | Baseline PSS (pss01) |
| `SOFAS_BASELINE` | Baseline SOFAS (dsm_iv_es01) |
| `GFS_SOCIAL_BASELINE` | Baseline Global Functioning Social (gfs01) |
| `GFS_ROLE_BASELINE` | Baseline Global Functioning Role (gfs01) |
| `IEC` | Inclusion/exclusion criteria and CHR/HC group indicator (iec01) |
| `SOCDEM` | Sociodemographics (socdem01) |
| `ACTIREC` | Actigraphy recording manifest (actirec01) |

## Daily actigraphy files

Maintain the original release structure, including the directory names referenced by the `SUBMISSION_FOLDER_NAME` field in the manifest. The CHR and HC reconstruction scripts use the last component of this field and preserve the original release-specific fallback to `submission-81208`.

```text
release-4.0/
├── 81208/
│   ├── sri01/csv/...
│   ├── actirec01/csv/...
│   └── other instrument export directories
└── submission-81208/
    └── <participant_id>/
        └── actigraphy/
            └── ..._sleep_daily_YYYY-M-D-to-YYYY-M-D_dayXtoY.csv
```

The daily filenames encode the date range and study-day indices. Their structure is required for the existing date reconstruction logic. The scripts use `subjectkey` and `src_subject_id` as merge keys. Preserve both fields and the original source variable names.

Do not commit data, reconstructed daily records, participant-level analysis datasets, cluster assignment files, audit files, or generated results. The `work/` directory is ignored by Git.

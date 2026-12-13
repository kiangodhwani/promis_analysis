# =============================================================================
# AMP-SCZ HEALTHY CONTROL ACTIGRAPHY PREPROCESSING
# =============================================================================
#
# Purpose:
#   Build an HC actigraphy dataset using the SAME preprocessing/QC rules
#   used for the CHR actigraphy analysis.
#
# Healthy controls:
#   chrcrit_part == 2
#
# Legacy feature-summary window (not the final 60-day analysis):
#   days +1 through +28 relative to baseline PROMIS
#
# Usable sleep day:
#   data_availability > 0
#   off_wrist < 1440 minutes
#   sleep duration non-missing
#
# Participant eligibility:
#   >=14 usable sleep days
#
# Output directory:
#   hc_actigraphy_feature_set/
#
# =============================================================================


from pathlib import Path
from paths import PROJECT_ROOT, RELEASE_DATA_ROOT, input_path
import re

import numpy as np
import pandas as pd


# =============================================================================
# 1. PATHS
# =============================================================================

ROOT = PROJECT_ROOT

RELEASE_ROOT = RELEASE_DATA_ROOT


ACTIREC_PATH = input_path("ACTIREC")


PROMIS_BASELINE_PATH = input_path("PROMIS_BASELINE")


IEC_PATH = input_path("IEC")


OUTPUT_ROOT = (
    ROOT
    / "hc_actigraphy_feature_set"
)

DAILY_DIR = (
    OUTPUT_ROOT
    / "daily"
)

TABLE_DIR = (
    OUTPUT_ROOT
    / "tables"
)

QC_DIR = (
    OUTPUT_ROOT
    / "qc"
)


for folder in [
    OUTPUT_ROOT,
    DAILY_DIR,
    TABLE_DIR,
    QC_DIR,
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )


# =============================================================================
# 2. SETTINGS
# =============================================================================

ID_COLS = [
    "subjectkey",
    "src_subject_id",
]


WINDOW_MIN_DAY = 1
WINDOW_MAX_DAY = 28

MIN_USABLE_DAYS = 14


DAILY_FEATURES = [
    "sleep_onset_from6pm (hrs)",
    "wake_time_from6pm (hrs)",
    "sleep_duration (hrs)",
    "off_wrist (mins)",
    "sleep_immobility (%)",
    "wake_activity (%)",
    "data_availability",
]


REQUIRED_DAILY_COLS = [
    "study_day",
    "weekday",
] + DAILY_FEATURES


# =============================================================================
# 3. FILENAME PATTERN
# =============================================================================

SLEEP_DAILY_PATTERN = re.compile(
    r"_sleep_daily_"
    r"(?P<start_year>\d{4})-"
    r"(?P<start_month>\d{1,2})-"
    r"(?P<start_day>\d{1,2})"
    r"-to-"
    r"(?P<end_year>\d{4})-"
    r"(?P<end_month>\d{1,2})-"
    r"(?P<end_day>\d{1,2})"
    r"_day(?P<study_start>\d+)"
    r"to(?P<study_end>\d+)"
    r"\.csv$",
    flags=re.IGNORECASE,
)


# =============================================================================
# 4. HELPERS
# =============================================================================

def parse_date(series):

    return pd.to_datetime(
        series,
        errors="coerce"
    )


def ensure_columns(
    df,
    cols,
    label
):

    missing = [
        col
        for col in cols
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{label} missing columns:\n{missing}"
        )


def parse_sleep_daily_filename(path):

    match = (
        SLEEP_DAILY_PATTERN
        .search(
            path.name
        )
    )

    if match is None:
        return None

    g = match.groupdict()

    return {
        "filename_start_date":
            pd.Timestamp(
                year=int(g["start_year"]),
                month=int(g["start_month"]),
                day=int(g["start_day"]),
            ),
        "filename_end_date":
            pd.Timestamp(
                year=int(g["end_year"]),
                month=int(g["end_month"]),
                day=int(g["end_day"]),
            ),
        "filename_study_day_start":
            int(
                g["study_start"]
            ),
        "filename_study_day_end":
            int(
                g["study_end"]
            ),
    }


def submission_root_from_row(row):

    raw = row.get(
        "SUBMISSION_FOLDER_NAME",
        np.nan
    )

    if pd.isna(raw):
        return None

    submission_name = (
        Path(
            str(raw)
        )
        .name
    )

    return (
        RELEASE_ROOT
        / submission_name
    )


def find_sleep_daily_files(row):

    src_id = str(
        row[
            "src_subject_id"
        ]
    )

    candidates = []


    submission_root = (
        submission_root_from_row(
            row
        )
    )


    if submission_root is not None:

        participant_actigraphy = (
            submission_root
            / src_id
            / "actigraphy"
        )


        if participant_actigraphy.exists():

            candidates.extend(
                participant_actigraphy.rglob(
                    "*sleep_daily*.csv"
                )
            )


    # Release-specific fallback for incomplete manifest paths

    fallback = (
        RELEASE_ROOT
        / "submission-81208"
        / src_id
        / "actigraphy"
    )


    if fallback.exists():

        candidates.extend(
            fallback.rglob(
                "*sleep_daily*.csv"
            )
        )


    return sorted(
        {
            Path(x).resolve()
            for x in candidates
        },
        key=lambda x: str(x)
    )


def load_one_daily_file(
    path,
    subjectkey,
    src_subject_id,
    baseline_date
):

    metadata = (
        parse_sleep_daily_filename(
            path
        )
    )


    if metadata is None:

        return None, {
            "subjectkey":
                subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path":
                str(path),
            "status":
                "filename_parse_failed",
        }


    try:

        df = pd.read_csv(
            path
        )

    except Exception as exc:

        return None, {
            "subjectkey":
                subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path":
                str(path),
            "status":
                f"read_failed: {exc}",
        }


    missing_cols = [
        col
        for col in REQUIRED_DAILY_COLS
        if col not in df.columns
    ]


    if missing_cols:

        return None, {
            "subjectkey":
                subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path":
                str(path),
            "status":
                (
                    "missing_columns: "
                    + ", ".join(
                        missing_cols
                    )
                ),
        }


    df = df.copy()


    df[
        "study_day"
    ] = pd.to_numeric(
        df[
            "study_day"
        ],
        errors="coerce"
    )


    for feature in DAILY_FEATURES:

        df[
            feature
        ] = pd.to_numeric(
            df[
                feature
            ],
            errors="coerce"
        )


    df = (
        df
        .dropna(
            subset=[
                "study_day"
            ]
        )
        .copy()
    )


    file_start = (
        metadata[
            "filename_start_date"
        ]
    )


    study_start = (
        metadata[
            "filename_study_day_start"
        ]
    )


    df[
        "calendar_date"
    ] = (
        file_start
        + pd.to_timedelta(
            df[
                "study_day"
            ]
            - study_start,
            unit="D"
        )
    )


    df[
        "baseline_promis_date"
    ] = baseline_date


    df[
        "days_from_baseline"
    ] = (
        df[
            "calendar_date"
        ]
        - baseline_date
    ).dt.days


    df[
        "subjectkey"
    ] = subjectkey


    df[
        "src_subject_id"
    ] = src_subject_id


    df[
        "source_file"
    ] = str(
        path
    )


    return df, {
        "subjectkey":
            subjectkey,
        "src_subject_id":
            src_subject_id,
        "file_path":
            str(path),
        "status":
            "loaded",
        "n_rows":
            len(df),
    }


# =============================================================================
# 5. CIRCULAR STATISTICS
# =============================================================================

def circular_mean_hours(
    values,
    period=24.0
):

    values = (
        pd.Series(
            values
        )
        .dropna()
        .astype(float)
    )


    if len(values) == 0:
        return np.nan


    angles = (
        values.to_numpy()
        / period
        * 2
        * np.pi
    )


    mean_sin = np.mean(
        np.sin(
            angles
        )
    )

    mean_cos = np.mean(
        np.cos(
            angles
        )
    )


    angle = np.arctan2(
        mean_sin,
        mean_cos
    )


    if angle < 0:

        angle += (
            2
            * np.pi
        )


    return (
        angle
        / (
            2
            * np.pi
        )
        * period
    )


def circular_sd_hours(
    values,
    period=24.0
):

    values = (
        pd.Series(
            values
        )
        .dropna()
        .astype(float)
    )


    if len(values) < 2:
        return np.nan


    angles = (
        values.to_numpy()
        / period
        * 2
        * np.pi
    )


    mean_sin = np.mean(
        np.sin(
            angles
        )
    )

    mean_cos = np.mean(
        np.cos(
            angles
        )
    )


    r = np.sqrt(
        mean_sin ** 2
        + mean_cos ** 2
    )


    r = np.clip(
        r,
        1e-12,
        1.0
    )


    circular_sd_radians = np.sqrt(
        -2
        * np.log(
            r
        )
    )


    return (
        circular_sd_radians
        / (
            2
            * np.pi
        )
        * period
    )


# =============================================================================
# 6. LOAD SOURCE TABLES
# =============================================================================

print(
    "\nLoading actigraphy manifest..."
)


actirec = pd.read_csv(
    ACTIREC_PATH,
    low_memory=False
)


print(
    "Loading baseline PROMIS..."
)


promis = pd.read_csv(
    PROMIS_BASELINE_PATH,
    low_memory=False
)


print(
    "Loading IEC phenotype file..."
)


iec = pd.read_csv(
    IEC_PATH,
    low_memory=False
)


# =============================================================================
# 7. HEALTHY CONTROL IDS
# =============================================================================

ensure_columns(
    iec,
    ID_COLS
    + [
        "chrcrit_part"
    ],
    "IEC"
)


iec[
    "chrcrit_part"
] = pd.to_numeric(
    iec[
        "chrcrit_part"
    ],
    errors="coerce"
)


hc_ids = (
    iec.loc[
        iec[
            "chrcrit_part"
        ]
        == 2,
        ID_COLS
    ]
    .drop_duplicates()
    .copy()
)


print(
    "\nHealthy controls in IEC:",
    len(hc_ids)
)


# =============================================================================
# 8. PREPARE BASELINE PROMIS DATE
# =============================================================================

ensure_columns(
    promis,
    ID_COLS
    + [
        "interview_date"
    ],
    "Baseline PROMIS"
)


promis = (
    promis[
        ID_COLS
        + [
            "interview_date"
        ]
    ]
    .copy()
)


promis[
    "baseline_promis_date"
] = parse_date(
    promis[
        "interview_date"
    ]
)


promis = promis.drop(
    columns=[
        "interview_date"
    ]
)


promis = (
    promis
    .drop_duplicates(
        subset=ID_COLS,
        keep="first"
    )
)


# Keep HC only

promis = promis.merge(
    hc_ids,
    on=ID_COLS,
    how="inner",
    validate="one_to_one"
)


# =============================================================================
# 9. FILTER ACTIGRAPHY MANIFEST TO HC
# =============================================================================

actirec = actirec.merge(
    hc_ids,
    on=ID_COLS,
    how="inner",
    validate="many_to_one"
)


# Attach baseline PROMIS date

actirec = actirec.merge(
    promis,
    on=ID_COLS,
    how="left",
    validate="many_to_one"
)


print(
    "HC actigraphy manifest rows:",
    len(actirec)
)


# =============================================================================
# 10. DISCOVER + RECONSTRUCT FILES
# =============================================================================

daily_parts = []

discovery_rows = []

file_qc_rows = []


print(
    "\nDiscovering HC actigraphy files..."
)


for _, row in actirec.iterrows():

    subjectkey = (
        row[
            "subjectkey"
        ]
    )

    src_id = (
        row[
            "src_subject_id"
        ]
    )

    baseline_date = (
        row[
            "baseline_promis_date"
        ]
    )


    files = (
        find_sleep_daily_files(
            row
        )
    )


    discovery_rows.append({
        "subjectkey":
            subjectkey,
        "src_subject_id":
            src_id,
        "baseline_promis_date":
            baseline_date,
        "n_sleep_daily_files_found":
            len(files),
        "sleep_daily_files":
            " | ".join(
                str(x)
                for x in files
            ),
    })


    if len(files) == 0:
        continue


    if pd.isna(
        baseline_date
    ):

        for path in files:

            file_qc_rows.append({
                "subjectkey":
                    subjectkey,
                "src_subject_id":
                    src_id,
                "file_path":
                    str(path),
                "status":
                    "missing_baseline_promis_date",
            })

        continue


    for path in files:

        part, qc = (
            load_one_daily_file(
                path=path,
                subjectkey=
                    subjectkey,
                src_subject_id=
                    src_id,
                baseline_date=
                    baseline_date,
            )
        )


        file_qc_rows.append(
            qc
        )


        if part is not None:

            daily_parts.append(
                part
            )


# =============================================================================
# 11. SAVE DISCOVERY QC
# =============================================================================

discovery = pd.DataFrame(
    discovery_rows
)


discovery.to_csv(
    QC_DIR
    / "hc_actigraphy_file_discovery.csv",
    index=False
)


file_qc = pd.DataFrame(
    file_qc_rows
)


file_qc.to_csv(
    QC_DIR
    / "hc_actigraphy_file_reconstruction_qc.csv",
    index=False
)


# =============================================================================
# 12. COMBINE DAILY DATA
# =============================================================================

if len(
    daily_parts
) == 0:

    raise RuntimeError(
        "No HC daily actigraphy files successfully loaded."
    )


daily = pd.concat(
    daily_parts,
    ignore_index=True
)


# Deduplicate same participant/date
# Keep highest data availability

daily = daily.sort_values(
    by=[
        "subjectkey",
        "src_subject_id",
        "calendar_date",
        "data_availability",
        "source_file",
    ],
    ascending=[
        True,
        True,
        True,
        False,
        True,
    ],
    na_position="last"
)


daily = (
    daily
    .drop_duplicates(
        subset=
            ID_COLS
            + [
                "calendar_date"
            ],
        keep="first"
    )
    .reset_index(
        drop=True
    )
)


daily.to_csv(
    DAILY_DIR
    / "hc_actigraphy_daily_reconstructed_dates.csv",
    index=False
)


print(
    "\nHC participants with reconstructed daily actigraphy:",
    daily[
        ID_COLS
    ]
    .drop_duplicates()
    .shape[0]
)


# =============================================================================
# 13. EXACT SAME ANALYSIS WINDOW AS CHR
# =============================================================================

act = daily.loc[
    daily[
        "days_from_baseline"
    ].between(
        WINDOW_MIN_DAY,
        WINDOW_MAX_DAY,
        inclusive="both"
    )
].copy()


# =============================================================================
# 14. EXACT SAME USABLE-DAY RULE
# =============================================================================

act[
    "usable_sleep_day"
] = (
    (
        act[
            "data_availability"
        ]
        .fillna(0)
        > 0
    )
    &
    (
        act[
            "off_wrist (mins)"
        ]
        .fillna(1440)
        < 1440
    )
    &
    (
        act[
            "sleep_duration (hrs)"
        ]
        .notna()
    )
)


# =============================================================================
# 15. COUNT USABLE DAYS
# =============================================================================

usable_counts = (
    act
    .groupby(
        ID_COLS,
        as_index=False
    )[
        "usable_sleep_day"
    ]
    .sum()
    .rename(
        columns={
            "usable_sleep_day":
                "usable_sleep_days"
        }
    )
)


usable_counts[
    "eligible_14plus"
] = (
    usable_counts[
        "usable_sleep_days"
    ]
    >= MIN_USABLE_DAYS
)


print(
    "\nHC participants with >=14 usable days:",
    int(
        usable_counts[
            "eligible_14plus"
        ]
        .sum()
    )
)


# =============================================================================
# 16. KEEP ELIGIBLE PARTICIPANTS + USABLE DAYS
# =============================================================================

eligible_ids = (
    usable_counts.loc[
        usable_counts[
            "eligible_14plus"
        ],
        ID_COLS
    ]
    .copy()
)


usable = (
    act
    .merge(
        eligible_ids,
        on=ID_COLS,
        how="inner"
    )
    .loc[
        lambda x:
            x[
                "usable_sleep_day"
            ]
    ]
    .copy()
)


# =============================================================================
# 17. BUILD PARTICIPANT-LEVEL FEATURES
# =============================================================================

participant_rows = []


for ids, group in usable.groupby(
    ID_COLS
):

    subjectkey = ids[0]

    src_subject_id = ids[1]


    row = {
        "subjectkey":
            subjectkey,
        "src_subject_id":
            src_subject_id,
        "phenotype":
            "HC",
        "usable_sleep_days":
            len(group),
        # ----------------------------------------------------------
        # Mean actigraphy
        # ----------------------------------------------------------
        "sleep_duration_mean":
            group[
                "sleep_duration (hrs)"
            ].mean(),
        "sleep_onset_mean":
            circular_mean_hours(
                group[
                    "sleep_onset_from6pm (hrs)"
                ]
            ),
        "wake_time_mean":
            circular_mean_hours(
                group[
                    "wake_time_from6pm (hrs)"
                ]
            ),
        "sleep_immobility_mean":
            group[
                "sleep_immobility (%)"
            ].mean(),
        "wake_activity_mean":
            group[
                "wake_activity (%)"
            ].mean(),
        # ----------------------------------------------------------
        # Variability
        # ----------------------------------------------------------
        "sleep_duration_sd":
            group[
                "sleep_duration (hrs)"
            ].std(
                ddof=1
            ),
        "sleep_onset_sd":
            circular_sd_hours(
                group[
                    "sleep_onset_from6pm (hrs)"
                ]
            ),
        "wake_time_sd":
            circular_sd_hours(
                group[
                    "wake_time_from6pm (hrs)"
                ]
            ),
        "sleep_immobility_sd":
            group[
                "sleep_immobility (%)"
            ].std(
                ddof=1
            ),
        "wake_activity_sd":
            group[
                "wake_activity (%)"
            ].std(
                ddof=1
            ),
        # ----------------------------------------------------------
        # QC
        # ----------------------------------------------------------
        "off_wrist_mean":
            group[
                "off_wrist (mins)"
            ].mean(),
        "off_wrist_sd":
            group[
                "off_wrist (mins)"
            ].std(
                ddof=1
            ),
        "data_availability_mean":
            group[
                "data_availability"
            ].mean(),
    }


    participant_rows.append(
        row
    )


features = pd.DataFrame(
    participant_rows
)


# =============================================================================
# 18. SAVE HC FEATURE DATASET
# =============================================================================

features.to_csv(
    TABLE_DIR
    / "hc_participant_actigraphy_features.csv",
    index=False
)


usable_counts.to_csv(
    QC_DIR
    / "hc_usable_day_counts.csv",
    index=False
)


usable.to_csv(
    DAILY_DIR
    / "hc_actigraphy_daily_usable_days.csv",
    index=False
)


# =============================================================================
# 19. COVERAGE SUMMARY
# =============================================================================

coverage_summary = pd.DataFrame({
    "metric": [
        "HC participants in IEC",
        "HCs with any actigraphy file",
        "HCs with reconstructed daily actigraphy",
        "HCs with any data in +1 to +28",
        "HCs with >=14 usable days in +1 to +28",
    ],
    "n": [
        len(
            hc_ids
        ),
        discovery.loc[
            discovery[
                "n_sleep_daily_files_found"
            ]
            > 0,
            ID_COLS
        ]
        .drop_duplicates()
        .shape[0],
        daily[
            ID_COLS
        ]
        .drop_duplicates()
        .shape[0],
        act[
            ID_COLS
        ]
        .drop_duplicates()
        .shape[0],
        len(
            eligible_ids
        ),
    ]
})


coverage_summary.to_csv(
    QC_DIR
    / "hc_actigraphy_coverage_summary.csv",
    index=False
)


# =============================================================================
# 20. TERMINAL SUMMARY
# =============================================================================

print(
    "\n"
    + "=" * 80
)


print(
    "HC ACTIGRAPHY PREPROCESSING COMPLETE"
)


print(
    "=" * 80
)


print(
    "\n"
    + coverage_summary.to_string(
        index=False
    )
)


print(
    "\nParticipant-level HC feature dataset:"
)


print(
    TABLE_DIR
    / "hc_participant_actigraphy_features.csv"
)

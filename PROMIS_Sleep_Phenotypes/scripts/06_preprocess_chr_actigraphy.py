"""
AMP-SCZ ACTIGRAPHY FEATURE-SET CONSTRUCTION
===========================================

Purpose
-------
Construct participant-level actigraphy features aligned to each participant's
baseline PROMIS sleep assessment.

Legacy window-selection rule (not used for the final 60-day analysis):
1. Prefer 28 calendar days BEFORE baseline PROMIS, if that period is available.
2. Otherwise use 14 calendar days BEFORE baseline PROMIS, if available.
3. Otherwise use 28 calendar days AFTER baseline PROMIS, if available.
4. If none of those complete calendar windows are present, retain the participant
   with window_status = "insufficient_window" so missingness can be inspected.

IMPORTANT
---------
This script DOES NOT run ANCOVAs.
It builds:
    A) a reconstructed day-level actigraphy dataset
    B) a participant-level actigraphy feature dataset
    C) QC / coverage tables
    D) a merged k=3 cluster + actigraphy dataset

The daily sleep files contain integer study_day values rather than calendar
dates. Calendar dates are reconstructed from the filename, e.g.:

    ..._2023-7-20-to-2023-12-16_day43to192.csv

means:
    study_day 43 -> 2023-07-20
    study_day 44 -> 2023-07-21
    ...

Thus:
    calendar_date =
        filename_start_date + (study_day - filename_start_study_day)

The reconstructed dates are then aligned to baseline PROMIS interview_date.

No participant is excluded based on wear quality here. Instead, QC variables
(number of rows, valid days, mean data availability, off-wrist time, etc.) are
saved so a defensible quality threshold can be chosen BEFORE the ANCOVAs.
"""

from pathlib import Path
from paths import PROJECT_ROOT, RELEASE_DATA_ROOT, input_path
import re
import warnings

import numpy as np
import pandas as pd


# =============================================================================
# 1. PATHS
# =============================================================================

RELEASE_ROOT = RELEASE_DATA_ROOT

ACTIREC_PATH = input_path("ACTIREC")

PROMIS_BASELINE_PATH = input_path("PROMIS_BASELINE")

IEC_PATH = input_path("IEC")

K3_ASSIGNMENTS_PATH = PROJECT_ROOT / "promis_clustering_results/k3/tables/k3_cluster_assignments.csv"

OUTPUT_ROOT = PROJECT_ROOT / "actigraphy_feature_set"

DAILY_DIR = OUTPUT_ROOT / "daily"
TABLE_DIR = OUTPUT_ROOT / "tables"
QC_DIR = OUTPUT_ROOT / "qc"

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
# 2. CONSTANTS
# =============================================================================

ID_COLS = [
    "subjectkey",
    "src_subject_id",
]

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

# Filename example:
# EXAMPLE-actigraphy_sleep_daily_2023-7-20-to-2023-12-16_day43to192.csv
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
# 3. HELPERS
# =============================================================================

def parse_date(series):
    """Parse dates while tolerating MM/DD/YYYY and ISO-like values."""
    return pd.to_datetime(
        series,
        errors="coerce"
    )


def ensure_columns(df, cols, label):
    missing = [
        c for c in cols
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{label} is missing required columns:\n"
            f"{missing}"
        )


def parse_sleep_daily_filename(path):
    """
    Extract calendar start/end dates and study-day start/end from filename.
    """
    match = SLEEP_DAILY_PATTERN.search(
        path.name
    )

    if match is None:
        return None

    g = match.groupdict()

    start_date = pd.Timestamp(
        year=int(g["start_year"]),
        month=int(g["start_month"]),
        day=int(g["start_day"]),
    )

    end_date = pd.Timestamp(
        year=int(g["end_year"]),
        month=int(g["end_month"]),
        day=int(g["end_day"]),
    )

    return {
        "filename_start_date": start_date,
        "filename_end_date": end_date,
        "filename_study_day_start":
            int(g["study_start"]),
        "filename_study_day_end":
            int(g["study_end"]),
    }


def submission_root_from_row(row):
    """
    Convert e.g.
        collection-3705/submission-81208
    into
        <release_root>/submission-81208

    We use the final path component because that is how the files are physically
    arranged in the current release.
    """
    raw = row.get(
        "SUBMISSION_FOLDER_NAME",
        np.nan
    )

    if pd.isna(raw):
        return None

    submission_name = Path(
        str(raw)
    ).name

    return (
        RELEASE_ROOT
        / submission_name
    )


def find_sleep_daily_files(row):
    """
    Recursively find all sleep_daily CSVs for one participant.
    """
    src_id = str(
        row["src_subject_id"]
    )

    submission_root = (
        submission_root_from_row(
            row
        )
    )

    candidates = []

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

    # Safe fallback for current release if manifest path is incomplete.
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

    # Deduplicate + deterministic ordering.
    unique = sorted(
        {
            Path(x).resolve()
            for x in candidates
        },
        key=lambda x: str(x)
    )

    return unique


def load_one_daily_file(
    path,
    subjectkey,
    src_subject_id,
    baseline_date,
):
    """
    Read one sleep_daily file and reconstruct a calendar date for every row.
    """
    metadata = (
        parse_sleep_daily_filename(
            path
        )
    )

    if metadata is None:
        return None, {
            "subjectkey": subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path": str(path),
            "status":
                "filename_parse_failed",
        }

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return None, {
            "subjectkey": subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path": str(path),
            "status":
                f"read_failed: {exc}",
        }

    missing_cols = [
        c for c in REQUIRED_DAILY_COLS
        if c not in df.columns
    ]

    if missing_cols:
        return None, {
            "subjectkey": subjectkey,
            "src_subject_id":
                src_subject_id,
            "file_path": str(path),
            "status":
                "missing_columns: "
                + ", ".join(missing_cols),
        }

    df = df.copy()

    df["study_day"] = pd.to_numeric(
        df["study_day"],
        errors="coerce"
    )

    for feature in DAILY_FEATURES:
        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

    df = df.dropna(
        subset=["study_day"]
    ).copy()

    study_start = (
        metadata[
            "filename_study_day_start"
        ]
    )

    file_start = (
        metadata[
            "filename_start_date"
        ]
    )

    df["calendar_date"] = (
        file_start
        + pd.to_timedelta(
            df["study_day"]
            - study_start,
            unit="D"
        )
    )

    df["baseline_promis_date"] = (
        baseline_date
    )

    df["days_from_baseline"] = (
        df["calendar_date"]
        - baseline_date
    ).dt.days

    df["subjectkey"] = (
        subjectkey
    )

    df["src_subject_id"] = (
        src_subject_id
    )

    df["source_file"] = str(
        path
    )

    for key, value in (
        metadata.items()
    ):
        df[key] = value

    # ---------------------------------------------------------------------
    # Validate filename mapping.
    # ---------------------------------------------------------------------

    observed_min_study = int(
        df["study_day"].min()
    )

    observed_max_study = int(
        df["study_day"].max()
    )

    observed_min_date = (
        df["calendar_date"].min()
    )

    observed_max_date = (
        df["calendar_date"].max()
    )

    expected_span_days = (
        metadata[
            "filename_end_date"
        ]
        - metadata[
            "filename_start_date"
        ]
    ).days

    expected_study_span = (
        metadata[
            "filename_study_day_end"
        ]
        - metadata[
            "filename_study_day_start"
        ]
    )

    filename_span_consistent = (
        expected_span_days
        == expected_study_span
    )

    # The observed rows can be a subset, so only require them to fall inside
    # the filename-declared range.
    observed_within_declared_range = (
        observed_min_study
        >= metadata[
            "filename_study_day_start"
        ]
        and observed_max_study
        <= metadata[
            "filename_study_day_end"
        ]
        and observed_min_date
        >= metadata[
            "filename_start_date"
        ]
        and observed_max_date
        <= metadata[
            "filename_end_date"
        ]
    )

    qc = {
        "subjectkey": subjectkey,
        "src_subject_id":
            src_subject_id,
        "file_path": str(path),
        "status": "loaded",
        "n_rows": len(df),
        "observed_study_day_min":
            observed_min_study,
        "observed_study_day_max":
            observed_max_study,
        "observed_calendar_date_min":
            observed_min_date,
        "observed_calendar_date_max":
            observed_max_date,
        "filename_span_consistent":
            filename_span_consistent,
        "observed_within_declared_range":
            observed_within_declared_range,
    }

    return df, qc


def calendar_window_available(
    participant_daily,
    lower,
    upper,
):
    """
    Determine whether every expected calendar date in [lower, upper] is present
    as a row in the reconstructed daily file.

    This tests calendar coverage only. It does NOT require every actigraphy
    feature to be nonmissing. Feature-level valid-day counts are saved later.
    """
    expected = pd.date_range(
        lower,
        upper,
        freq="D"
    )

    observed = pd.DatetimeIndex(
        participant_daily[
            "calendar_date"
        ]
        .dropna()
        .dt.normalize()
        .unique()
    )

    return expected.isin(
        observed
    ).all()


def choose_window(
    participant_daily,
    baseline_date,
):
    """
    Apply the agreed hierarchy:
        28d pre -> 14d pre -> 28d post.

    Baseline day itself is excluded from the pre windows and included as day 0
    in the post window.

    Definitions:
        28d pre: baseline - 28 through baseline - 1
        14d pre: baseline - 14 through baseline - 1
        28d post: baseline through baseline + 27
    """
    candidates = [
        (
            "28d_pre",
            baseline_date
            - pd.Timedelta(days=28),
            baseline_date
            - pd.Timedelta(days=1),
        ),
        (
            "14d_pre",
            baseline_date
            - pd.Timedelta(days=14),
            baseline_date
            - pd.Timedelta(days=1),
        ),
        (
            "28d_post",
            baseline_date,
            baseline_date
            + pd.Timedelta(days=27),
        ),
    ]

    for name, start, end in candidates:
        if calendar_window_available(
            participant_daily,
            start,
            end,
        ):
            subset = (
                participant_daily[
                    (
                        participant_daily[
                            "calendar_date"
                        ] >= start
                    )
                    & (
                        participant_daily[
                            "calendar_date"
                        ] <= end
                    )
                ]
                .copy()
            )

            return (
                name,
                start,
                end,
                subset,
            )

    return (
        "insufficient_window",
        pd.NaT,
        pd.NaT,
        participant_daily.iloc[
            0:0
        ].copy(),
    )


def circular_mean_hours(
    values,
    period=24.0,
):
    """
    Circular mean for clock-like hour variables.

    This is preferable to an arithmetic mean for sleep onset / wake timing.
    Example: 23:30 and 00:30 should average to ~00:00, not 12:00.

    sleep_onset_from6pm and wake_time_from6pm are expected to be hour offsets
    on a 24-hour cycle, so the same circular treatment applies.
    """
    values = pd.Series(
        values
    ).dropna().astype(float)

    if len(values) == 0:
        return np.nan

    angles = (
        values.to_numpy()
        / period
        * 2
        * np.pi
    )

    mean_sin = np.mean(
        np.sin(angles)
    )

    mean_cos = np.mean(
        np.cos(angles)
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
    period=24.0,
):
    """
    Circular SD expressed approximately in hours.
    """
    values = pd.Series(
        values
    ).dropna().astype(float)

    if len(values) < 2:
        return np.nan

    angles = (
        values.to_numpy()
        / period
        * 2
        * np.pi
    )

    mean_sin = np.mean(
        np.sin(angles)
    )

    mean_cos = np.mean(
        np.cos(angles)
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
        * np.log(r)
    )

    return (
        circular_sd_radians
        / (
            2
            * np.pi
        )
        * period
    )


def summarize_selected_window(
    selected,
    subjectkey,
    src_subject_id,
    baseline_date,
    window_name,
    window_start,
    window_end,
):
    """
    Summarize one participant's selected window.

    Means are produced for the original daily features.
    SDs are additionally produced because intra-individual variability /
    regularity may itself be informative.
    """
    out = {
        "subjectkey":
            subjectkey,
        "src_subject_id":
            src_subject_id,
        "baseline_promis_date":
            baseline_date,
        "window_type":
            window_name,
        "window_start":
            window_start,
        "window_end":
            window_end,
        "n_calendar_rows":
            len(selected),
    }

    if len(selected) == 0:
        return out

    # ---------------------------------------------------------------------
    # Clock-like variables: circular mean + circular SD.
    # ---------------------------------------------------------------------

    for feature, prefix in [
        (
            "sleep_onset_from6pm (hrs)",
            "sleep_onset_from6pm_hrs",
        ),
        (
            "wake_time_from6pm (hrs)",
            "wake_time_from6pm_hrs",
        ),
    ]:
        out[
            f"{prefix}_mean"
        ] = circular_mean_hours(
            selected[feature]
        )

        out[
            f"{prefix}_sd"
        ] = circular_sd_hours(
            selected[feature]
        )

        out[
            f"{prefix}_valid_days"
        ] = int(
            selected[
                feature
            ].notna().sum()
        )

    # ---------------------------------------------------------------------
    # Linear features: arithmetic means + SDs.
    # ---------------------------------------------------------------------

    linear_features = {
        "sleep_duration (hrs)":
            "sleep_duration_hrs",
        "off_wrist (mins)":
            "off_wrist_mins",
        "sleep_immobility (%)":
            "sleep_immobility_pct",
        "wake_activity (%)":
            "wake_activity_pct",
        "data_availability":
            "data_availability",
    }

    for feature, prefix in (
        linear_features.items()
    ):
        vals = pd.to_numeric(
            selected[feature],
            errors="coerce"
        )

        out[
            f"{prefix}_mean"
        ] = vals.mean()

        out[
            f"{prefix}_sd"
        ] = vals.std(
            ddof=1
        )

        out[
            f"{prefix}_valid_days"
        ] = int(
            vals.notna().sum()
        )

    # ---------------------------------------------------------------------
    # Additional useful QC summaries.
    # ---------------------------------------------------------------------

    out[
        "days_with_any_sleep_measure"
    ] = int(
        selected[
            [
                "sleep_onset_from6pm (hrs)",
                "wake_time_from6pm (hrs)",
                "sleep_duration (hrs)",
                "sleep_immobility (%)",
                "wake_activity (%)",
            ]
        ]
        .notna()
        .any(axis=1)
        .sum()
    )

    out[
        "days_with_positive_data_availability"
    ] = int(
        (
            selected[
                "data_availability"
            ]
            .fillna(0)
            > 0
        ).sum()
    )

    out[
        "days_with_less_than_full_off_wrist"
    ] = int(
        (
            selected[
                "off_wrist (mins)"
            ]
            .fillna(1440)
            < 1440
        ).sum()
    )

    return out


# =============================================================================
# 4. LOAD MANIFEST + BASELINE PROMIS
# =============================================================================

print(
    "\nLoading actigraphy manifest..."
)

actirec = pd.read_csv(
    ACTIREC_PATH,
    low_memory=False
)

ensure_columns(
    actirec,
    ID_COLS
    + [
        "interview_date",
        "start_date",
        "end_date",
        "SUBMISSION_FOLDER_NAME",
    ],
    "actirec01",
)

print(
    f"Actigraphy manifest rows: "
    f"{len(actirec)}"
)

print(
    "\nLoading baseline PROMIS..."
)

promis = pd.read_csv(
    PROMIS_BASELINE_PATH,
    low_memory=False
)

ensure_columns(
    promis,
    ID_COLS
    + [
        "interview_date",
    ],
    "baseline PROMIS",
)

promis = (
    promis[
        ID_COLS
        + [
            "interview_date",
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

# One baseline date per participant.
date_counts = (
    promis
    .groupby(
        ID_COLS,
        dropna=False
    )[
        "baseline_promis_date"
    ]
    .nunique(
        dropna=True
    )
)

conflicts = (
    date_counts[
        date_counts > 1
    ]
)

if len(conflicts) > 0:
    raise ValueError(
        "Some participants have multiple distinct "
        "baseline PROMIS dates. Inspect before proceeding."
    )

promis = (
    promis
    .drop_duplicates(
        subset=ID_COLS,
        keep="first"
    )
)

print(
    f"Unique baseline PROMIS participants: "
    f"{len(promis)}"
)


# =============================================================================
# 5. LOAD CHR PARTICIPANT LIST AND FILTER TO CHR ONLY
# =============================================================================

print(
    "\nLoading IEC participant-status file..."
)

iec = pd.read_csv(
    IEC_PATH,
    low_memory=False
)

ensure_columns(
    iec,
    ID_COLS + ["chrcrit_part"],
    "IEC",
)

iec["chrcrit_part"] = pd.to_numeric(
    iec["chrcrit_part"],
    errors="coerce"
)

chr_ids = (
    iec.loc[
        iec["chrcrit_part"] == 1,
        ID_COLS,
    ]
    .drop_duplicates()
    .copy()
)

print(
    f"CHR participants in IEC: {len(chr_ids)}"
)

# Restrict BOTH source tables before any recursive actigraphy file discovery.
# This keeps the extraction specific to the same CHR population used for the
# PROMIS clustering analysis and avoids unnecessarily scanning HC directories.
actirec = actirec.merge(
    chr_ids,
    on=ID_COLS,
    how="inner",
    validate="many_to_one",
)

promis = promis.merge(
    chr_ids,
    on=ID_COLS,
    how="inner",
    validate="one_to_one",
)

print(
    f"Actigraphy manifest rows after CHR filter: {len(actirec)}"
)

print(
    f"Baseline PROMIS participants after CHR filter: {len(promis)}"
)


# =============================================================================
# 6. PREPARE ACTIGRAPHY MANIFEST
# =============================================================================

actirec[
    "actigraphy_manifest_interview_date"
] = parse_date(
    actirec[
        "interview_date"
    ]
)

actirec[
    "actigraphy_start_date"
] = parse_date(
    actirec[
        "start_date"
    ]
)

actirec[
    "actigraphy_end_date"
] = parse_date(
    actirec[
        "end_date"
    ]
)

# We can have >1 manifest row per participant.
# Keep all rows for file discovery, but attach the baseline PROMIS date.
actirec = actirec.merge(
    promis,
    on=ID_COLS,
    how="left",
    validate="many_to_one"
)


# =============================================================================
# 7. DISCOVER + LOAD DAILY FILES
# =============================================================================

print(
    "\nDiscovering and reconstructing daily actigraphy files..."
)

daily_parts = []
file_qc_rows = []
discovery_rows = []

for idx, row in (
    actirec.iterrows()
):

    subjectkey = row[
        "subjectkey"
    ]

    src_id = row[
        "src_subject_id"
    ]

    baseline_date = row[
        "baseline_promis_date"
    ]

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
        "manifest_start_date":
            row[
                "actigraphy_start_date"
            ],
        "manifest_end_date":
            row[
                "actigraphy_end_date"
            ],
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
                subjectkey=subjectkey,
                src_subject_id=src_id,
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


discovery = pd.DataFrame(
    discovery_rows
)

discovery.to_csv(
    QC_DIR
    / "actigraphy_file_discovery.csv",
    index=False
)

file_qc = pd.DataFrame(
    file_qc_rows
)

file_qc.to_csv(
    QC_DIR
    / "actigraphy_file_reconstruction_qc.csv",
    index=False
)


# =============================================================================
# 8. COMBINE DAILY DATA
# =============================================================================

if len(daily_parts) == 0:
    raise RuntimeError(
        "No usable sleep_daily files were loaded."
    )

daily = pd.concat(
    daily_parts,
    ignore_index=True
)

# A participant can appear in multiple manifest rows / daily files.
# If multiple files contain the same calendar day, keep the row with the
# greatest data availability. If tied, deterministic source-file ordering.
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
    na_position="last",
)

before_dedup = len(
    daily
)

daily = (
    daily
    .drop_duplicates(
        subset=(
            ID_COLS
            + [
                "calendar_date",
            ]
        ),
        keep="first"
    )
    .reset_index(
        drop=True
    )
)

after_dedup = len(
    daily
)

print(
    f"Daily rows before date deduplication: "
    f"{before_dedup}"
)

print(
    f"Daily rows after date deduplication: "
    f"{after_dedup}"
)

daily.to_csv(
    DAILY_DIR
    / "actigraphy_daily_reconstructed_dates.csv",
    index=False
)


# =============================================================================
# 9. CHECK RECONSTRUCTION AGAINST ACTIGRAPHY MANIFEST START DATE
# =============================================================================

# This is a useful sanity check, NOT an assumption.
# For each participant we compare the earliest reconstructed calendar date to
# the earliest manifest start_date.

manifest_date_check = (
    actirec
    .groupby(
        ID_COLS,
        as_index=False
    )
    .agg(
        manifest_actigraphy_start_date=(
            "actigraphy_start_date",
            "min",
        ),
        manifest_actigraphy_end_date=(
            "actigraphy_end_date",
            "max",
        ),
    )
)

reconstructed_date_check = (
    daily
    .groupby(
        ID_COLS,
        as_index=False
    )
    .agg(
        reconstructed_daily_start_date=(
            "calendar_date",
            "min",
        ),
        reconstructed_daily_end_date=(
            "calendar_date",
            "max",
        ),
    )
)

date_check = (
    manifest_date_check
    .merge(
        reconstructed_date_check,
        on=ID_COLS,
        how="outer"
    )
)

date_check[
    "start_date_difference_days"
] = (
    date_check[
        "reconstructed_daily_start_date"
    ]
    - date_check[
        "manifest_actigraphy_start_date"
    ]
).dt.days

date_check[
    "end_date_difference_days"
] = (
    date_check[
        "reconstructed_daily_end_date"
    ]
    - date_check[
        "manifest_actigraphy_end_date"
    ]
).dt.days

date_check.to_csv(
    QC_DIR
    / "manifest_vs_reconstructed_dates.csv",
    index=False
)


# =============================================================================
# 10. CHOOSE ANALYSIS WINDOW PER PARTICIPANT
# =============================================================================

print(
    "\nSelecting participant windows..."
)

summary_rows = []
selected_daily_parts = []

grouped = daily.groupby(
    ID_COLS,
    sort=False
)

for (
    subjectkey,
    src_id,
), participant_daily in grouped:

    participant_daily = (
        participant_daily
        .sort_values(
            "calendar_date"
        )
        .copy()
    )

    baseline_dates = (
        participant_daily[
            "baseline_promis_date"
        ]
        .dropna()
        .unique()
    )

    if len(
        baseline_dates
    ) != 1:
        summary_rows.append({
            "subjectkey":
                subjectkey,
            "src_subject_id":
                src_id,
            "window_type":
                "baseline_date_problem",
            "n_calendar_rows":
                0,
        })
        continue

    baseline_date = pd.Timestamp(
        baseline_dates[0]
    )

    (
        window_name,
        window_start,
        window_end,
        selected,
    ) = choose_window(
        participant_daily,
        baseline_date,
    )

    if len(selected) > 0:
        selected[
            "selected_window_type"
        ] = window_name

        selected_daily_parts.append(
            selected
        )

    summary_rows.append(
        summarize_selected_window(
            selected=selected,
            subjectkey=subjectkey,
            src_subject_id=src_id,
            baseline_date=
                baseline_date,
            window_name=
                window_name,
            window_start=
                window_start,
            window_end=
                window_end,
        )
    )


features = pd.DataFrame(
    summary_rows
)

features.to_csv(
    TABLE_DIR
    / "actigraphy_participant_features.csv",
    index=False
)

if len(
    selected_daily_parts
) > 0:
    selected_daily = pd.concat(
        selected_daily_parts,
        ignore_index=True
    )
else:
    selected_daily = daily.iloc[
        0:0
    ].copy()

selected_daily.to_csv(
    DAILY_DIR
    / "actigraphy_daily_selected_windows.csv",
    index=False
)


# =============================================================================
# 11. WINDOW-SELECTION SUMMARY
# =============================================================================

window_counts = (
    features[
        "window_type"
    ]
    .value_counts(
        dropna=False
    )
    .rename_axis(
        "window_type"
    )
    .reset_index(
        name="n"
    )
)

window_counts[
    "percent"
] = (
    window_counts[
        "n"
    ]
    / len(features)
    * 100
)

window_counts.to_csv(
    QC_DIR
    / "window_selection_summary.csv",
    index=False
)


# =============================================================================
# 12. MERGE WITH k=3 CLUSTERS
# =============================================================================

if K3_ASSIGNMENTS_PATH.exists():

    clusters = pd.read_csv(
        K3_ASSIGNMENTS_PATH,
        low_memory=False
    )

    ensure_columns(
        clusters,
        ID_COLS
        + [
            "cluster",
        ],
        "k=3 cluster assignments",
    )

    cluster_actigraphy = (
        clusters[
            ID_COLS
            + [
                "cluster",
            ]
        ]
        .merge(
            features,
            on=ID_COLS,
            how="left",
            validate="one_to_one"
        )
    )

    cluster_actigraphy.to_csv(
        TABLE_DIR
        / "k3_clusters_with_actigraphy_features.csv",
        index=False
    )

    cluster_coverage = (
        cluster_actigraphy
        .groupby(
            "cluster",
            dropna=False
        )
        .agg(
            cluster_n=(
                "src_subject_id",
                "size",
            ),
            actigraphy_file_found_n=(
                "window_type",
                lambda x:
                    x.notna().sum(),
            ),
            usable_selected_window_n=(
                "window_type",
                lambda x:
                    x.isin(
                        [
                            "28d_pre",
                            "14d_pre",
                            "28d_post",
                        ]
                    ).sum(),
            ),
        )
        .reset_index()
    )

    cluster_coverage[
        "usable_selected_window_percent"
    ] = (
        cluster_coverage[
            "usable_selected_window_n"
        ]
        / cluster_coverage[
            "cluster_n"
        ]
        * 100
    )

    cluster_coverage.to_csv(
        QC_DIR
        / "k3_actigraphy_coverage_by_cluster.csv",
        index=False
    )

else:
    warnings.warn(
        f"K3 assignment file not found: "
        f"{K3_ASSIGNMENTS_PATH}\n"
        "Feature construction will continue "
        "without cluster merge."
    )


# =============================================================================
# 13. FEATURE AVAILABILITY SUMMARY
# =============================================================================

feature_cols = [
    col for col in features.columns
    if (
        col.endswith(
            "_mean"
        )
        or col.endswith(
            "_sd"
        )
        or col.endswith(
            "_valid_days"
        )
    )
]

availability_rows = []

for col in feature_cols:
    availability_rows.append({
        "variable": col,
        "n_nonmissing":
            int(
                features[
                    col
                ].notna().sum()
            ),
        "percent_nonmissing":
            float(
                features[
                    col
                ].notna().mean()
                * 100
            ),
    })

pd.DataFrame(
    availability_rows
).to_csv(
    QC_DIR
    / "feature_availability_summary.csv",
    index=False
)


# =============================================================================
# 14. TERMINAL SUMMARY
# =============================================================================

print(
    "\n"
    + "=" * 72
)

print(
    "ACTIGRAPHY FEATURE CONSTRUCTION COMPLETE"
)

print(
    "=" * 72
)

print(
    f"\nParticipants with reconstructed daily data: "
    f"{daily[ID_COLS].drop_duplicates().shape[0]}"
)

print(
    f"Participant-level feature rows: "
    f"{len(features)}"
)

print(
    "\nSelected windows:"
)

print(
    window_counts.to_string(
        index=False
    )
)

print(
    "\nMain outputs:"
)

print(
    TABLE_DIR
    / "actigraphy_participant_features.csv"
)

print(
    TABLE_DIR
    / "k3_clusters_with_actigraphy_features.csv"
)

print(
    DAILY_DIR
    / "actigraphy_daily_reconstructed_dates.csv"
)

print(
    DAILY_DIR
    / "actigraphy_daily_selected_windows.csv"
)

print(
    QC_DIR
    / "window_selection_summary.csv"
)

print(
    QC_DIR
    / "manifest_vs_reconstructed_dates.csv"
)

print(
    QC_DIR
    / "k3_actigraphy_coverage_by_cluster.csv"
)

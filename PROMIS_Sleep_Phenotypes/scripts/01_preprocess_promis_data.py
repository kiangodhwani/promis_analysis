"""
AMP-SCZ PROMIS Sleep Phenotype Preprocessing
============================================

GOAL
----
Create one CHR-only dataset for:

1. Baseline PROMIS sleep clustering
2. Baseline demographic / clinical comparisons across clusters
3. Month 2 PROMIS cluster stability analyses

IMPORTANT
---------
- Participants are retained if they have AT LEAST ONE baseline PROMIS item.
- We do NOT require complete PROMIS data here.
- Complete-case filtering or imputation will be done later during clustering.
- Actigraphy is NOT included in this script.
- Original source files are never modified.

PROMIS
------
Keeps:
- All 8 original PROMIS items
- Original chrpromis_total
- Reverse-coded versions of:
    chrpromis_sleep109
    chrpromis_sleep115
    chrpromis_sleep116
- A new disturbance-direction total where higher = worse sleep disturbance

Clinical variables are baseline only.
PROMIS variables are included at baseline and Month 2.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from paths import PROJECT_ROOT, input_path


# =============================================================================
# 1. USER SETTINGS: FILE PATHS
# =============================================================================

OUTPUT_DIR = PROJECT_ROOT / "promis_clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Source files are configured centrally in paths.py.
# -----------------------------------------------------------------------------


# PROMIS Sleep Related Impairment
PROMIS_BL_PATH = input_path("PROMIS_BASELINE")
PROMIS_M2_PATH = input_path("PROMIS_MONTH2")


# Clinical variables, baseline only
SIPS_BL_PATH = input_path("PSYCHS_BASELINE")
NSIPR_BL_PATH = input_path("NSIPR_BASELINE")
CDSS_BL_PATH = input_path("CDSS_BASELINE")
OASIS_BL_PATH = input_path("OASIS_BASELINE")
PSS_BL_PATH = input_path("PSS_BASELINE")
SOFAS_BL_PATH = input_path("SOFAS_BASELINE")
GFS_SOCIAL_BL_PATH = input_path("GFS_SOCIAL_BASELINE")
GFS_ROLE_BL_PATH = input_path("GFS_ROLE_BASELINE")


# Participant phenotype
IEC_PATH = input_path("IEC")


# Demographics
SOC_PATH = input_path("SOCDEM")


# =============================================================================
# 2. CONSTANTS
# =============================================================================

ID_COLS = [
    "subjectkey",
    "src_subject_id"
]

MISSING_CODES = [
    -300,
    -900
]

# Some measures have additional measure-specific missing codes
OASIS_MISSING_CODES = [
    -300,
    -900,
    999
]

NSIPR_MISSING_CODES = [
    -300,
    -900,
    9
]


PROMIS_ITEMS = [
    "chrpromis_sleep109",
    "chrpromis_sleep115",
    "chrpromis_sleep116",
    "chrpromis_sleep20",
    "chrpromis_sleep44",
    "chrpromis_sleep67",
    "chrpromis_sleep72",
    "chrpromise_sleep108",
]


# These are the three positively worded items that need reversing
# so higher scores consistently represent WORSE sleep.

PROMIS_REVERSE_ITEMS = [
    "chrpromis_sleep109",
    "chrpromis_sleep115",
    "chrpromis_sleep116",
]


# =============================================================================
# 3. GENERAL HELPER FUNCTIONS
# =============================================================================

def read_file(path: Path) -> pd.DataFrame:
    """
    Read CSV or Excel file.
    """

    if path is None:
        raise ValueError("A required path is None.")

    path = Path(path)

    if str(path).strip() in ["", "."]:
        raise ValueError(
            "One or more paths are blank. "
            "Please paste the required AMP-SCZ file paths."
        )

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(
        f"Unsupported file type: {path.suffix}"
    )


def check_required_columns(
    df: pd.DataFrame,
    required_cols: list,
    file_label: str
) -> None:
    """
    Check that all required variables exist.
    """

    missing_cols = [
        col for col in required_cols
        if col not in df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"{file_label} is missing required columns:\n"
            f"{missing_cols}"
        )


def clean_standard_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace standard AMP-SCZ missing codes with NaN.
    """

    return df.replace(
        MISSING_CODES,
        np.nan
    )


def deduplicate_subjects(
    df: pd.DataFrame,
    file_label: str
) -> pd.DataFrame:
    """
    Ensure one row per participant.

    If duplicates are present, prints a warning
    and keeps the first row.
    """

    duplicate_mask = df.duplicated(
        subset=ID_COLS,
        keep=False
    )

    if duplicate_mask.any():

        n_duplicate_subjects = (
            df.loc[duplicate_mask, ID_COLS]
            .drop_duplicates()
            .shape[0]
        )

        print(
            f"WARNING: {file_label} contains duplicate rows for "
            f"{n_duplicate_subjects} participants. "
            f"Keeping the first row for each participant."
        )

    return df.drop_duplicates(
        subset=ID_COLS,
        keep="first"
    )


# =============================================================================
# 4. IEC / CHR PARTICIPANT LIST
# =============================================================================

def clean_iec(path: Path) -> pd.DataFrame:
    """
    Identify CHR participants using chrcrit_part.

    chrcrit_part:
        1 = CHR
        2 = Healthy Control
    """

    df = read_file(path)

    required_cols = ID_COLS + [
        "chrcrit_part"
    ]

    check_required_columns(
        df,
        required_cols,
        "IEC"
    )

    df = df[required_cols].copy()

    df = clean_standard_missing(df)

    df["chrcrit_part"] = pd.to_numeric(
        df["chrcrit_part"],
        errors="coerce"
    )

    df = deduplicate_subjects(
        df,
        "IEC"
    )

    # Keep CHR only
    df = df[
        df["chrcrit_part"] == 1
    ].copy()

    df["phenotype"] = "CHR"

    return df


# =============================================================================
# 5. PROMIS
# =============================================================================

def clean_promis(
    path: Path,
    suffix: str
) -> pd.DataFrame:
    """
    Clean PROMIS sleep data for baseline or Month 2.

    Keeps:
    - all 8 original PROMIS items
    - original chrpromis_total
    - ampscz_missing
    - ampscz_missing_spec

    Creates:
    - chrpromis_sleep109_reversed
    - chrpromis_sleep115_reversed
    - chrpromis_sleep116_reversed

    Reversal formula:
        reversed = 6 - original

    Also creates:
        promis_disturbance_total

    Higher promis_disturbance_total = greater sleep disturbance.

    The disturbance total requires all 8 consistently-oriented
    PROMIS items to be present.

    Participants with partial PROMIS data are STILL retained.
    """

    df = read_file(path)

    extra_cols = [
        "chrpromis_total",
        "ampscz_missing",
        "ampscz_missing_spec",
    ]

    required_cols = (
        ID_COLS
        + PROMIS_ITEMS
        + extra_cols
    )

    check_required_columns(
        df,
        required_cols,
        f"PROMIS {suffix}"
    )

    df = df[required_cols].copy()

    # ---------------------------------------------------------
    # Clean missing values
    # ---------------------------------------------------------

    df = clean_standard_missing(df)

    # ---------------------------------------------------------
    # Convert PROMIS variables to numeric
    # ---------------------------------------------------------

    numeric_cols = (
        PROMIS_ITEMS
        + ["chrpromis_total"]
    )

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # ---------------------------------------------------------
    # Reverse the three positively worded items
    #
    # Reversed score = maximum + minimum - original
    #                = 5 + 1 - original
    #                = 6 - original
    # ---------------------------------------------------------

    df["chrpromis_sleep109_reversed"] = (
        6 - df["chrpromis_sleep109"]
    )

    df["chrpromis_sleep115_reversed"] = (
        6 - df["chrpromis_sleep115"]
    )

    df["chrpromis_sleep116_reversed"] = (
        6 - df["chrpromis_sleep116"]
    )

    # ---------------------------------------------------------
    # Disturbance-direction PROMIS total
    #
    # Higher = worse sleep
    #
    # Original negatively worded items already have:
    # higher = greater disturbance
    #
    # Positively worded items use reversed versions.
    # ---------------------------------------------------------

    disturbance_items = [
        "chrpromis_sleep109_reversed",
        "chrpromis_sleep115_reversed",
        "chrpromis_sleep116_reversed",
        "chrpromis_sleep20",
        "chrpromis_sleep44",
        "chrpromis_sleep67",
        "chrpromis_sleep72",
        "chrpromise_sleep108",
    ]

    # Strict total:
    # requires all 8 PROMIS items.
    #
    # Partial PROMIS participants are retained in the dataset,
    # but their disturbance total will be NaN.

    df["promis_disturbance_total"] = (
        df[disturbance_items]
        .sum(
            axis=1,
            min_count=len(disturbance_items)
        )
    )

    # ---------------------------------------------------------
    # Count available PROMIS items
    #
    # Useful later for examining missingness.
    # ---------------------------------------------------------

    df["promis_n_items_available"] = (
        df[PROMIS_ITEMS]
        .notna()
        .sum(axis=1)
    )

    # Complete case indicator for later clustering
    df["promis_complete_case"] = (
        df["promis_n_items_available"] == len(PROMIS_ITEMS)
    )

    # ---------------------------------------------------------
    # Rename columns by visit
    # ---------------------------------------------------------

    rename_cols = {}

    for col in PROMIS_ITEMS:
        rename_cols[col] = f"{col}_{suffix}"

    for col in [
        "chrpromis_sleep109_reversed",
        "chrpromis_sleep115_reversed",
        "chrpromis_sleep116_reversed",
        "chrpromis_total",
        "promis_disturbance_total",
        "promis_n_items_available",
        "promis_complete_case",
        "ampscz_missing",
        "ampscz_missing_spec",
    ]:
        rename_cols[col] = f"{col}_{suffix}"

    df = df.rename(
        columns=rename_cols
    )

    df = deduplicate_subjects(
        df,
        f"PROMIS {suffix}"
    )

    return df


# =============================================================================
# 6. SIPS POSITIVE SYMPTOMS
# =============================================================================

def clean_sips(path: Path) -> pd.DataFrame:
    """
    Baseline SIPS / PSYCHS.

    Creates:

    hallucinations_bl = P4

    delusions_bl =
        P1 + P2 + P3

    P1, P2 and P3 are also retained individually.
    """

    df = read_file(path)

    sips_cols = [
        "psychs_sips_p1",
        "psychs_sips_p2",
        "psychs_sips_p3",
        "psychs_sips_p4",
    ]

    required_cols = (
        ID_COLS
        + sips_cols
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline SIPS"
    )

    df = df[required_cols].copy()

    for col in sips_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        df.loc[
            df[col].isin(MISSING_CODES),
            col
        ] = np.nan

    df["p1_bl"] = df[
        "psychs_sips_p1"
    ]

    df["p2_bl"] = df[
        "psychs_sips_p2"
    ]

    df["p3_bl"] = df[
        "psychs_sips_p3"
    ]

    df["hallucinations_bl"] = df[
        "psychs_sips_p4"
    ]

    # Delusions composite
    # Require all P1-P3 values.

    df["delusions_bl"] = (
        df[
            [
                "p1_bl",
                "p2_bl",
                "p3_bl",
            ]
        ]
        .sum(
            axis=1,
            min_count=3
        )
    )

    df = df[
        ID_COLS
        + [
            "p1_bl",
            "p2_bl",
            "p3_bl",
            "delusions_bl",
            "hallucinations_bl",
        ]
    ]

    df = deduplicate_subjects(
        df,
        "Baseline SIPS"
    )

    return df


# =============================================================================
# 7. NSI-PR NEGATIVE SYMPTOMS
# =============================================================================

def clean_nsipr(path: Path) -> pd.DataFrame:
    """
    Baseline NSI-PR.

    Retains the individual domains and calculates
    the corrected NSI-PR total.

    Total =
        avolition
        + asociality
        + anhedonia
        + alogia
        + blunted affect

    Motivation/pleasure and diminished expression
    are retained but are NOT added again to the total,
    because they are higher-order dimensions derived
    from the component domains.
    """

    df = read_file(path)

    source_cols = {
        "chrnsipr_avolition_domain":
            "nsipr_avolition_bl",
        "chrnsipr_asociality_domain":
            "nsipr_asociality_bl",
        "chrnsipr_anhedonia_domain":
            "nsipr_anhedonia_bl",
        "chrnsipr_item11_rating":
            "nsipr_alogia_bl",
        "chrnsipr_blunted_affect_domain":
            "nsipr_blunted_affect_bl",
        "chrnsipr_motivation_and_pleasure_dimension":
            "nsipr_motivation_pleasure_bl",
        "chrnsipr_diminished_expression_dimension":
            "nsipr_diminished_expression_bl",
    }

    required_cols = (
        ID_COLS
        + list(source_cols.keys())
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline NSI-PR"
    )

    df = df[required_cols].copy()

    df = df.replace(
        NSIPR_MISSING_CODES,
        np.nan
    )

    df = df.rename(
        columns=source_cols
    )

    for col in source_cols.values():

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    total_items = [
        "nsipr_avolition_bl",
        "nsipr_asociality_bl",
        "nsipr_anhedonia_bl",
        "nsipr_alogia_bl",
        "nsipr_blunted_affect_bl",
    ]

    df["nsipr_total_bl"] = (
        df[total_items]
        .sum(
            axis=1,
            min_count=len(total_items)
        )
    )

    df = deduplicate_subjects(
        df,
        "Baseline NSI-PR"
    )

    return df


# =============================================================================
# 8. CDSS DEPRESSION
# =============================================================================

def clean_cdss(path: Path) -> pd.DataFrame:
    """
    Baseline Calgary Depression Scale.
    """

    df = read_file(path)

    required_cols = (
        ID_COLS
        + ["chrcdss_total"]
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline CDSS"
    )

    df = df[required_cols].copy()

    df = clean_standard_missing(df)

    df["cdss_total_bl"] = pd.to_numeric(
        df["chrcdss_total"],
        errors="coerce"
    )

    df = df[
        ID_COLS
        + ["cdss_total_bl"]
    ]

    return deduplicate_subjects(
        df,
        "Baseline CDSS"
    )


# =============================================================================
# 9. OASIS ANXIETY
# =============================================================================

def clean_oasis(path: Path) -> pd.DataFrame:
    """
    Baseline OASIS anxiety symptoms.
    """

    df = read_file(path)

    required_cols = (
        ID_COLS
        + ["chroasis_oasis_total10"]
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline OASIS"
    )

    df = df[required_cols].copy()

    df = df.replace(
        OASIS_MISSING_CODES,
        np.nan
    )

    df["oasis_total_bl"] = pd.to_numeric(
        df["chroasis_oasis_total10"],
        errors="coerce"
    )

    df = df[
        ID_COLS
        + ["oasis_total_bl"]
    ]

    return deduplicate_subjects(
        df,
        "Baseline OASIS"
    )


# =============================================================================
# 10. PERCEIVED STRESS SCALE
# =============================================================================

def clean_pss(path: Path) -> pd.DataFrame:
    """
    Baseline Perceived Stress Scale.
    """

    df = read_file(path)

    required_cols = (
        ID_COLS
        + [
            "chrpss_perceived_stress_scale_total"
        ]
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline PSS"
    )

    df = df[required_cols].copy()

    df = clean_standard_missing(df)

    df["pss_total_bl"] = pd.to_numeric(
        df[
            "chrpss_perceived_stress_scale_total"
        ],
        errors="coerce"
    )

    df = df[
        ID_COLS
        + ["pss_total_bl"]
    ]

    return deduplicate_subjects(
        df,
        "Baseline PSS"
    )


# =============================================================================
# 11. SOFAS
# =============================================================================

def clean_sofas(path: Path) -> pd.DataFrame:
    """
    Baseline Social and Occupational Functioning
    Assessment Scale.
    """

    df = read_file(path)

    required_cols = (
        ID_COLS
        + ["chrsofas_currscore"]
    )

    check_required_columns(
        df,
        required_cols,
        "Baseline SOFAS"
    )

    df = df[required_cols].copy()

    df = clean_standard_missing(df)

    df["sofas_bl"] = pd.to_numeric(
        df["chrsofas_currscore"],
        errors="coerce"
    )

    df = df[
        ID_COLS
        + ["sofas_bl"]
    ]

    return deduplicate_subjects(
        df,
        "Baseline SOFAS"
    )


# =============================================================================
# 12. GLOBAL FUNCTIONING DECLINE
# =============================================================================

def clean_gfs(
    social_path: Path,
    role_path: Path
) -> pd.DataFrame:
    """
    Clean baseline Global Functioning social and role decline variables.
    """

    # ---------------------------------------------------------
    # Social functioning
    # ---------------------------------------------------------

    social = read_file(social_path)

    social_required = (
        ID_COLS
        + ["chrgfss_global_social_decline"]
    )

    check_required_columns(
        social,
        social_required,
        "Baseline Global Functioning Social"
    )

    social = social[social_required].copy()
    social = clean_standard_missing(social)

    social["global_social_decline_bl"] = pd.to_numeric(
        social["chrgfss_global_social_decline"],
        errors="coerce"
    )

    social = social[
        ID_COLS
        + ["global_social_decline_bl"]
    ]

    social = deduplicate_subjects(
        social,
        "Baseline Global Functioning Social"
    )


    # ---------------------------------------------------------
    # Role functioning
    # ---------------------------------------------------------

    role = read_file(role_path)

    role_required = (
        ID_COLS
        + ["chrgfrs_global_role_decline"]
    )

    check_required_columns(
        role,
        role_required,
        "Baseline Global Functioning Role"
    )

    role = role[role_required].copy()
    role = clean_standard_missing(role)

    role["global_role_decline_bl"] = pd.to_numeric(
        role["chrgfrs_global_role_decline"],
        errors="coerce"
    )

    role = role[
        ID_COLS
        + ["global_role_decline_bl"]
    ]

    role = deduplicate_subjects(
        role,
        "Baseline Global Functioning Role"
    )


    # ---------------------------------------------------------
    # Merge social + role
    # ---------------------------------------------------------

    gfs = social.merge(
        role,
        on=ID_COLS,
        how="outer",
        validate="one_to_one"
    )

    return gfs


# =============================================================================
# 13. SOCIODEMOGRAPHICS
# =============================================================================

def clean_socdem(path: Path) -> pd.DataFrame:
    """
    Baseline demographics.

    Keeps:
    - age
    - sex

    Age is converted from months to years.
    """

    df = read_file(path)

    required_cols = (
        ID_COLS
        + [
            "chrdemo_age_mos_chr",
            "sex",
        ]
    )

    check_required_columns(
        df,
        required_cols,
        "SOCDEM"
    )

    df = df[required_cols].copy()

    df = clean_standard_missing(df)

    df["age_months"] = pd.to_numeric(
        df["chrdemo_age_mos_chr"],
        errors="coerce"
    )

    df["age_years"] = (
        df["age_months"] / 12
    ).round(2)

    df["sex"] = (
        df["sex"]
        .replace(
            {
                "": np.nan,
                " ": np.nan,
            }
        )
    )

    df = df[
        ID_COLS
        + [
            "age_years",
            "age_months",
            "sex",
        ]
    ]

    return deduplicate_subjects(
        df,
        "SOCDEM"
    )


# =============================================================================
# 14. CLEAN EACH FILE
# =============================================================================

print("\nCleaning files...")


iec = clean_iec(
    IEC_PATH
)

promis_bl = clean_promis(
    PROMIS_BL_PATH,
    "bl"
)

promis_m2 = clean_promis(
    PROMIS_M2_PATH,
    "m2"
)

sips_bl = clean_sips(
    SIPS_BL_PATH
)

nsipr_bl = clean_nsipr(
    NSIPR_BL_PATH
)

cdss_bl = clean_cdss(
    CDSS_BL_PATH
)

oasis_bl = clean_oasis(
    OASIS_BL_PATH
)

pss_bl = clean_pss(
    PSS_BL_PATH
)

sofas_bl = clean_sofas(
    SOFAS_BL_PATH
)

gfs_bl = clean_gfs(
    GFS_SOCIAL_BL_PATH,
    GFS_ROLE_BL_PATH
)

socdem = clean_socdem(
    SOC_PATH
)


# =============================================================================
# 15. START WITH CHR PARTICIPANTS
# =============================================================================

master = iec.copy()


# =============================================================================
# 16. MERGE PROMIS
# =============================================================================

master = master.merge(
    promis_bl,
    on=ID_COLS,
    how="left",
    validate="one_to_one"
)

master = master.merge(
    promis_m2,
    on=ID_COLS,
    how="left",
    validate="one_to_one"
)


# =============================================================================
# 17. KEEP PARTICIPANTS WITH ANY BASELINE PROMIS DATA
# =============================================================================

baseline_promis_original_cols = [
    f"{col}_bl"
    for col in PROMIS_ITEMS
]

master["any_promis_bl"] = (
    master[
        baseline_promis_original_cols
    ]
    .notna()
    .any(axis=1)
)

master = master[
    master["any_promis_bl"]
].copy()


# =============================================================================
# 18. MERGE BASELINE DEMOGRAPHIC / CLINICAL VARIABLES
# =============================================================================

baseline_datasets = [
    socdem,
    sips_bl,
    nsipr_bl,
    cdss_bl,
    oasis_bl,
    pss_bl,
    sofas_bl,
    gfs_bl,
]

for dataset in baseline_datasets:

    master = master.merge(
        dataset,
        on=ID_COLS,
        how="left",
        validate="one_to_one"
    )


# =============================================================================
# 19. CREATE USEFUL PROMIS CLUSTERING FLAGS
# =============================================================================

# These are the 8 variables that should eventually be used
# for the clustering because they are all oriented:
# higher = worse sleep.

PROMIS_CLUSTER_VARS_BL = [
    "chrpromis_sleep109_reversed_bl",
    "chrpromis_sleep115_reversed_bl",
    "chrpromis_sleep116_reversed_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
]


PROMIS_CLUSTER_VARS_M2 = [
    "chrpromis_sleep109_reversed_m2",
    "chrpromis_sleep115_reversed_m2",
    "chrpromis_sleep116_reversed_m2",
    "chrpromis_sleep20_m2",
    "chrpromis_sleep44_m2",
    "chrpromis_sleep67_m2",
    "chrpromis_sleep72_m2",
    "chrpromise_sleep108_m2",
]


# Recalculate indicators directly from clustering variables

master["promis_cluster_n_available_bl"] = (
    master[
        PROMIS_CLUSTER_VARS_BL
    ]
    .notna()
    .sum(axis=1)
)

master["promis_cluster_complete_bl"] = (
    master["promis_cluster_n_available_bl"] == 8
)


master["promis_cluster_n_available_m2"] = (
    master[
        PROMIS_CLUSTER_VARS_M2
    ]
    .notna()
    .sum(axis=1)
)

master["promis_cluster_complete_m2"] = (
    master["promis_cluster_n_available_m2"] == 8
)


# Participant has at least one M2 PROMIS item

master["any_promis_m2"] = (
    master[
        [
            f"{col}_m2"
            for col in PROMIS_ITEMS
        ]
    ]
    .notna()
    .any(axis=1)
)


# =============================================================================
# 20. REORDER COLUMNS
# =============================================================================

id_demo_cols = [
    "subjectkey",
    "src_subject_id",
    "phenotype",
    "chrcrit_part",
    "age_years",
    "age_months",
    "sex",
]


promis_bl_cols = [
    # Original PROMIS items
    "chrpromis_sleep109_bl",
    "chrpromis_sleep115_bl",
    "chrpromis_sleep116_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
    # Reverse-scored PROMIS items
    "chrpromis_sleep109_reversed_bl",
    "chrpromis_sleep115_reversed_bl",
    "chrpromis_sleep116_reversed_bl",
    # Original AMP-SCZ total
    "chrpromis_total_bl",
    # New higher = worse total
    "promis_disturbance_total_bl",
    # Missingness / completeness
    "promis_n_items_available_bl",
    "promis_complete_case_bl",
    "promis_cluster_n_available_bl",
    "promis_cluster_complete_bl",
    "ampscz_missing_bl",
    "ampscz_missing_spec_bl",
]


promis_m2_cols = [
    # Original PROMIS items
    "chrpromis_sleep109_m2",
    "chrpromis_sleep115_m2",
    "chrpromis_sleep116_m2",
    "chrpromis_sleep20_m2",
    "chrpromis_sleep44_m2",
    "chrpromis_sleep67_m2",
    "chrpromis_sleep72_m2",
    "chrpromise_sleep108_m2",
    # Reverse-scored PROMIS items
    "chrpromis_sleep109_reversed_m2",
    "chrpromis_sleep115_reversed_m2",
    "chrpromis_sleep116_reversed_m2",
    # Original AMP-SCZ total
    "chrpromis_total_m2",
    # New higher = worse total
    "promis_disturbance_total_m2",
    # Missingness / completeness
    "promis_n_items_available_m2",
    "promis_complete_case_m2",
    "promis_cluster_n_available_m2",
    "promis_cluster_complete_m2",
    "ampscz_missing_m2",
    "ampscz_missing_spec_m2",
    "any_promis_m2",
]


clinical_cols = [
    # Positive symptoms
    "p1_bl",
    "p2_bl",
    "p3_bl",
    "delusions_bl",
    "hallucinations_bl",
    # Negative symptoms
    "nsipr_avolition_bl",
    "nsipr_asociality_bl",
    "nsipr_anhedonia_bl",
    "nsipr_alogia_bl",
    "nsipr_blunted_affect_bl",
    "nsipr_total_bl",
    "nsipr_motivation_pleasure_bl",
    "nsipr_diminished_expression_bl",
    # Depression
    "cdss_total_bl",
    # Anxiety
    "oasis_total_bl",
    # Stress
    "pss_total_bl",
    # Functioning
    "sofas_bl",
    "global_role_decline_bl",
    "global_social_decline_bl",
]


other_cols = [
    "any_promis_bl"
]


desired_order = (
    id_demo_cols
    + promis_bl_cols
    + promis_m2_cols
    + clinical_cols
    + other_cols
)


# Only use columns that actually exist
desired_order = [
    col for col in desired_order
    if col in master.columns
]


# Add anything accidentally omitted to the end
remaining_cols = [
    col for col in master.columns
    if col not in desired_order
]

master = master[
    desired_order
    + remaining_cols
]


# =============================================================================
# 21. CREATE COMPLETE-CASE CLUSTERING DATASET
# =============================================================================

# This is NOT the main dataset.
# It is simply a convenience file for the later
# complete-case clustering analysis.

promis_complete_case_bl = master[
    master["promis_cluster_complete_bl"]
].copy()


# =============================================================================
# 22. CREATE CLUSTERING-ONLY MATRICES
# =============================================================================

# Baseline complete-case clustering input:
#
# IDs + the eight consistently oriented PROMIS variables.

cluster_input_complete_bl = (
    master.loc[
        master["promis_cluster_complete_bl"],
        ID_COLS
        + PROMIS_CLUSTER_VARS_BL
    ]
    .copy()
)


# Baseline "all available" clustering input.
#
# Contains missing values and is therefore suitable
# as the starting point for a later imputation analysis.

cluster_input_all_bl = (
    master[
        ID_COLS
        + PROMIS_CLUSTER_VARS_BL
    ]
    .copy()
)


# =============================================================================
# 23. MISSINGNESS SUMMARY
# =============================================================================

analysis_variables = (
    PROMIS_CLUSTER_VARS_BL
    + [
        "promis_disturbance_total_bl",
        "age_years",
        "sex",
        "delusions_bl",
        "hallucinations_bl",
        "nsipr_total_bl",
        "cdss_total_bl",
        "oasis_total_bl",
        "pss_total_bl",
        "sofas_bl",
        "global_role_decline_bl",
        "global_social_decline_bl",
    ]
)


missingness_rows = []

for variable in analysis_variables:

    if variable not in master.columns:
        continue

    n_total = len(master)

    n_available = (
        master[variable]
        .notna()
        .sum()
    )

    n_missing = (
        master[variable]
        .isna()
        .sum()
    )

    pct_available = (
        n_available / n_total * 100
        if n_total > 0
        else np.nan
    )

    pct_missing = (
        n_missing / n_total * 100
        if n_total > 0
        else np.nan
    )

    missingness_rows.append(
        {
            "variable": variable,
            "n_total": n_total,
            "n_available": n_available,
            "n_missing": n_missing,
            "pct_available": round(
                pct_available,
                2
            ),
            "pct_missing": round(
                pct_missing,
                2
            ),
        }
    )


missingness_summary = pd.DataFrame(
    missingness_rows
)


# =============================================================================
# 24. SAVE OUTPUT FILES
# =============================================================================

MASTER_PATH = (
    OUTPUT_DIR
    / "ampscz_promis_sleep_master.csv"
)

COMPLETE_CASE_PATH = (
    OUTPUT_DIR
    / "ampscz_promis_sleep_complete_case_bl.csv"
)

CLUSTER_COMPLETE_PATH = (
    OUTPUT_DIR
    / "ampscz_promis_cluster_input_complete_bl.csv"
)

CLUSTER_ALL_PATH = (
    OUTPUT_DIR
    / "ampscz_promis_cluster_input_all_bl.csv"
)

MISSINGNESS_PATH = (
    OUTPUT_DIR
    / "ampscz_promis_sleep_missingness.csv"
)


master.to_csv(
    MASTER_PATH,
    index=False
)

promis_complete_case_bl.to_csv(
    COMPLETE_CASE_PATH,
    index=False
)

cluster_input_complete_bl.to_csv(
    CLUSTER_COMPLETE_PATH,
    index=False
)

cluster_input_all_bl.to_csv(
    CLUSTER_ALL_PATH,
    index=False
)

missingness_summary.to_csv(
    MISSINGNESS_PATH,
    index=False
)


# =============================================================================
# 25. PRINT QC SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("PROMIS SLEEP PREPROCESSING COMPLETE")
print("=" * 70)

print(
    f"\nCHR participants with ANY baseline PROMIS data: "
    f"{len(master)}"
)

print(
    f"Complete baseline PROMIS cases: "
    f"{master['promis_cluster_complete_bl'].sum()}"
)

print(
    f"Participants with ANY Month 2 PROMIS data: "
    f"{master['any_promis_m2'].sum()}"
)

print(
    f"Complete PROMIS at both baseline and Month 2: "
    f"{(
        master['promis_cluster_complete_bl']
        & master['promis_cluster_complete_m2']
    ).sum()}"
)

print("\nBaseline PROMIS number of available items:")

print(
    master[
        "promis_cluster_n_available_bl"
    ]
    .value_counts()
    .sort_index()
)

print("\nSex distribution:")

print(
    master["sex"]
    .value_counts(
        dropna=False
    )
)

print("\nAge summary:")

print(
    master["age_years"]
    .describe()
)

print("\nOutput files:")

print(
    f"Master dataset:\n{MASTER_PATH}"
)

print(
    f"\nComplete-case master dataset:\n"
    f"{COMPLETE_CASE_PATH}"
)

print(
    f"\nComplete-case clustering matrix:\n"
    f"{CLUSTER_COMPLETE_PATH}"
)

print(
    f"\nAll-participant clustering matrix "
    f"(for later imputation):\n"
    f"{CLUSTER_ALL_PATH}"
)

print(
    f"\nMissingness summary:\n"
    f"{MISSINGNESS_PATH}"
)

print("\nDone.")

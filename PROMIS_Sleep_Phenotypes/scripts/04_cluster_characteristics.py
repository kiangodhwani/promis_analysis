# =============================================================================
# BASELINE DEMOGRAPHIC / CLINICAL TABLE BY PROMIS CLUSTER
# =============================================================================

import pandas as pd
import numpy as np
from pathlib import Path
from paths import PROJECT_ROOT

from scipy import stats
from statsmodels.stats.multitest import multipletests


# =============================================================================
# 1. PATHS / SETTINGS
# =============================================================================

MASTER_PATH = PROJECT_ROOT / "promis_clustering/ampscz_promis_sleep_master.csv"

# Change K here if needed
K = 3

CLUSTER_PATH = PROJECT_ROOT / f"promis_clustering_results/k{K}/tables/k{K}_cluster_assignments.csv"

OUTPUT_DIR = PROJECT_ROOT / f"promis_clustering_results/k{K}/tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Optional descriptive cluster names.
# Leave as None if you just want "Cluster 1", "Cluster 2", etc.
CLUSTER_NAMES = {
    1: "Cluster 1",
    2: "Cluster 2",
    3: "Cluster 3",
}


# =============================================================================
# 2. LOAD DATA
# =============================================================================

master = pd.read_csv(
    MASTER_PATH,
    low_memory=False
)

assignments = pd.read_csv(
    CLUSTER_PATH
)


# Keep only IDs + cluster from assignment file
assignments = assignments[
    [
        "subjectkey",
        "src_subject_id",
        "cluster",
    ]
].copy()


# Merge cluster membership back onto clinical/demographic data
analysis_df = assignments.merge(
    master,
    on=[
        "subjectkey",
        "src_subject_id",
    ],
    how="left",
    validate="one_to_one"
)


print("\nCluster sizes:")
print(
    analysis_df["cluster"]
    .value_counts()
    .sort_index()
)


# =============================================================================
# 3. CREATE POSITIVE-SYMPTOM TOTAL
# =============================================================================
# The preprocessing script retains:
# P1 + P2 + P3 = delusions
# P4 = hallucinations
#
# Therefore this produces a P1-P4 positive symptom total.

positive_items = [
    "p1_bl",
    "p2_bl",
    "p3_bl",
    "hallucinations_bl",
]

analysis_df["positive_symptoms_bl"] = (
    analysis_df[positive_items]
    .sum(
        axis=1,
        min_count=4
    )
)


# =============================================================================
# 4. VARIABLES TO INCLUDE
# =============================================================================

continuous_variables = {
    "Age, years": "age_years",
    "Positive symptoms – PSYCHS":
        "positive_symptoms_bl",
    "Hallucinations":
        "hallucinations_bl",
    "Delusions":
        "delusions_bl",
    "Negative symptoms – NSI-PR":
        "nsipr_total_bl",
    "Depression – CDSS":
        "cdss_total_bl",
    "Anxiety – OASIS":
        "oasis_total_bl",
    "Perceived stress – PSS":
        "pss_total_bl",
    "SOFAS":
        "sofas_bl",
    "Global role decline":
        "global_role_decline_bl",
    "Global social decline":
        "global_social_decline_bl",
}


# =============================================================================
# 5. CHECK SEX CODING
# =============================================================================

print(
    "\nSex values in analysis sample:"
)

print(
    analysis_df["sex"]
    .value_counts(
        dropna=False
    )
)


# This handles common string coding.
# Review source coding if applying this script to another dataset.

sex_string = (
    analysis_df["sex"]
    .astype(str)
    .str.strip()
    .str.lower()
)

analysis_df["female"] = np.where(
    analysis_df["sex"].isna(),
    np.nan,
    sex_string.isin(
        [
            "female",
            "f",
        ]
    ).astype(float)
)


# Safety check
if analysis_df["female"].sum() == 0:

    print(
        "\nWARNING: No females detected automatically."
    )

    print(
        "Check the sex values printed above and modify "
        "the female coding if necessary."
    )


# =============================================================================
# 6. HELPER: FORMAT P VALUE
# =============================================================================

def format_p(p):

    if pd.isna(p):
        return ""

    if p < 0.001:
        return "< .001"

    return f"{p:.3f}"


# =============================================================================
# 7. HELPER: CONTINUOUS VARIABLE ANALYSIS
# =============================================================================

def analyze_continuous(
    df,
    variable,
    clusters
):
    """
    Descriptives:
        mean ± SD

    Omnibus:
        one-way ANOVA

    Post-hoc:
        pairwise Welch t-tests
        with Holm correction within variable.
    """

    groups = []

    for c in clusters:

        values = (
            df.loc[
                df["cluster"] == c,
                variable
            ]
            .dropna()
            .astype(float)
        )

        groups.append(values)


    # ---------------------------------------------------------
    # Descriptive statistics
    # ---------------------------------------------------------

    descriptives = {}

    for c, values in zip(
        clusters,
        groups
    ):

        if len(values) == 0:

            descriptives[c] = ""

        else:

            descriptives[c] = (
                f"{values.mean():.2f} "
                f"± {values.std(ddof=1):.2f}"
            )


    # ---------------------------------------------------------
    # Omnibus one-way ANOVA
    # ---------------------------------------------------------

    valid_groups = [
        x
        for x in groups
        if len(x) >= 2
    ]

    if len(valid_groups) >= 2:

        _, omnibus_p = stats.f_oneway(
            *valid_groups
        )

    else:

        omnibus_p = np.nan


    # ---------------------------------------------------------
    # Pairwise Welch t-tests
    # ---------------------------------------------------------

    pairwise_results = []

    raw_pairwise_p = []

    pairs = []

    for i in range(
        len(clusters)
    ):

        for j in range(
            i + 1,
            len(clusters)
        ):

            c1 = clusters[i]
            c2 = clusters[j]

            x1 = groups[i]
            x2 = groups[j]

            if (
                len(x1) < 2
                or len(x2) < 2
            ):
                continue

            _, p = stats.ttest_ind(
                x1,
                x2,
                equal_var=False,
                nan_policy="omit"
            )

            pairs.append(
                (
                    c1,
                    c2,
                    x1.mean(),
                    x2.mean()
                )
            )

            raw_pairwise_p.append(p)


    # Holm correction across post-hoc tests
    if raw_pairwise_p:

        _, corrected_p, _, _ = (
            multipletests(
                raw_pairwise_p,
                alpha=0.05,
                method="holm"
            )
        )

        for (
            c1,
            c2,
            mean1,
            mean2
        ), p_adj in zip(
            pairs,
            corrected_p
        ):

            if p_adj < 0.05:

                if mean1 > mean2:
                    direction = (
                        f"{c1} > {c2}"
                    )

                elif mean2 > mean1:
                    direction = (
                        f"{c2} > {c1}"
                    )

                else:
                    direction = (
                        f"{c1} = {c2}"
                    )

                pairwise_results.append(
                    direction
                )


    posthoc = (
        "; ".join(
            pairwise_results
        )
        if pairwise_results
        else ""
    )


    return (
        descriptives,
        omnibus_p,
        posthoc
    )


# =============================================================================
# 8. HELPER: SEX ANALYSIS
# =============================================================================

def analyze_female(
    df,
    clusters
):
    """
    Displays:
        Female n (%)

    Omnibus:
        chi-square test

    Post-hoc:
        pairwise Fisher exact tests
        with Holm correction.
    """

    descriptives = {}

    contingency = []


    for c in clusters:

        sub = df.loc[
            df["cluster"] == c,
            "female"
        ].dropna()

        n = len(sub)
        n_female = int(
            sub.sum()
        )

        n_other = (
            n - n_female
        )

        pct = (
            n_female / n * 100
            if n > 0
            else np.nan
        )

        descriptives[c] = (
            f"{n_female} "
            f"({pct:.1f}%)"
            if n > 0
            else ""
        )

        contingency.append(
            [
                n_female,
                n_other,
            ]
        )


    # ---------------------------------------------------------
    # Omnibus chi-square
    # ---------------------------------------------------------

    contingency = np.array(
        contingency
    )

    if (
        contingency.shape[0] >= 2
        and contingency.sum() > 0
    ):

        _, omnibus_p, _, _ = (
            stats.chi2_contingency(
                contingency
            )
        )

    else:

        omnibus_p = np.nan


    # ---------------------------------------------------------
    # Pairwise Fisher tests
    # ---------------------------------------------------------

    pairs = []
    raw_p = []


    for i in range(
        len(clusters)
    ):

        for j in range(
            i + 1,
            len(clusters)
        ):

            c1 = clusters[i]
            c2 = clusters[j]

            row1 = contingency[i]
            row2 = contingency[j]

            table = np.array(
                [
                    row1,
                    row2,
                ]
            )

            _, p = (
                stats.fisher_exact(
                    table
                )
            )

            pairs.append(
                (
                    c1,
                    c2,
                    row1[0] / row1.sum(),
                    row2[0] / row2.sum(),
                )
            )

            raw_p.append(p)


    posthoc_results = []

    if raw_p:

        _, corrected_p, _, _ = (
            multipletests(
                raw_p,
                alpha=0.05,
                method="holm"
            )
        )

        for (
            c1,
            c2,
            prop1,
            prop2
        ), p_adj in zip(
            pairs,
            corrected_p
        ):

            if p_adj < 0.05:

                if prop1 > prop2:
                    direction = (
                        f"{c1} > {c2}"
                    )

                elif prop2 > prop1:
                    direction = (
                        f"{c2} > {c1}"
                    )

                else:
                    direction = (
                        f"{c1} = {c2}"
                    )

                posthoc_results.append(
                    direction
                )


    posthoc = (
        "; ".join(
            posthoc_results
        )
        if posthoc_results
        else ""
    )


    return (
        descriptives,
        omnibus_p,
        posthoc
    )


# =============================================================================
# 9. RUN ALL VARIABLES
# =============================================================================

clusters = sorted(
    analysis_df["cluster"]
    .dropna()
    .unique()
)

rows = []


# -------------------------------------------------------------
# Age first
# -------------------------------------------------------------

ordered_variables = list(
    continuous_variables.items()
)


for label, variable in ordered_variables:

    descriptives, p, posthoc = (
        analyze_continuous(
            analysis_df,
            variable,
            clusters
        )
    )

    row = {
        "Variable": label,
        "_p_raw": p,
        "Post-hoc": posthoc,
    }

    for c in clusters:

        row[
            f"_cluster_{c}"
        ] = descriptives[c]

    rows.append(row)


# -------------------------------------------------------------
# Sex
# -------------------------------------------------------------

sex_desc, sex_p, sex_posthoc = (
    analyze_female(
        analysis_df,
        clusters
    )
)

sex_row = {
    "Variable":
        "Sex, nb. of Female (%)",
    "_p_raw":
        sex_p,
    "Post-hoc":
        sex_posthoc,
}

for c in clusters:

    sex_row[
        f"_cluster_{c}"
    ] = sex_desc[c]


# Put sex immediately after age
rows.insert(
    1,
    sex_row
)


results = pd.DataFrame(
    rows
)


# =============================================================================
# 10. FDR-CORRECT OMNIBUS P VALUES
# =============================================================================
# Benjamini-Hochberg correction across all table variables.

valid_mask = (
    results["_p_raw"]
    .notna()
)

adjusted = np.full(
    len(results),
    np.nan
)

if valid_mask.sum() > 0:

    _, p_adj, _, _ = (
        multipletests(
            results.loc[
                valid_mask,
                "_p_raw"
            ],
            method="fdr_bh"
        )
    )

    adjusted[
        valid_mask.to_numpy()
    ] = p_adj


results["_p_adjusted"] = (
    adjusted
)


# =============================================================================
# 11. CREATE CLUSTER COLUMN HEADERS WITH N
# =============================================================================

cluster_column_names = {}

for c in clusters:

    n = int(
        (
            analysis_df["cluster"]
            == c
        ).sum()
    )

    name = (
        CLUSTER_NAMES.get(
            c,
            f"Cluster {c}"
        )
    )

    cluster_column_names[
        f"_cluster_{c}"
    ] = (
        f"{name}\nN={n}"
    )


# =============================================================================
# 12. FORMAT P-VALUE COLUMN
# =============================================================================

results[
    "p-value, adjusted p-value"
] = results.apply(
    lambda row:
        (
            f"{format_p(row['_p_raw'])}, "
            f"{format_p(row['_p_adjusted'])}"
        ),
    axis=1
)


# =============================================================================
# 13. FINAL TABLE
# =============================================================================

results = results.rename(
    columns=cluster_column_names
)


final_columns = (
    ["Variable"]
    + [
        cluster_column_names[
            f"_cluster_{c}"
        ]
        for c in clusters
    ]
    + [
        "p-value, adjusted p-value",
        "Post-hoc",
    ]
)


final_table = results[
    final_columns
].copy()


# =============================================================================
# 14. PRINT + SAVE
# =============================================================================

print(
    "\n"
    + "=" * 120
)

print(
    "BASELINE DEMOGRAPHIC / CLINICAL CHARACTERISTICS BY CLUSTER"
)

print(
    "=" * 120
)

print(
    final_table.to_string(
        index=False
    )
)


FINAL_CSV = (
    OUTPUT_DIR
    / f"k{K}_baseline_demographic_clinical_table.csv"
)

FINAL_XLSX = (
    OUTPUT_DIR
    / f"k{K}_baseline_demographic_clinical_table.xlsx"
)


final_table.to_csv(
    FINAL_CSV,
    index=False
)

final_table.to_excel(
    FINAL_XLSX,
    index=False
)


print(
    f"\nSaved CSV:\n{FINAL_CSV}"
)

print(
    f"\nSaved Excel:\n{FINAL_XLSX}"
)

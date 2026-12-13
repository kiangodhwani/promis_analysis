"""
AMP-SCZ PROMIS SLEEP: ROBUST BASELINE CLINICAL COMPARISONS, k=3
===============================================================

Primary question
----------------
Do baseline clinical variables differ across the 3 PROMIS sleep clusters
after adjusting for age and sex?

This script:
1. Loads the existing k=3 cluster assignments and master dataset.
2. Runs ordinary ANCOVA:
       outcome ~ C(cluster) + age_years + C(sex)
3. Runs HC3 heteroskedasticity-robust inference for the same model.
4. Tests homogeneity of regression slopes with:
       outcome ~ C(cluster) * age_years + C(sex)
   and reports the cluster x age interaction.
5. Runs residual diagnostics:
       Shapiro-Wilk
       Levene's test
       Cook's distance
6. Applies BH-FDR across clinical outcomes.
7. Runs Holm-adjusted pairwise cluster contrasts using HC3 robust covariance.
8. Creates adjusted marginal mean plots with 95% HC3 robust CIs.
9. Creates:
       partial eta-squared effect-size plot
       standardized clinical-profile heatmap
10. Saves all outputs into organized folders.

Important
---------
- The clinical outcome means used in the descriptive tables are raw means.
- The inferential tests are adjusted for age and sex.
- HC3 robust p-values are the preferred inferential results when
  heteroskedasticity is present.
- PROMIS sleep disturbance total is included for characterization only
  because the clusters were defined using PROMIS sleep items.
"""

from pathlib import Path
from paths import PROJECT_ROOT
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
from patsy import build_design_matrices


# =============================================================================
# 1. PATHS
# =============================================================================

MASTER_PATH = PROJECT_ROOT / "promis_clustering/ampscz_promis_sleep_master.csv"

CLUSTER_PATH = PROJECT_ROOT / "promis_clustering_results/k3/tables/k3_cluster_assignments.csv"

OUTPUT_DIR = PROJECT_ROOT / "promis_clinical_comparisons_robust/k3"

TABLES_DIR = OUTPUT_DIR / "tables"
DIAGNOSTICS_DIR = OUTPUT_DIR / "diagnostics"
IMAGES_DIR = OUTPUT_DIR / "images"
ADJUSTED_MEANS_DIR = IMAGES_DIR / "adjusted_means"

for folder in [
    TABLES_DIR,
    DIAGNOSTICS_DIR,
    IMAGES_DIR,
    ADJUSTED_MEANS_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. SETTINGS
# =============================================================================

ID_COLS = ["subjectkey", "src_subject_id"]

AGE_VAR = "age_years"
SEX_VAR = "sex"
CLUSTER_VAR = "cluster"

CLUSTERS = [1, 2, 3]
ALPHA = 0.05

OUTCOMES = {
    "hallucinations_bl": "Hallucinations",
    "delusions_bl": "Delusions",
    "nsipr_total_bl": "Negative symptoms (NSI-PR)",
    "cdss_total_bl": "Depressive symptoms (CDSS)",
    "oasis_total_bl": "Anxiety symptoms (OASIS)",
    "pss_total_bl": "Perceived stress (PSS)",
    "sofas_bl": "Social and occupational functioning (SOFAS)",
    "global_social_decline_bl": "Global social decline",
    "global_role_decline_bl": "Global role decline",
    "promis_disturbance_total_bl": "PROMIS sleep disturbance total",
}

PROMIS_DERIVED_OUTCOME = "promis_disturbance_total_bl"


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================

def check_columns(df, columns, label):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"{label} is missing required columns:\n{missing}"
        )


def safe_shapiro(values):
    values = pd.Series(values).dropna().to_numpy()

    if len(values) < 3:
        return np.nan, np.nan

    # scipy notes p-value accuracy issues above N=5000.
    if len(values) > 5000:
        rng = np.random.default_rng(42)
        values = rng.choice(values, 5000, replace=False)

    return stats.shapiro(values)


def descriptive_table(data, outcome):
    return (
        data.groupby(CLUSTER_VAR, observed=True)[outcome]
        .agg(["count", "mean", "std", "median", "min", "max"])
        .reset_index()
        .rename(columns={"count": "n", "std": "sd"})
    )


def robust_pairwise_contrasts(robust_result, cluster_levels):
    """
    Pairwise cluster contrasts using the HC3 covariance matrix.

    Model:
        outcome ~ C(cluster) + age_years + C(sex)

    With no interactions, the cluster contrast is constant across covariate
    values, so these are adjusted cluster differences.
    """
    names = list(robust_result.model.exog_names)
    rows = []

    ref = min(cluster_levels)

    def coefficient_name(cluster):
        return f"C(cluster)[T.{cluster}]"

    for i, c1 in enumerate(cluster_levels):
        for c2 in cluster_levels[i + 1:]:

            contrast = np.zeros(len(names))

            if c1 != ref:
                name = coefficient_name(c1)
                if name not in names:
                    raise ValueError(f"Missing coefficient {name}")
                contrast[names.index(name)] += 1

            if c2 != ref:
                name = coefficient_name(c2)
                if name not in names:
                    raise ValueError(f"Missing coefficient {name}")
                contrast[names.index(name)] -= 1

            test = robust_result.t_test(contrast)

            effect = float(np.asarray(test.effect).squeeze())
            se = float(np.asarray(test.sd).squeeze())
            t_value = float(np.asarray(test.tvalue).squeeze())
            p_value = float(np.asarray(test.pvalue).squeeze())

            ci = np.asarray(
                test.conf_int(alpha=ALPHA)
            ).squeeze()

            rows.append({
                "cluster_1": c1,
                "cluster_2": c2,
                "adjusted_difference_cluster1_minus_cluster2": effect,
                "robust_se_hc3": se,
                "robust_t_hc3": t_value,
                "p_hc3_unadjusted": p_value,
                "ci95_low_hc3": float(ci[0]),
                "ci95_high_hc3": float(ci[1]),
            })

    out = pd.DataFrame(rows)

    if len(out):
        out["p_holm_hc3"] = multipletests(
            out["p_hc3_unadjusted"],
            method="holm"
        )[1]

        out["significant_holm_hc3_0.05"] = (
            out["p_holm_hc3"] < ALPHA
        )

    return out


def robust_cluster_wald_test(robust_result):
    """
    Joint Wald test that all non-reference cluster coefficients equal zero.
    """
    names = list(robust_result.model.exog_names)

    cluster_names = [
        name
        for name in names
        if name.startswith("C(cluster)[T.")
    ]

    if len(cluster_names) == 0:
        raise ValueError("No cluster coefficients found.")

    R = np.zeros(
        (len(cluster_names), len(names))
    )

    for row, name in enumerate(cluster_names):
        R[row, names.index(name)] = 1.0

    test = robust_result.wald_test(
        R,
        use_f=True,
        scalar=True
    )

    f_value = float(np.asarray(test.statistic).squeeze())
    p_value = float(np.asarray(test.pvalue).squeeze())

    return (
        f_value,
        p_value,
        float(test.df_num),
        float(test.df_denom),
    )


def slope_interaction_test(model_data, outcome):
    """
    Test homogeneity of regression slopes using cluster x age interaction.

    Returns a joint test of:
        C(cluster):age_years
    """
    formula = (
        f"{outcome} ~ C(cluster) * {AGE_VAR} + C({SEX_VAR})"
    )

    model = smf.ols(
        formula,
        data=model_data
    ).fit()

    robust = model.get_robustcov_results(
        cov_type="HC3"
    )

    names = list(robust.model.exog_names)

    interaction_names = [
        name
        for name in names
        if (
            "C(cluster)" in name
            and f":{AGE_VAR}" in name
        )
    ]

    if len(interaction_names) == 0:
        return np.nan, np.nan, np.nan, np.nan

    R = np.zeros(
        (len(interaction_names), len(names))
    )

    for row, name in enumerate(interaction_names):
        R[row, names.index(name)] = 1.0

    test = robust.wald_test(
        R,
        use_f=True,
        scalar=True
    )

    return (
        float(np.asarray(test.statistic).squeeze()),
        float(np.asarray(test.pvalue).squeeze()),
        float(test.df_num),
        float(test.df_denom),
    )


def adjusted_marginal_means_hc3(
    model,
    robust_result,
    model_data,
    outcome_label
):
    """
    Standardized marginal means:
    each participant retains their observed age and sex, while cluster is
    counterfactually set to 1, 2, and 3.

    Confidence intervals use the HC3 robust covariance matrix.
    """
    design_info = model.model.data.orig_exog.design_info
    beta = np.asarray(robust_result.params)
    covariance = np.asarray(
        robust_result.cov_params()
    )

    rows = []

    for cluster in CLUSTERS:

        cf = model_data.copy()

        cf[CLUSTER_VAR] = pd.Categorical(
            [cluster] * len(cf),
            categories=CLUSTERS,
            ordered=True
        )

        design = np.asarray(
            build_design_matrices(
                [design_info],
                cf,
                return_type="dataframe"
            )[0]
        )

        x_bar = design.mean(axis=0)

        mean = float(x_bar @ beta)
        variance = float(
            x_bar @ covariance @ x_bar
        )

        se = np.sqrt(max(variance, 0))

        ci_low = mean - 1.96 * se
        ci_high = mean + 1.96 * se

        rows.append({
            "label": outcome_label,
            "cluster": cluster,
            "adjusted_mean": mean,
            "robust_se_hc3": se,
            "ci95_low_hc3": ci_low,
            "ci95_high_hc3": ci_high,
            "n_model": len(model_data),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 4. LOAD DATA
# =============================================================================

print("\nLoading master dataset...")

master = pd.read_csv(
    MASTER_PATH,
    low_memory=False
)

assignments = pd.read_csv(
    CLUSTER_PATH,
    low_memory=False
)

check_columns(
    master,
    ID_COLS
    + [AGE_VAR, SEX_VAR]
    + list(OUTCOMES.keys()),
    "Master dataset"
)

check_columns(
    assignments,
    ID_COLS + [CLUSTER_VAR],
    "k=3 cluster assignments"
)

assignments = assignments[
    ID_COLS + [CLUSTER_VAR]
].copy()

data = assignments.merge(
    master,
    on=ID_COLS,
    how="left",
    validate="one_to_one"
)

data[CLUSTER_VAR] = pd.Categorical(
    pd.to_numeric(
        data[CLUSTER_VAR],
        errors="coerce"
    ),
    categories=CLUSTERS,
    ordered=True
)

data[AGE_VAR] = pd.to_numeric(
    data[AGE_VAR],
    errors="coerce"
)

data[SEX_VAR] = (
    data[SEX_VAR]
    .replace({"": np.nan, " ": np.nan})
    .astype("category")
)

for outcome in OUTCOMES:
    data[outcome] = pd.to_numeric(
        data[outcome],
        errors="coerce"
    )

print(f"Participants in k=3 solution: {len(data)}")
print(
    "Sex categories: "
    f"{data[SEX_VAR].dropna().unique().tolist()}"
)


# =============================================================================
# 5. DEMOGRAPHICS
# =============================================================================

demographic_rows = []

# Age
age_data = data.dropna(
    subset=[CLUSTER_VAR, AGE_VAR]
)

age_groups = [
    group[AGE_VAR].to_numpy()
    for _, group in age_data.groupby(
        CLUSTER_VAR,
        observed=True
    )
]

age_f, age_p = stats.f_oneway(
    *age_groups
)

demographic_rows.append({
    "variable": "Age, years",
    "test": "One-way ANOVA",
    "N": len(age_data),
    "statistic": age_f,
    "p": age_p,
})

age_desc = (
    age_data
    .groupby(CLUSTER_VAR, observed=True)[AGE_VAR]
    .agg(["count", "mean", "std", "median", "min", "max"])
    .reset_index()
    .rename(columns={"count": "n", "std": "sd"})
)

age_desc.to_csv(
    TABLES_DIR / "k3_age_descriptives.csv",
    index=False
)

# Sex
sex_counts = pd.crosstab(
    data[CLUSTER_VAR],
    data[SEX_VAR],
    dropna=True
)

if (
    sex_counts.shape[0] >= 2
    and sex_counts.shape[1] >= 2
):
    chi2, sex_p, sex_df, _ = (
        stats.chi2_contingency(
            sex_counts
        )
    )
else:
    chi2 = sex_p = sex_df = np.nan

demographic_rows.append({
    "variable": "Sex",
    "test": "Chi-square",
    "N": int(sex_counts.to_numpy().sum()),
    "statistic": chi2,
    "p": sex_p,
})

pd.DataFrame(
    demographic_rows
).to_csv(
    TABLES_DIR / "k3_demographic_tests.csv",
    index=False
)

sex_counts.to_csv(
    TABLES_DIR / "k3_sex_counts.csv"
)


# =============================================================================
# 6. ANCOVA LOOP
# =============================================================================

omnibus_rows = []
diagnostic_rows = []
slope_rows = []
all_descriptives = []
all_pairwise = []
all_adjusted_means = []

for outcome, label in OUTCOMES.items():

    print("\n" + "-" * 70)
    print(label)
    print("-" * 70)

    model_data = data[
        [
            outcome,
            CLUSTER_VAR,
            AGE_VAR,
            SEX_VAR,
        ]
    ].dropna().copy()

    model_data[CLUSTER_VAR] = pd.Categorical(
        model_data[CLUSTER_VAR],
        categories=CLUSTERS,
        ordered=True
    )

    model_data[SEX_VAR] = model_data[
        SEX_VAR
    ].astype("category")

    if len(model_data) == 0:
        warnings.warn(
            f"No complete model data for {outcome}"
        )
        continue

    # -------------------------------------------------------------------------
    # Primary ANCOVA model
    # -------------------------------------------------------------------------

    formula = (
        f"{outcome} ~ "
        f"C(cluster) + {AGE_VAR} + C({SEX_VAR})"
    )

    model = smf.ols(
        formula,
        data=model_data
    ).fit()

    # Standard Type-II ANOVA table
    anova = anova_lm(
        model,
        typ=2
    )

    cluster_term = "C(cluster)"

    ss_cluster = float(
        anova.loc[
            cluster_term,
            "sum_sq"
        ]
    )

    ss_error = float(
        anova.loc[
            "Residual",
            "sum_sq"
        ]
    )

    partial_eta_sq = (
        ss_cluster
        / (ss_cluster + ss_error)
    )

    standard_f = float(
        anova.loc[
            cluster_term,
            "F"
        ]
    )

    standard_p = float(
        anova.loc[
            cluster_term,
            "PR(>F)"
        ]
    )

    standard_df_num = float(
        anova.loc[
            cluster_term,
            "df"
        ]
    )

    standard_df_den = float(
        anova.loc[
            "Residual",
            "df"
        ]
    )

    # -------------------------------------------------------------------------
    # HC3 robust covariance
    # -------------------------------------------------------------------------

    robust_result = (
        model.get_robustcov_results(
            cov_type="HC3"
        )
    )

    (
        robust_f,
        robust_p,
        robust_df_num,
        robust_df_den,
    ) = robust_cluster_wald_test(
        robust_result
    )

    omnibus_rows.append({
        "variable": outcome,
        "label": label,
        "n_model": int(model.nobs),
        "standard_F": standard_f,
        "standard_df_num": standard_df_num,
        "standard_df_den": standard_df_den,
        "standard_p": standard_p,
        "hc3_F": robust_f,
        "hc3_df_num": robust_df_num,
        "hc3_df_den": robust_df_den,
        "hc3_p": robust_p,
        "partial_eta_squared": partial_eta_sq,
        "r_squared": model.rsquared,
        "adjusted_r_squared": model.rsquared_adj,
    })

    # Save standard ANCOVA table
    (
        anova
        .reset_index()
        .rename(columns={"index": "term"})
        .to_csv(
            TABLES_DIR
            / f"k3_{outcome}_standard_ancova.csv",
            index=False
        )
    )

    # -------------------------------------------------------------------------
    # Diagnostics
    # -------------------------------------------------------------------------

    residuals = model.resid

    shapiro_w, shapiro_p = (
        safe_shapiro(
            residuals
        )
    )

    groups = [
        group[outcome].to_numpy()
        for _, group in model_data.groupby(
            CLUSTER_VAR,
            observed=True
        )
    ]

    levene_stat, levene_p = (
        stats.levene(
            *groups,
            center="median"
        )
    )

    cooks = (
        model
        .get_influence()
        .cooks_distance[0]
    )

    diagnostic_rows.append({
        "variable": outcome,
        "label": label,
        "n_model": int(model.nobs),
        "residual_shapiro_W": shapiro_w,
        "residual_shapiro_p": shapiro_p,
        "levene_statistic": levene_stat,
        "levene_p": levene_p,
        "max_cooks_distance": float(
            np.nanmax(cooks)
        ),
        "n_cooks_gt_4_over_n": int(
            np.sum(
                cooks > (4 / len(model_data))
            )
        ),
    })

    # -------------------------------------------------------------------------
    # Homogeneity of regression slopes
    # -------------------------------------------------------------------------

    (
        slope_f,
        slope_p,
        slope_df_num,
        slope_df_den,
    ) = slope_interaction_test(
        model_data,
        outcome
    )

    slope_rows.append({
        "variable": outcome,
        "label": label,
        "interaction_test": "cluster x age_years",
        "hc3_F": slope_f,
        "hc3_df_num": slope_df_num,
        "hc3_df_den": slope_df_den,
        "hc3_p": slope_p,
        "homogeneous_slopes_at_0.05": (
            slope_p >= ALPHA
            if pd.notna(slope_p)
            else np.nan
        ),
    })

    # -------------------------------------------------------------------------
    # Descriptives
    # -------------------------------------------------------------------------

    desc = descriptive_table(
        model_data,
        outcome
    )

    desc.insert(
        0,
        "variable",
        outcome
    )

    desc.insert(
        1,
        "label",
        label
    )

    all_descriptives.append(
        desc
    )

    # -------------------------------------------------------------------------
    # Robust pairwise comparisons
    # -------------------------------------------------------------------------

    pairwise = robust_pairwise_contrasts(
        robust_result,
        CLUSTERS
    )

    pairwise.insert(
        0,
        "variable",
        outcome
    )

    pairwise.insert(
        1,
        "label",
        label
    )

    all_pairwise.append(
        pairwise
    )

    # -------------------------------------------------------------------------
    # Adjusted marginal means with robust CI
    # -------------------------------------------------------------------------

    adjusted = adjusted_marginal_means_hc3(
        model,
        robust_result,
        model_data,
        label
    )

    adjusted.insert(
        0,
        "variable",
        outcome
    )

    all_adjusted_means.append(
        adjusted
    )

    # Save adjusted means figure
    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    x = adjusted["cluster"].to_numpy()
    y = adjusted["adjusted_mean"].to_numpy()

    lower = (
        y
        - adjusted[
            "ci95_low_hc3"
        ].to_numpy()
    )

    upper = (
        adjusted[
            "ci95_high_hc3"
        ].to_numpy()
        - y
    )

    ax.errorbar(
        x,
        y,
        yerr=[lower, upper],
        marker="o",
        markersize=8,
        linewidth=2,
        capsize=5
    )

    ax.set_xticks(CLUSTERS)
    ax.set_xticklabels(
        [
            "Cluster 1",
            "Cluster 2",
            "Cluster 3",
        ]
    )

    ax.set_xlabel(
        "PROMIS sleep cluster"
    )

    ax.set_ylabel(
        "Adjusted mean"
    )

    ax.set_title(
        f"{label}\n"
        "Age- and sex-adjusted mean with 95% HC3 CI"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        ADJUSTED_MEANS_DIR
        / f"{outcome}_adjusted_mean_hc3.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =============================================================================
# 7. COMBINE TABLES
# =============================================================================

omnibus = pd.DataFrame(
    omnibus_rows
)

diagnostics = pd.DataFrame(
    diagnostic_rows
)

slopes = pd.DataFrame(
    slope_rows
)

descriptives = pd.concat(
    all_descriptives,
    ignore_index=True
)

pairwise = pd.concat(
    all_pairwise,
    ignore_index=True
)

adjusted_means = pd.concat(
    all_adjusted_means,
    ignore_index=True
)


# =============================================================================
# 8. MULTIPLE TESTING
# =============================================================================

# FDR family excludes PROMIS total because the clusters themselves are
# defined using PROMIS sleep items.
fdr_mask = (
    omnibus["variable"]
    != PROMIS_DERIVED_OUTCOME
)

omnibus["hc3_p_fdr_bh"] = np.nan
omnibus["hc3_significant_fdr_0.05"] = False

if fdr_mask.sum() > 0:

    corrected = multipletests(
        omnibus.loc[
            fdr_mask,
            "hc3_p"
        ],
        method="fdr_bh"
    )[1]

    omnibus.loc[
        fdr_mask,
        "hc3_p_fdr_bh"
    ] = corrected

    omnibus.loc[
        fdr_mask,
        "hc3_significant_fdr_0.05"
    ] = (
        corrected < ALPHA
    )


# Optional FDR across slope-interaction tests
slope_mask = (
    slopes["variable"]
    != PROMIS_DERIVED_OUTCOME
)

slopes["interaction_p_fdr_bh"] = np.nan
slopes["interaction_significant_fdr_0.05"] = False

if slope_mask.sum() > 0:

    corrected = multipletests(
        slopes.loc[
            slope_mask,
            "hc3_p"
        ],
        method="fdr_bh"
    )[1]

    slopes.loc[
        slope_mask,
        "interaction_p_fdr_bh"
    ] = corrected

    slopes.loc[
        slope_mask,
        "interaction_significant_fdr_0.05"
    ] = (
        corrected < ALPHA
    )


# =============================================================================
# 9. SAVE COMBINED TABLES
# =============================================================================

omnibus.to_csv(
    TABLES_DIR
    / "k3_robust_ancova_omnibus_summary.csv",
    index=False
)

diagnostics.to_csv(
    DIAGNOSTICS_DIR
    / "k3_ancova_diagnostics.csv",
    index=False
)

slopes.to_csv(
    DIAGNOSTICS_DIR
    / "k3_homogeneity_of_regression_slopes.csv",
    index=False
)

descriptives.to_csv(
    TABLES_DIR
    / "k3_clinical_cluster_descriptives.csv",
    index=False
)

pairwise.to_csv(
    TABLES_DIR
    / "k3_pairwise_hc3_holm.csv",
    index=False
)

pairwise[
    pairwise[
        "significant_holm_hc3_0.05"
    ]
].to_csv(
    TABLES_DIR
    / "k3_significant_pairwise_hc3_holm.csv",
    index=False
)

adjusted_means.to_csv(
    TABLES_DIR
    / "k3_adjusted_marginal_means_hc3.csv",
    index=False
)


# =============================================================================
# 10. PUBLICATION-STYLE SUMMARY TABLE
# =============================================================================

publication_rows = []

for _, result in omnibus.iterrows():

    outcome = result["variable"]
    label = result["label"]

    desc = descriptives[
        descriptives["variable"]
        == outcome
    ]

    row = {
        "outcome": label,
        "N": int(
            result["n_model"]
        ),
    }

    for _, cluster_row in desc.iterrows():

        cluster = int(
            cluster_row[
                "cluster"
            ]
        )

        row[
            f"Cluster {cluster}, mean (SD)"
        ] = (
            f"{cluster_row['mean']:.2f} "
            f"({cluster_row['sd']:.2f})"
        )

        row[
            f"Cluster {cluster}, n"
        ] = int(
            cluster_row["n"]
        )

    row.update({
        "HC3 F": result["hc3_F"],
        "df_cluster": result["hc3_df_num"],
        "df_residual": result["hc3_df_den"],
        "HC3 p": result["hc3_p"],
        "partial_eta_squared": result[
            "partial_eta_squared"
        ],
        "HC3 p_FDR_BH": result[
            "hc3_p_fdr_bh"
        ],
        "significant_FDR_0.05": result[
            "hc3_significant_fdr_0.05"
        ],
    })

    publication_rows.append(
        row
    )

publication = pd.DataFrame(
    publication_rows
)

publication.to_csv(
    TABLES_DIR
    / "k3_publication_table_robust_clinical_comparisons.csv",
    index=False
)


# =============================================================================
# 11. FIGURE: PARTIAL ETA-SQUARED
# =============================================================================

effect_plot = omnibus[
    omnibus["variable"]
    != PROMIS_DERIVED_OUTCOME
].copy()

effect_plot = effect_plot.sort_values(
    "partial_eta_squared"
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.barh(
    effect_plot["label"],
    effect_plot[
        "partial_eta_squared"
    ]
)

ax.axvline(
    0.01,
    linestyle="--",
    linewidth=1
)

ax.axvline(
    0.06,
    linestyle="--",
    linewidth=1
)

ax.axvline(
    0.14,
    linestyle="--",
    linewidth=1
)

ax.set_xlabel(
    "Partial η²"
)

ax.set_ylabel("")

ax.set_title(
    "Clinical differences across PROMIS sleep clusters\n"
    "ANCOVA adjusted for age and sex"
)

ax.grid(
    axis="x",
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    IMAGES_DIR
    / "k3_partial_eta_squared.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =============================================================================
# 12. FIGURE: STANDARDIZED CLINICAL PROFILE HEATMAP
# =============================================================================

profile_vars = [
    outcome
    for outcome in OUTCOMES
    if outcome
    != PROMIS_DERIVED_OUTCOME
]

profile = data[
    [CLUSTER_VAR]
    + profile_vars
].copy()

# Reverse SOFAS for visualization only so higher always means poorer status.
profile["sofas_bl"] = (
    -profile["sofas_bl"]
)

for variable in profile_vars:

    mean = profile[
        variable
    ].mean()

    sd = profile[
        variable
    ].std()

    profile[
        variable
    ] = (
        profile[variable]
        - mean
    ) / sd


cluster_profiles = (
    profile
    .groupby(
        CLUSTER_VAR,
        observed=True
    )[profile_vars]
    .mean()
)

display_names = [
    OUTCOMES[v]
    for v in profile_vars
]

matrix = (
    cluster_profiles
    .to_numpy()
)

fig, ax = plt.subplots(
    figsize=(11, 4.5)
)

im = ax.imshow(
    matrix,
    aspect="auto"
)

cbar = fig.colorbar(
    im,
    ax=ax
)

cbar.set_label(
    "Standardized score\n"
    "(higher = poorer clinical status)"
)

ax.set_xticks(
    np.arange(
        len(display_names)
    )
)

ax.set_xticklabels(
    display_names,
    rotation=40,
    ha="right"
)

ax.set_yticks(
    np.arange(
        len(CLUSTERS)
    )
)

ax.set_yticklabels(
    [
        "Cluster 1",
        "Cluster 2",
        "Cluster 3",
    ]
)

ax.set_title(
    "Standardized clinical profiles of PROMIS sleep clusters"
)

for row in range(
    matrix.shape[0]
):
    for col in range(
        matrix.shape[1]
    ):
        ax.text(
            col,
            row,
            f"{matrix[row, col]:.2f}",
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    IMAGES_DIR
    / "k3_standardized_clinical_profiles.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =============================================================================
# 13. FIGURE: STANDARD VS HC3 P-VALUES
# =============================================================================

comparison_plot = omnibus[
    omnibus["variable"]
    != PROMIS_DERIVED_OUTCOME
].copy()

comparison_plot["standard_minus_log10_p"] = (
    -np.log10(
        comparison_plot[
            "standard_p"
        ].clip(lower=1e-300)
    )
)

comparison_plot["hc3_minus_log10_p"] = (
    -np.log10(
        comparison_plot[
            "hc3_p"
        ].clip(lower=1e-300)
    )
)

x = np.arange(
    len(comparison_plot)
)

width = 0.38

fig, ax = plt.subplots(
    figsize=(11, 6)
)

ax.bar(
    x - width / 2,
    comparison_plot[
        "standard_minus_log10_p"
    ],
    width,
    label="Standard ANCOVA"
)

ax.bar(
    x + width / 2,
    comparison_plot[
        "hc3_minus_log10_p"
    ],
    width,
    label="HC3 robust"
)

ax.axhline(
    -np.log10(0.05),
    linestyle="--",
    linewidth=1
)

ax.set_xticks(x)

ax.set_xticklabels(
    comparison_plot[
        "label"
    ],
    rotation=40,
    ha="right"
)

ax.set_ylabel(
    "-log10(p)"
)

ax.set_title(
    "Standard versus HC3-robust cluster inference"
)

ax.legend()

plt.tight_layout()

plt.savefig(
    IMAGES_DIR
    / "k3_standard_vs_hc3_pvalues.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =============================================================================
# 14. TEXT SUMMARY
# =============================================================================

summary_path = (
    OUTPUT_DIR
    / "k3_robust_analysis_summary.txt"
)

with open(
    summary_path,
    "w"
) as f:

    f.write(
        "ROBUST k=3 PROMIS CLINICAL COMPARISONS\n"
    )

    f.write(
        "=" * 60
        + "\n\n"
    )

    f.write(
        "Primary model:\n"
        "Outcome ~ C(cluster) + age_years + C(sex)\n\n"
    )

    f.write(
        "Preferred inference uses HC3 heteroskedasticity-robust covariance.\n\n"
    )

    f.write(
        "ROBUST OMNIBUS RESULTS\n"
        + "-" * 35
        + "\n"
    )

    for _, row in omnibus.iterrows():

        fdr = (
            f"{row['hc3_p_fdr_bh']:.4g}"
            if pd.notna(
                row[
                    "hc3_p_fdr_bh"
                ]
            )
            else "NA"
        )

        f.write(
            f"{row['label']}: "
            f"HC3 F({row['hc3_df_num']:.0f}, "
            f"{row['hc3_df_den']:.0f})="
            f"{row['hc3_F']:.3f}, "
            f"p={row['hc3_p']:.4g}, "
            f"FDR p={fdr}, "
            f"partial eta^2="
            f"{row['partial_eta_squared']:.3f}\n"
        )

    f.write(
        "\nHOMOGENEITY OF REGRESSION SLOPES\n"
        + "-" * 35
        + "\n"
    )

    for _, row in slopes.iterrows():

        f.write(
            f"{row['label']}: "
            f"cluster x age HC3 p="
            f"{row['hc3_p']:.4g}"
        )

        if pd.notna(
            row[
                "interaction_p_fdr_bh"
            ]
        ):
            f.write(
                f", FDR p="
                f"{row['interaction_p_fdr_bh']:.4g}"
            )

        f.write("\n")

    f.write(
        "\nDIAGNOSTIC FLAGS\n"
        + "-" * 35
        + "\n"
    )

    for _, row in diagnostics.iterrows():

        flags = []

        if (
            pd.notna(
                row["residual_shapiro_p"]
            )
            and row[
                "residual_shapiro_p"
            ] < ALPHA
        ):
            flags.append(
                "non-normal residuals"
            )

        if (
            pd.notna(
                row["levene_p"]
            )
            and row[
                "levene_p"
            ] < ALPHA
        ):
            flags.append(
                "heteroskedasticity"
            )

        if len(flags) == 0:
            flags = ["no flagged test"]

        f.write(
            f"{row['label']}: "
            + ", ".join(flags)
            + "\n"
        )


# =============================================================================
# 15. COMPLETE
# =============================================================================

print("\n" + "=" * 78)
print("ROBUST k=3 ANCOVA ANALYSIS COMPLETE")
print("=" * 78)

print(
    f"\nOutputs saved to:\n{OUTPUT_DIR}"
)

print(
    "\nMain files to inspect:"
)

print(
    TABLES_DIR
    / "k3_publication_table_robust_clinical_comparisons.csv"
)

print(
    TABLES_DIR
    / "k3_robust_ancova_omnibus_summary.csv"
)

print(
    TABLES_DIR
    / "k3_significant_pairwise_hc3_holm.csv"
)

print(
    DIAGNOSTICS_DIR
    / "k3_homogeneity_of_regression_slopes.csv"
)

print(
    IMAGES_DIR
)

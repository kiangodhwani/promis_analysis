"""
AMP-SCZ PROMIS BASELINE CLUSTERING
==================================

Primary analysis:
- CHR participants only
- Complete baseline PROMIS cases
- 8 PROMIS Sleep Disturbance item-level variables
- Three positively worded items reverse-coded as 6 - original
- Compare K = 2, 3, 4, 5 clusters
- K-means clustering
- Standardized item scores used for clustering
- Cluster profiles reported on original 1-5 disturbance scale

Outputs:
promis_clustering_results/
    model_comparison/
    k2/
        tables/
        images/
    k3/
        tables/
        images/
    k4/
        tables/
        images/
    k5/
        tables/
        images/
"""

import pandas as pd
import numpy as np
from pathlib import Path
from paths import PROJECT_ROOT

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.decomposition import PCA

import matplotlib.pyplot as plt


# =============================================================================
# 1. PATHS
# =============================================================================

INPUT_PATH = PROJECT_ROOT / "promis_clustering/ampscz_promis_sleep_master.csv"

OUTPUT_DIR = PROJECT_ROOT / "promis_clustering_results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =============================================================================
# 2. SETTINGS
# =============================================================================

RANDOM_STATE = 42

# Many initializations helps protect against a poor local solution.
N_INIT = 100

K_VALUES = [2, 3, 4, 5]


# =============================================================================
# 3. PROMIS VARIABLE DEFINITIONS
# =============================================================================

# Original baseline PROMIS items
ORIGINAL_PROMIS_ITEMS = [
    "chrpromis_sleep109_bl",
    "chrpromis_sleep115_bl",
    "chrpromis_sleep116_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
]


# The 8 variables actually entered into clustering.
#
# Higher score = greater sleep disturbance for every variable.

CLUSTER_VARS = [
    "chrpromis_sleep109_reversed_bl",
    "chrpromis_sleep115_reversed_bl",
    "chrpromis_sleep116_reversed_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
]


# Shorter names used in output tables / figures

ITEM_LABELS = {
    "chrpromis_sleep109_reversed_bl": "Poor sleep quality",
    "chrpromis_sleep115_reversed_bl": "Sleep dissatisfaction",
    "chrpromis_sleep116_reversed_bl": "Unrefreshing sleep",
    "chrpromis_sleep20_bl": "Sleep problems",
    "chrpromis_sleep44_bl": "Difficulty falling asleep",
    "chrpromis_sleep67_bl": "Worry about falling asleep",
    "chrpromis_sleep72_bl": "Trying hard to sleep",
    "chrpromise_sleep108_bl": "Restless sleep",
}


# =============================================================================
# 4. LOAD DATA
# =============================================================================

print("\nLoading master dataset...")

df = pd.read_csv(
    INPUT_PATH,
    low_memory=False
)

print(
    f"Rows in master dataset: {len(df)}"
)


# =============================================================================
# 5. CHECK REQUIRED VARIABLES
# =============================================================================

required_cols = (
    [
        "subjectkey",
        "src_subject_id",
        "phenotype",
    ]
    + ORIGINAL_PROMIS_ITEMS
)

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Required columns missing:\n{missing_cols}"
    )


# =============================================================================
# 6. VERIFY CHR-ONLY DATASET
# =============================================================================

phenotypes = (
    df["phenotype"]
    .dropna()
    .unique()
    .tolist()
)

print(
    f"Phenotypes present: {phenotypes}"
)

if any(
    x != "CHR"
    for x in phenotypes
):
    raise ValueError(
        "Dataset contains non-CHR participants."
    )


# =============================================================================
# 7. RECREATE THE THREE REVERSE-CODED ITEMS
# =============================================================================

# PROMIS scores range from 1 to 5.
#
# Reverse score:
#
#   (maximum + minimum) - original
#   = (5 + 1) - original
#   = 6 - original


df["chrpromis_sleep109_reversed_bl"] = (
    6 - df["chrpromis_sleep109_bl"]
)

df["chrpromis_sleep115_reversed_bl"] = (
    6 - df["chrpromis_sleep115_bl"]
)

df["chrpromis_sleep116_reversed_bl"] = (
    6 - df["chrpromis_sleep116_bl"]
)


# =============================================================================
# 8. COMPLETE-CASE SAMPLE
# =============================================================================

complete_df = (
    df
    .dropna(
        subset=CLUSTER_VARS
    )
    .copy()
)

print(
    f"Complete baseline PROMIS cases: "
    f"{len(complete_df)}"
)

print(
    f"Excluded because of incomplete baseline PROMIS: "
    f"{len(df) - len(complete_df)}"
)


# Expected complete-case baseline sample: 1,657

if len(complete_df) != 1657:
    print(
        "\nWARNING: Complete-case N is not 1657. "
        "Check the input dataset before proceeding."
    )


# =============================================================================
# 9. CHECK PROMIS SCORE RANGES
# =============================================================================

print(
    "\nChecking PROMIS score ranges..."
)

for var in CLUSTER_VARS:

    min_value = complete_df[var].min()
    max_value = complete_df[var].max()

    print(
        f"{var}: {min_value} to {max_value}"
    )

    if (
        min_value < 1
        or max_value > 5
    ):
        raise ValueError(
            f"{var} contains values outside 1-5."
        )


# =============================================================================
# 10. CREATE CLUSTERING MATRIX
# =============================================================================

X_raw = (
    complete_df[
        CLUSTER_VARS
    ]
    .copy()
)


# Rename for prettier outputs
X_raw_named = X_raw.rename(
    columns=ITEM_LABELS
)


# =============================================================================
# 11. STANDARDIZE VARIABLES FOR K-MEANS
# =============================================================================

# Even though all PROMIS items use a 1-5 scale,
# standardization prevents items with greater variance
# from having more influence on Euclidean distance.

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X_raw
)


# Save scaling parameters for reproducibility.

scaling_table = pd.DataFrame({
    "variable": CLUSTER_VARS,
    "item": [
        ITEM_LABELS[x]
        for x in CLUSTER_VARS
    ],
    "mean": scaler.mean_,
    "sd": scaler.scale_,
})

scaling_table.to_csv(
    OUTPUT_DIR
    / "promis_scaling_parameters.csv",
    index=False
)


# =============================================================================
# 12. SAVE ANALYSIS SAMPLE
# =============================================================================

analysis_sample = complete_df[
    [
        "subjectkey",
        "src_subject_id",
    ]
    + CLUSTER_VARS
].copy()

analysis_sample.to_csv(
    OUTPUT_DIR
    / "baseline_complete_case_analysis_sample.csv",
    index=False
)


# =============================================================================
# 13. HELPER: RELABEL CLUSTERS BY OVERALL SLEEP DISTURBANCE
# =============================================================================

def reorder_clusters_by_severity(
    labels,
    raw_data
):
    """
    K-means cluster numbers are arbitrary.

    Reorder them so:
        Cluster 1 = lowest average overall sleep disturbance
        ...
        Cluster K = highest average overall sleep disturbance

    This does NOT alter cluster membership.
    It only gives the clusters consistent labels.
    """

    temp = raw_data.copy()

    temp["_cluster_original"] = labels

    cluster_severity = (
        temp
        .groupby("_cluster_original")[
            CLUSTER_VARS
        ]
        .mean()
        .mean(axis=1)
        .sort_values()
    )

    ordered_original_clusters = (
        cluster_severity
        .index
        .tolist()
    )

    mapping = {
        original_cluster: new_cluster
        for new_cluster, original_cluster
        in enumerate(
            ordered_original_clusters,
            start=1
        )
    }

    new_labels = np.array(
        [
            mapping[x]
            for x in labels
        ]
    )

    return (
        new_labels,
        mapping
    )


# =============================================================================
# 14. HELPER: SILHOUETTE PLOT
# =============================================================================

def make_silhouette_plot(
    X,
    labels,
    k,
    output_path
):
    """
    Create silhouette plot for one k solution.
    """

    sample_scores = silhouette_samples(
        X,
        labels
    )

    overall_score = silhouette_score(
        X,
        labels
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    y_lower = 10

    for cluster_number in range(
        1,
        k + 1
    ):

        cluster_values = (
            sample_scores[
                labels == cluster_number
            ]
        )

        cluster_values.sort()

        cluster_size = len(
            cluster_values
        )

        y_upper = (
            y_lower
            + cluster_size
        )

        ax.fill_betweenx(
            np.arange(
                y_lower,
                y_upper
            ),
            0,
            cluster_values,
            alpha=0.7
        )

        ax.text(
            -0.05,
            y_lower
            + 0.5 * cluster_size,
            str(cluster_number)
        )

        y_lower = (
            y_upper
            + 10
        )

    ax.axvline(
        overall_score,
        linestyle="--",
        label=(
            f"Mean silhouette = "
            f"{overall_score:.3f}"
        )
    )

    ax.set_xlabel(
        "Silhouette coefficient"
    )

    ax.set_ylabel(
        "Participants grouped by cluster"
    )

    ax.set_title(
        f"Silhouette Plot: k = {k}"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# =============================================================================
# 15. RUN K = 2 THROUGH K = 5
# =============================================================================

comparison_rows = []

all_assignments = complete_df[
    [
        "subjectkey",
        "src_subject_id",
    ]
].copy()


for k in K_VALUES:

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"RUNNING K = {k}"
    )

    print(
        "=" * 70
    )

    # -------------------------------------------------------------------------
    # Create folder structure
    # -------------------------------------------------------------------------

    k_dir = (
        OUTPUT_DIR
        / f"k{k}"
    )

    table_dir = (
        k_dir
        / "tables"
    )

    image_dir = (
        k_dir
        / "images"
    )

    table_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # -------------------------------------------------------------------------
    # K-means
    # -------------------------------------------------------------------------

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
        algorithm="lloyd",
    )

    original_labels = (
        model.fit_predict(
            X_scaled
        )
    )


    # -------------------------------------------------------------------------
    # Reorder cluster numbers by average disturbance
    # -------------------------------------------------------------------------

    labels, label_mapping = (
        reorder_clusters_by_severity(
            original_labels,
            complete_df
        )
    )


    # -------------------------------------------------------------------------
    # Model validity metrics
    # -------------------------------------------------------------------------

    silhouette = silhouette_score(
        X_scaled,
        labels
    )

    davies_bouldin = (
        davies_bouldin_score(
            X_scaled,
            labels
        )
    )

    calinski_harabasz = (
        calinski_harabasz_score(
            X_scaled,
            labels
        )
    )

    inertia = model.inertia_


    # -------------------------------------------------------------------------
    # Assignments
    # -------------------------------------------------------------------------

    result_df = complete_df[
        [
            "subjectkey",
            "src_subject_id",
        ]
        + CLUSTER_VARS
    ].copy()

    result_df[
        "cluster"
    ] = labels

    result_df[
        "overall_promis_item_mean"
    ] = (
        result_df[
            CLUSTER_VARS
        ]
        .mean(axis=1)
    )


    # Save assignments for this solution

    result_df.to_csv(
        table_dir
        / f"k{k}_cluster_assignments.csv",
        index=False
    )


    # Add to combined assignments

    all_assignments[
        f"cluster_k{k}"
    ] = labels


    # -------------------------------------------------------------------------
    # Cluster sizes
    # -------------------------------------------------------------------------

    cluster_sizes = (
        result_df[
            "cluster"
        ]
        .value_counts()
        .sort_index()
        .rename_axis(
            "cluster"
        )
        .reset_index(
            name="n"
        )
    )

    cluster_sizes[
        "percent"
    ] = (
        cluster_sizes["n"]
        / len(result_df)
        * 100
    ).round(2)

    cluster_sizes.to_csv(
        table_dir
        / f"k{k}_cluster_sizes.csv",
        index=False
    )


    # -------------------------------------------------------------------------
    # Raw item means
    # -------------------------------------------------------------------------

    cluster_means = (
        result_df
        .groupby(
            "cluster"
        )[CLUSTER_VARS]
        .mean()
    )

    cluster_means = (
        cluster_means
        .rename(
            columns=ITEM_LABELS
        )
    )

    cluster_means.to_csv(
        table_dir
        / f"k{k}_item_means.csv"
    )


    # -------------------------------------------------------------------------
    # Raw item SDs
    # -------------------------------------------------------------------------

    cluster_sds = (
        result_df
        .groupby(
            "cluster"
        )[CLUSTER_VARS]
        .std()
    )

    cluster_sds = (
        cluster_sds
        .rename(
            columns=ITEM_LABELS
        )
    )

    cluster_sds.to_csv(
        table_dir
        / f"k{k}_item_sds.csv"
    )


    # -------------------------------------------------------------------------
    # Raw item medians
    # -------------------------------------------------------------------------

    cluster_medians = (
        result_df
        .groupby(
            "cluster"
        )[CLUSTER_VARS]
        .median()
    )

    cluster_medians = (
        cluster_medians
        .rename(
            columns=ITEM_LABELS
        )
    )

    cluster_medians.to_csv(
        table_dir
        / f"k{k}_item_medians.csv"
    )


    # -------------------------------------------------------------------------
    # Cluster summary table
    # -------------------------------------------------------------------------

    overall_means = (
        result_df
        .groupby(
            "cluster"
        )[
            "overall_promis_item_mean"
        ]
        .mean()
        .rename(
            "mean_overall_disturbance"
        )
    )

    cluster_summary = (
        cluster_sizes
        .merge(
            overall_means,
            on="cluster"
        )
    )

    cluster_summary.to_csv(
        table_dir
        / f"k{k}_cluster_summary.csv",
        index=False
    )


    # -------------------------------------------------------------------------
    # MODEL METRICS TABLE
    # -------------------------------------------------------------------------

    metrics_df = pd.DataFrame(
        {
            "k": [k],
            "n": [
                len(result_df)
            ],
            "silhouette_coefficient": [
                silhouette
            ],
            "davies_bouldin_index": [
                davies_bouldin
            ],
            "calinski_harabasz_index": [
                calinski_harabasz
            ],
            "inertia": [
                inertia
            ],
            "smallest_cluster_n": [
                cluster_sizes[
                    "n"
                ].min()
            ],
            "largest_cluster_n": [
                cluster_sizes[
                    "n"
                ].max()
            ],
            "smallest_cluster_percent": [
                cluster_sizes[
                    "percent"
                ].min()
            ],
        }
    )

    metrics_df.to_csv(
        table_dir
        / f"k{k}_model_metrics.csv",
        index=False
    )


    # Add to overall comparison

    comparison_rows.append(
        {
            "k": k,
            "n": len(result_df),
            "silhouette_coefficient":
                silhouette,
            "davies_bouldin_index":
                davies_bouldin,
            "calinski_harabasz_index":
                calinski_harabasz,
            "inertia":
                inertia,
            "smallest_cluster_n":
                cluster_sizes[
                    "n"
                ].min(),
            "smallest_cluster_percent":
                cluster_sizes[
                    "percent"
                ].min(),
            "largest_cluster_n":
                cluster_sizes[
                    "n"
                ].max(),
            "largest_cluster_percent":
                cluster_sizes[
                    "percent"
                ].max(),
        }
    )


    # =========================================================================
    # IMAGES
    # =========================================================================


    # -------------------------------------------------------------------------
    # IMAGE 1: CLUSTER PROFILE LINE PLOT
    # -------------------------------------------------------------------------

    profile_plot = (
        cluster_means
        .T
    )

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for cluster_number in (
        profile_plot.columns
    ):

        ax.plot(
            range(
                len(
                    profile_plot
                )
            ),
            profile_plot[
                cluster_number
            ],
            marker="o",
            linewidth=2,
            label=(
                f"Cluster "
                f"{cluster_number}"
            )
        )

    ax.set_xticks(
        range(
            len(
                profile_plot
            )
        )
    )

    ax.set_xticklabels(
        profile_plot.index,
        rotation=45,
        ha="right"
    )

    ax.set_ylim(
        1,
        5
    )

    ax.set_ylabel(
        "Mean PROMIS item score\n"
        "(higher = greater sleep disturbance)"
    )

    ax.set_title(
        f"PROMIS Sleep Profiles: k = {k}"
    )

    ax.legend(
        title="Cluster"
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        image_dir
        / f"k{k}_cluster_profiles.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # -------------------------------------------------------------------------
    # IMAGE 2: CLUSTER SIZE BAR PLOT
    # -------------------------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.bar(
        cluster_sizes[
            "cluster"
        ].astype(str),
        cluster_sizes[
            "n"
        ]
    )

    for i, row in (
        cluster_sizes
        .iterrows()
    ):

        ax.text(
            i,
            row["n"],
            (
                f'{int(row["n"])}\n'
                f'({row["percent"]:.1f}%)'
            ),
            ha="center",
            va="bottom"
        )

    ax.set_xlabel(
        "Cluster"
    )

    ax.set_ylabel(
        "Number of participants"
    )

    ax.set_title(
        f"Cluster Sizes: k = {k}"
    )

    plt.tight_layout()

    plt.savefig(
        image_dir
        / f"k{k}_cluster_sizes.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # -------------------------------------------------------------------------
    # IMAGE 3: PCA SCATTER PLOT
    # -------------------------------------------------------------------------

    pca = PCA(
        n_components=2
    )

    pcs = pca.fit_transform(
        X_scaled
    )

    pca_df = pd.DataFrame(
        {
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
            "cluster": labels,
        }
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    for cluster_number in range(
        1,
        k + 1
    ):

        subset = pca_df[
            pca_df[
                "cluster"
            ]
            == cluster_number
        ]

        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            s=18,
            alpha=0.55,
            label=(
                f"Cluster "
                f"{cluster_number}"
            )
        )

    pc1_variance = (
        pca.explained_variance_ratio_[0]
        * 100
    )

    pc2_variance = (
        pca.explained_variance_ratio_[1]
        * 100
    )

    ax.set_xlabel(
        f"PC1 "
        f"({pc1_variance:.1f}% variance)"
    )

    ax.set_ylabel(
        f"PC2 "
        f"({pc2_variance:.1f}% variance)"
    )

    ax.set_title(
        f"PCA Visualization of PROMIS Clusters: k = {k}"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        image_dir
        / f"k{k}_pca_clusters.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # -------------------------------------------------------------------------
    # IMAGE 4: SILHOUETTE PLOT
    # -------------------------------------------------------------------------

    make_silhouette_plot(
        X_scaled,
        labels,
        k,
        image_dir
        / f"k{k}_silhouette_plot.png"
    )


    # -------------------------------------------------------------------------
    # Print summary
    # -------------------------------------------------------------------------

    print(
        f"\nSilhouette coefficient: "
        f"{silhouette:.4f}"
    )

    print(
        f"Davies-Bouldin index: "
        f"{davies_bouldin:.4f}"
    )

    print(
        f"Calinski-Harabasz index: "
        f"{calinski_harabasz:.2f}"
    )

    print(
        "\nCluster sizes:"
    )

    print(
        cluster_sizes.to_string(
            index=False
        )
    )

    print(
        "\nMean PROMIS profiles:"
    )

    print(
        cluster_means.round(2)
    )


# =============================================================================
# 16. OVERALL MODEL COMPARISON
# =============================================================================

comparison_dir = (
    OUTPUT_DIR
    / "model_comparison"
)

comparison_dir.mkdir(
    parents=True,
    exist_ok=True
)


comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    comparison_dir
    / "k2_to_k5_model_comparison.csv",
    index=False
)


# =============================================================================
# 17. SAVE ALL CLUSTER ASSIGNMENTS TOGETHER
# =============================================================================

all_assignments.to_csv(
    comparison_dir
    / "all_cluster_assignments_k2_to_k5.csv",
    index=False
)


# =============================================================================
# 18. MODEL COMPARISON PLOTS
# =============================================================================


# -----------------------------------------------------------------------------
# Silhouette comparison
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.plot(
    comparison_df["k"],
    comparison_df[
        "silhouette_coefficient"
    ],
    marker="o"
)

ax.set_xticks(
    K_VALUES
)

ax.set_xlabel(
    "Number of clusters (k)"
)

ax.set_ylabel(
    "Silhouette coefficient"
)

ax.set_title(
    "Silhouette Coefficient by Number of Clusters"
)

plt.tight_layout()

plt.savefig(
    comparison_dir
    / "silhouette_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# -----------------------------------------------------------------------------
# Davies-Bouldin comparison
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.plot(
    comparison_df["k"],
    comparison_df[
        "davies_bouldin_index"
    ],
    marker="o"
)

ax.set_xticks(
    K_VALUES
)

ax.set_xlabel(
    "Number of clusters (k)"
)

ax.set_ylabel(
    "Davies-Bouldin index"
)

ax.set_title(
    "Davies-Bouldin Index by Number of Clusters"
)

plt.tight_layout()

plt.savefig(
    comparison_dir
    / "davies_bouldin_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# -----------------------------------------------------------------------------
# Inertia / elbow plot
# -----------------------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.plot(
    comparison_df["k"],
    comparison_df["inertia"],
    marker="o"
)

ax.set_xticks(
    K_VALUES
)

ax.set_xlabel(
    "Number of clusters (k)"
)

ax.set_ylabel(
    "Within-cluster sum of squares (inertia)"
)

ax.set_title(
    "K-Means Elbow Plot"
)

plt.tight_layout()

plt.savefig(
    comparison_dir
    / "elbow_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =============================================================================
# 19. FINAL SUMMARY
# =============================================================================

print(
    "\n"
    + "=" * 70
)

print(
    "BASELINE PROMIS CLUSTERING COMPLETE"
)

print(
    "=" * 70
)

print(
    f"\nAnalysis N: "
    f"{len(complete_df)}"
)

print(
    "\nModel comparison:"
)

print(
    comparison_df.round(
        {
            "silhouette_coefficient": 4,
            "davies_bouldin_index": 4,
            "calinski_harabasz_index": 2,
            "inertia": 2,
            "smallest_cluster_percent": 2,
            "largest_cluster_percent": 2,
        }
    ).to_string(
        index=False
    )
)

print(
    f"\nAll results saved to:\n"
    f"{OUTPUT_DIR}"
)

print(
    "\nIMPORTANT:"
)

print(
    "Higher silhouette = better."
)

print(
    "Lower Davies-Bouldin = better."
)

print(
    "Higher Calinski-Harabasz = generally better."
)

print(
    "Also inspect cluster sizes and PROMIS profiles "
    "before choosing the final solution."
)

print("\nDone.")

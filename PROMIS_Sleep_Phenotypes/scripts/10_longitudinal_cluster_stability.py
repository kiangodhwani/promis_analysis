"""
AMP-SCZ PROMIS CLUSTER STABILITY ANALYSIS
=========================================

Runs stability analyses for k=2 and k=3 using two approaches:

1) Independent M2 reclustering
   - Fit baseline K-means on all complete baseline participants.
   - Fit M2 K-means independently on all complete M2 participants.
   - Align M2 clusters to baseline clusters with the Hungarian algorithm using
     Euclidean distance between raw 8-item PROMIS cluster profiles.
   - Calculate longitudinal transitions among participants complete at both visits.

2) Baseline-centroid assignment
   - Fit baseline K-means on all complete baseline participants.
   - Keep the baseline StandardScaler and baseline centroids fixed.
   - Transform M2 values with the BASELINE scaler.
   - Assign each M2 observation to the nearest baseline centroid.
   - Calculate longitudinal transitions among participants complete at both visits.

All eight PROMIS items are oriented so higher = greater sleep disturbance.
"""

from pathlib import Path
from paths import PROJECT_ROOT

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score


# =============================================================================
# 1. PATHS AND SETTINGS
# =============================================================================

INPUT_PATH = PROJECT_ROOT / "promis_clustering/ampscz_promis_sleep_master.csv"

OUTPUT_DIR = PROJECT_ROOT / "promis_cluster_stability_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_INIT = 100
K_VALUES = [2, 3]

ID_COLS = ["subjectkey", "src_subject_id"]


# =============================================================================
# 2. PROMIS VARIABLES
# =============================================================================

PROMIS_ORIGINAL_BL = [
    "chrpromis_sleep109_bl",
    "chrpromis_sleep115_bl",
    "chrpromis_sleep116_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
]

PROMIS_ORIGINAL_M2 = [
    "chrpromis_sleep109_m2",
    "chrpromis_sleep115_m2",
    "chrpromis_sleep116_m2",
    "chrpromis_sleep20_m2",
    "chrpromis_sleep44_m2",
    "chrpromis_sleep67_m2",
    "chrpromis_sleep72_m2",
    "chrpromise_sleep108_m2",
]

PROMIS_CLUSTER_BL = [
    "chrpromis_sleep109_reversed_bl",
    "chrpromis_sleep115_reversed_bl",
    "chrpromis_sleep116_reversed_bl",
    "chrpromis_sleep20_bl",
    "chrpromis_sleep44_bl",
    "chrpromis_sleep67_bl",
    "chrpromis_sleep72_bl",
    "chrpromise_sleep108_bl",
]

PROMIS_CLUSTER_M2 = [
    "chrpromis_sleep109_reversed_m2",
    "chrpromis_sleep115_reversed_m2",
    "chrpromis_sleep116_reversed_m2",
    "chrpromis_sleep20_m2",
    "chrpromis_sleep44_m2",
    "chrpromis_sleep67_m2",
    "chrpromis_sleep72_m2",
    "chrpromise_sleep108_m2",
]

ITEM_LABELS = [
    "Sleep quality",
    "Satisfaction",
    "Refreshing sleep",
    "Sleep problems",
    "Falling asleep",
    "Sleep worry",
    "Trying to sleep",
    "Restless sleep",
]


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================

def relabel_baseline_by_severity(labels, raw_df):
    """Relabel baseline clusters 1..k from lower to higher mean disturbance."""
    tmp = raw_df[PROMIS_CLUSTER_BL].copy()
    tmp["original_cluster"] = np.asarray(labels)

    severity = (
        tmp.groupby("original_cluster")[PROMIS_CLUSTER_BL]
        .mean()
        .mean(axis=1)
        .sort_values()
    )

    mapping = {
        original_label: new_label
        for new_label, original_label in enumerate(severity.index, start=1)
    }

    relabeled = np.array([mapping[x] for x in labels], dtype=int)
    return relabeled, mapping


def get_raw_profiles(dataframe, variables, labels):
    """Return cluster mean profiles on the original 1-5 item scale."""
    tmp = dataframe[variables].copy()
    tmp["cluster"] = np.asarray(labels)
    profiles = tmp.groupby("cluster")[variables].mean()
    profiles.columns = ITEM_LABELS
    return profiles.sort_index()


def align_m2_to_baseline(baseline_profiles, m2_profiles):
    """
    Align independently estimated M2 clusters to baseline clusters using the
    Hungarian algorithm. Matching minimizes total Euclidean profile distance.
    """
    bl = baseline_profiles.sort_index()
    m2 = m2_profiles.sort_index()

    bl_array = bl.to_numpy()
    m2_array = m2.to_numpy()

    k = len(bl)
    distances = np.zeros((k, k))

    for i in range(k):
        for j in range(k):
            distances[i, j] = np.linalg.norm(bl_array[i] - m2_array[j])

    bl_idx, m2_idx = linear_sum_assignment(distances)

    bl_labels = bl.index.tolist()
    m2_labels = m2.index.tolist()

    mapping = {
        m2_labels[j]: bl_labels[i]
        for i, j in zip(bl_idx, m2_idx)
    }

    return mapping, distances


def make_transition_tables(baseline_labels, m2_labels, k):
    """Return transition counts and row-wise percentages."""
    bl = pd.Series(np.asarray(baseline_labels), name="baseline_cluster")
    m2 = pd.Series(np.asarray(m2_labels), name="m2_cluster")

    counts = pd.crosstab(bl, m2).reindex(
        index=range(1, k + 1),
        columns=range(1, k + 1),
        fill_value=0,
    )

    probs = counts.div(counts.sum(axis=1), axis=0) * 100
    return counts, probs


def make_retention_table(counts):
    """Return cluster-specific same-cluster retention statistics."""
    rows = []

    for cluster in counts.index:
        baseline_n = int(counts.loc[cluster].sum())
        retained_n = int(counts.loc[cluster, cluster])
        retained_pct = retained_n / baseline_n * 100 if baseline_n else np.nan

        rows.append({
            "baseline_cluster": cluster,
            "baseline_n": baseline_n,
            "retained_same_cluster_n": retained_n,
            "retained_same_cluster_percent": retained_pct,
            "transitioned_n": baseline_n - retained_n,
            "transitioned_percent": 100 - retained_pct if baseline_n else np.nan,
        })

    return pd.DataFrame(rows)


def save_transition_heatmap(probs, output_path, title):
    """Save a transition-probability heatmap."""
    matrix = probs.to_numpy()
    k = matrix.shape[0]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, vmin=0, vmax=100, aspect="equal")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Transition probability (%)")

    ax.set_xticks(np.arange(k))
    ax.set_yticks(np.arange(k))
    ax.set_xticklabels([f"Cluster {i}" for i in range(1, k + 1)])
    ax.set_yticklabels([f"Cluster {i}" for i in range(1, k + 1)])
    ax.set_xlabel("Month 2 cluster")
    ax.set_ylabel("Baseline cluster")
    ax.set_title(title)

    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{matrix[i, j]:.1f}%", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_retention_plot(retention, output_path, title):
    """Save a bar chart of cluster-specific retention percentages."""
    x = np.arange(len(retention))
    values = retention["retained_same_cluster_percent"].to_numpy()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Cluster {int(c)}" for c in retention["baseline_cluster"]]
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Retained in same cluster (%)")
    ax.set_title(title)

    for i, value in enumerate(values):
        if pd.notna(value):
            ax.text(i, value, f"{value:.1f}%", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_profile_plot(baseline_profiles, m2_profiles, output_path, title):
    """Save baseline vs M2 raw mean profiles."""
    k = len(baseline_profiles)
    x = np.arange(len(ITEM_LABELS))

    fig, ax = plt.subplots(figsize=(12, 7))

    for cluster in range(1, k + 1):
        ax.plot(
            x,
            baseline_profiles.loc[cluster].to_numpy(),
            marker="o",
            linewidth=2,
            label=f"Cluster {cluster}, BL",
        )
        ax.plot(
            x,
            m2_profiles.loc[cluster].to_numpy(),
            marker="o",
            linestyle="--",
            linewidth=2,
            label=f"Cluster {cluster}, M2",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(ITEM_LABELS, rotation=40, ha="right")
    ax.set_ylim(1, 5)
    ax.set_ylabel("Mean item score (higher = greater disturbance)")
    ax.set_title(title)
    ax.legend(title="Profile")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def summarize_stability(k, method, longitudinal_df):
    """Create a one-row summary of longitudinal agreement."""
    bl = longitudinal_df["baseline_cluster"].to_numpy()
    m2 = longitudinal_df["m2_cluster"].to_numpy()

    n = len(longitudinal_df)
    same_n = int(np.sum(bl == m2))
    same_pct = same_n / n * 100

    return pd.DataFrame([{
        "k": k,
        "method": method,
        "n_complete_both": n,
        "same_cluster_n": same_n,
        "same_cluster_percent": same_pct,
        "transitioned_n": n - same_n,
        "transitioned_percent": 100 - same_pct,
        "adjusted_rand_index": adjusted_rand_score(bl, m2),
        "cohens_kappa": cohen_kappa_score(bl, m2),
    }])


# =============================================================================
# 4. LOAD AND PREPARE DATA
# =============================================================================

print("\nLoading PROMIS master dataset...")
df = pd.read_csv(INPUT_PATH, low_memory=False)
print(f"Rows in master dataset: {len(df)}")

required_cols = ID_COLS + ["phenotype"] + PROMIS_ORIGINAL_BL + PROMIS_ORIGINAL_M2
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns:\n{missing_cols}")

phenotypes = df["phenotype"].dropna().unique().tolist()
print(f"Phenotypes present: {phenotypes}")
if any(x != "CHR" for x in phenotypes):
    raise ValueError("The input dataset contains non-CHR participants.")

# Convert all original PROMIS items to numeric first.
for col in PROMIS_ORIGINAL_BL + PROMIS_ORIGINAL_M2:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Reverse positively worded items so all clustering items are higher = worse.
df["chrpromis_sleep109_reversed_bl"] = 6 - df["chrpromis_sleep109_bl"]
df["chrpromis_sleep115_reversed_bl"] = 6 - df["chrpromis_sleep115_bl"]
df["chrpromis_sleep116_reversed_bl"] = 6 - df["chrpromis_sleep116_bl"]

df["chrpromis_sleep109_reversed_m2"] = 6 - df["chrpromis_sleep109_m2"]
df["chrpromis_sleep115_reversed_m2"] = 6 - df["chrpromis_sleep115_m2"]
df["chrpromis_sleep116_reversed_m2"] = 6 - df["chrpromis_sleep116_m2"]

baseline_complete = df.dropna(subset=PROMIS_CLUSTER_BL).copy()
m2_complete = df.dropna(subset=PROMIS_CLUSTER_M2).copy()
both_complete = df.dropna(subset=PROMIS_CLUSTER_BL + PROMIS_CLUSTER_M2).copy()

print("\nComplete-case samples")
print("---------------------")
print(f"Complete baseline PROMIS: {len(baseline_complete)}")
print(f"Complete Month 2 PROMIS: {len(m2_complete)}")
print(f"Complete at BOTH baseline and Month 2: {len(both_complete)}")

print("\nChecking PROMIS ranges...")
for var in PROMIS_CLUSTER_BL + PROMIS_CLUSTER_M2:
    vals = df[var].dropna()
    if len(vals) == 0:
        continue
    minimum, maximum = vals.min(), vals.max()
    print(f"{var}: {minimum} to {maximum}")
    if minimum < 1 or maximum > 5:
        raise ValueError(f"{var} contains values outside 1-5.")

X_bl_raw = baseline_complete[PROMIS_CLUSTER_BL].copy()
X_m2_raw = m2_complete[PROMIS_CLUSTER_M2].copy()


# =============================================================================
# 5. RUN k=2 AND k=3
# =============================================================================

overall_summary_rows = []

for k in K_VALUES:
    print("\n" + "=" * 72)
    print(f"CLUSTER STABILITY: k = {k}")
    print("=" * 72)

    k_dir = OUTPUT_DIR / f"k{k}"
    independent_tables = k_dir / "independent_reclustering" / "tables"
    independent_images = k_dir / "independent_reclustering" / "images"
    centroid_tables = k_dir / "baseline_centroids" / "tables"
    centroid_images = k_dir / "baseline_centroids" / "images"

    for folder in [
        independent_tables,
        independent_images,
        centroid_tables,
        centroid_images,
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # BASELINE MODEL: fit on ALL complete baseline participants
    # -------------------------------------------------------------------------
    baseline_scaler = StandardScaler()
    X_bl_scaled = baseline_scaler.fit_transform(X_bl_raw)

    baseline_model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
        algorithm="lloyd",
    )
    baseline_original_labels = baseline_model.fit_predict(X_bl_scaled)

    baseline_labels, baseline_label_mapping = relabel_baseline_by_severity(
        baseline_original_labels,
        baseline_complete,
    )

    baseline_assignments = baseline_complete[ID_COLS].copy()
    baseline_assignments["baseline_cluster"] = baseline_labels

    baseline_profiles = get_raw_profiles(
        baseline_complete,
        PROMIS_CLUSTER_BL,
        baseline_labels,
    )
    baseline_profiles.to_csv(k_dir / f"k{k}_baseline_cluster_profiles.csv")

    # =========================================================================
    # APPROACH 1: INDEPENDENT M2 RECLUSTERING
    # =========================================================================
    print("\nApproach 1: Independent Month 2 reclustering")

    # M2 is standardized independently for the independent-reclustering analysis.
    m2_scaler = StandardScaler()
    X_m2_scaled = m2_scaler.fit_transform(X_m2_raw)

    m2_model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
        algorithm="lloyd",
    )
    m2_original_labels = m2_model.fit_predict(X_m2_scaled)

    m2_original_profiles = get_raw_profiles(
        m2_complete,
        PROMIS_CLUSTER_M2,
        m2_original_labels,
    )

    m2_mapping, distance_matrix = align_m2_to_baseline(
        baseline_profiles,
        m2_original_profiles,
    )
    m2_aligned_labels = np.array(
        [m2_mapping[x] for x in m2_original_labels],
        dtype=int,
    )

    m2_aligned_profiles = get_raw_profiles(
        m2_complete,
        PROMIS_CLUSTER_M2,
        m2_aligned_labels,
    )

    # Save alignment information.
    alignment_df = pd.DataFrame([
        {
            "original_m2_cluster": original,
            "aligned_baseline_cluster": aligned,
        }
        for original, aligned in m2_mapping.items()
    ]).sort_values("aligned_baseline_cluster")
    alignment_df.to_csv(
        independent_tables / f"k{k}_m2_cluster_alignment.csv",
        index=False,
    )

    distance_df = pd.DataFrame(
        distance_matrix,
        index=[f"baseline_cluster_{i}" for i in baseline_profiles.index],
        columns=[f"m2_original_cluster_{i}" for i in m2_original_profiles.index],
    )
    distance_df.to_csv(
        independent_tables / f"k{k}_profile_distance_matrix.csv"
    )

    baseline_profiles.to_csv(
        independent_tables / f"k{k}_baseline_profiles.csv"
    )
    m2_aligned_profiles.to_csv(
        independent_tables / f"k{k}_m2_aligned_profiles.csv"
    )

    # Merge assignments. This restricts transitions to participants complete at
    # both baseline and M2 while preserving the baseline model fit on all 1657.
    m2_independent_assignments = m2_complete[ID_COLS].copy()
    m2_independent_assignments["m2_cluster"] = m2_aligned_labels

    independent_longitudinal = baseline_assignments.merge(
        m2_independent_assignments,
        on=ID_COLS,
        how="inner",
        validate="one_to_one",
    )
    independent_longitudinal.to_csv(
        independent_tables / f"k{k}_participant_transitions.csv",
        index=False,
    )

    independent_counts, independent_probs = make_transition_tables(
        independent_longitudinal["baseline_cluster"],
        independent_longitudinal["m2_cluster"],
        k,
    )
    independent_counts.to_csv(
        independent_tables / f"k{k}_transition_counts.csv"
    )
    independent_probs.to_csv(
        independent_tables / f"k{k}_transition_probabilities_percent.csv"
    )

    independent_retention = make_retention_table(independent_counts)
    independent_retention.to_csv(
        independent_tables / f"k{k}_retention_by_cluster.csv",
        index=False,
    )

    independent_summary = summarize_stability(
        k,
        "independent_reclustering",
        independent_longitudinal,
    )
    independent_summary.to_csv(
        independent_tables / f"k{k}_stability_summary.csv",
        index=False,
    )

    save_transition_heatmap(
        independent_probs,
        independent_images / f"k{k}_transition_heatmap.png",
        f"Baseline to Month 2 Transitions: {k}-Cluster Solution",
    )
    save_retention_plot(
        independent_retention,
        independent_images / f"k{k}_retention_by_cluster.png",
        f"Cluster Retention: {k}-Cluster Solution",
    )
    save_profile_plot(
        baseline_profiles,
        m2_aligned_profiles,
        independent_images / f"k{k}_baseline_vs_m2_profiles.png",
        f"Baseline vs Month 2 Cluster Profiles: k = {k}",
    )

    # =========================================================================
    # APPROACH 2: ASSIGN M2 TO FIXED BASELINE CENTROIDS
    # =========================================================================
    print("Approach 2: Month 2 assignment to baseline centroids")

    # IMPORTANT FIX:
    # StandardScaler was fit on DataFrame columns ending in _bl. sklearn checks
    # feature names on transform. These are the corresponding M2 values in the
    # exact same item order, so rename a COPY to the BL feature names before
    # transforming it with the baseline scaler.
    X_m2_for_baseline_scaler = X_m2_raw.copy()
    X_m2_for_baseline_scaler.columns = PROMIS_CLUSTER_BL

    X_m2_using_baseline_scaler = baseline_scaler.transform(
        X_m2_for_baseline_scaler
    )

    # baseline_model.predict() assigns each M2 observation to the nearest fixed
    # baseline K-means centroid in the baseline standardized coordinate system.
    m2_centroid_original_labels = baseline_model.predict(
        X_m2_using_baseline_scaler
    )
    m2_centroid_labels = np.array(
        [baseline_label_mapping[x] for x in m2_centroid_original_labels],
        dtype=int,
    )

    m2_centroid_assignments = m2_complete[ID_COLS].copy()
    m2_centroid_assignments["m2_cluster"] = m2_centroid_labels

    centroid_longitudinal = baseline_assignments.merge(
        m2_centroid_assignments,
        on=ID_COLS,
        how="inner",
        validate="one_to_one",
    )
    centroid_longitudinal.to_csv(
        centroid_tables / f"k{k}_participant_transitions.csv",
        index=False,
    )

    centroid_counts, centroid_probs = make_transition_tables(
        centroid_longitudinal["baseline_cluster"],
        centroid_longitudinal["m2_cluster"],
        k,
    )
    centroid_counts.to_csv(
        centroid_tables / f"k{k}_transition_counts.csv"
    )
    centroid_probs.to_csv(
        centroid_tables / f"k{k}_transition_probabilities_percent.csv"
    )

    centroid_retention = make_retention_table(centroid_counts)
    centroid_retention.to_csv(
        centroid_tables / f"k{k}_retention_by_cluster.csv",
        index=False,
    )

    centroid_summary = summarize_stability(
        k,
        "baseline_centroid_assignment",
        centroid_longitudinal,
    )
    centroid_summary.to_csv(
        centroid_tables / f"k{k}_stability_summary.csv",
        index=False,
    )

    m2_centroid_profiles = get_raw_profiles(
        m2_complete,
        PROMIS_CLUSTER_M2,
        m2_centroid_labels,
    )
    baseline_profiles.to_csv(
        centroid_tables / f"k{k}_baseline_profiles.csv"
    )
    m2_centroid_profiles.to_csv(
        centroid_tables / f"k{k}_m2_centroid_assigned_profiles.csv"
    )

    save_transition_heatmap(
        centroid_probs,
        centroid_images / f"k{k}_transition_heatmap.png",
        f"Transitions Using Baseline Centroids: k = {k}",
    )
    save_retention_plot(
        centroid_retention,
        centroid_images / f"k{k}_retention_by_cluster.png",
        f"Cluster Retention Using Baseline Centroids: k = {k}",
    )
    save_profile_plot(
        baseline_profiles,
        m2_centroid_profiles,
        centroid_images / f"k{k}_baseline_vs_m2_profiles.png",
        f"Baseline vs Month 2 Profiles Using Baseline Centroids: k = {k}",
    )

    # -------------------------------------------------------------------------
    # PRINT RESULTS FOR THIS K
    # -------------------------------------------------------------------------
    independent_row = independent_summary.iloc[0]
    centroid_row = centroid_summary.iloc[0]

    print("\nIndependent reclustering:")
    print(f"N = {int(independent_row['n_complete_both'])}")
    print(
        f"Same cluster: {int(independent_row['same_cluster_n'])} "
        f"({independent_row['same_cluster_percent']:.1f}%)"
    )
    print(f"Adjusted Rand Index: {independent_row['adjusted_rand_index']:.3f}")
    print(f"Cohen's kappa: {independent_row['cohens_kappa']:.3f}")
    print("\nTransition probabilities (%):")
    print(independent_probs.round(1))

    print("\nBaseline centroid assignment:")
    print(f"N = {int(centroid_row['n_complete_both'])}")
    print(
        f"Same cluster: {int(centroid_row['same_cluster_n'])} "
        f"({centroid_row['same_cluster_percent']:.1f}%)"
    )
    print(f"Adjusted Rand Index: {centroid_row['adjusted_rand_index']:.3f}")
    print(f"Cohen's kappa: {centroid_row['cohens_kappa']:.3f}")
    print("\nTransition probabilities (%):")
    print(centroid_probs.round(1))

    overall_summary_rows.append(independent_row.to_dict())
    overall_summary_rows.append(centroid_row.to_dict())


# =============================================================================
# 6. OVERALL SUMMARY
# =============================================================================

overall_summary = pd.DataFrame(overall_summary_rows)
overall_summary.to_csv(
    OUTPUT_DIR / "stability_summary_all_methods.csv",
    index=False,
)

print("\n" + "=" * 72)
print("PROMIS CLUSTER STABILITY ANALYSIS COMPLETE")
print("=" * 72)

print("\nOverall comparison:")
print(
    overall_summary[
        [
            "k",
            "method",
            "n_complete_both",
            "same_cluster_percent",
            "adjusted_rand_index",
            "cohens_kappa",
        ]
    ]
    .round({
        "same_cluster_percent": 2,
        "adjusted_rand_index": 3,
        "cohens_kappa": 3,
    })
    .to_string(index=False)
)

print(f"\nResults saved to:\n{OUTPUT_DIR}")
print("\nDone.")

#!/usr/bin/env python3
"""Regenerate Supplementary Figure S4 from the saved 60-day CHR dataset.

Uses conventional Type II ANCOVA sums of squares, as in the original
28-day figure, and the same model and outcome-specific complete cases
as 08_actigraphy_60day_comparisons.py. No daily actigraphy preprocessing.
"""
from pathlib import Path
from paths import PROJECT_ROOT
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = PROJECT_ROOT
GROUPS = ["Cluster 1", "Cluster 2", "Cluster 3"]
OUTCOMES = {
    "sleep_duration_mean": "Sleep duration (hours)",
    "sleep_onset_mean": "Sleep onset timing (hours from 6 PM)",
    "wake_time_mean": "Wake time (hours from 6 PM)",
    "sleep_immobility_mean": "Sleep immobility (%)",
    "wake_activity_mean": "Wake activity (%)",
    "sleep_duration_sd": "Sleep duration variability (SD hours)",
    "sleep_onset_sd": "Sleep onset variability (circular SD hours)",
    "wake_time_sd": "Wake time variability (circular SD hours)",
    "sleep_immobility_sd": "Sleep immobility variability (SD)",
    "wake_activity_sd": "Wake activity variability (SD)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    dataset = args.dataset or (
        args.root / "baseline_clusters_60day_actigraphy"
        / "between_clusters" / "analysis_dataset.csv"
    )
    output = args.output_dir or dataset.parent / "images"
    data = pd.read_csv(dataset, low_memory=False)
    required = {"group", "age_years", "sex", *OUTCOMES}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if set(data["group"].dropna().unique()) != set(GROUPS):
        raise ValueError("Expected the three original CHR clusters only.")
    print("Eligible group sizes:", data["group"].value_counts().to_dict())

    rows = []
    for outcome, label in OUTCOMES.items():
        # Match the 60-day contrasts() complete-case selection.
        x = data[["group", "age_years", "sex", outcome]].dropna().copy()
        x["group"] = pd.Categorical(x["group"], categories=GROUPS)
        if x["group"].nunique() != 3 or len(x) < 12:
            raise ValueError(f"Insufficient model data for {outcome}")

        # Same OLS specification as the 60-day analysis.
        model = smf.ols(
            f"{outcome} ~ C(group) + age_years + C(sex)", data=x
        ).fit()

        # Same conventional Type II effect-size definition as old S4.
        anova = anova_lm(model, typ=2)
        ss_group = float(anova.loc["C(group)", "sum_sq"])
        ss_error = float(anova.loc["Residual", "sum_sq"])
        denominator = ss_group + ss_error
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"Undefined partial eta-squared for {outcome}")
        eta = ss_group / denominator

        # Independently reproduce the published HC3 omnibus p-value
        # for validation only; it is not used to calculate eta-squared.
        robust = model.get_robustcov_results(cov_type="HC3", use_t=False)
        idx = [i for i, name in enumerate(model.model.exog_names)
               if name.startswith("C(group)")]
        R = np.eye(len(model.params))[idx, :]
        p = float(robust.wald_test(R, scalar=True, use_f=False).pvalue)
        rows.append({
            "variable": outcome,
            "label": label,
            "n_analytic": int(model.nobs),
            "ss_group": ss_group,
            "ss_residual": ss_error,
            "partial_eta_squared": eta,
            "omnibus_hc3_p": p,
        })

    results = pd.DataFrame(rows)

    # If available, check that the models match the saved Table 3 results.
    omnibus_path = dataset.parent / "omnibus_hc3_fdr.csv"
    if omnibus_path.is_file():
        original = pd.read_csv(omnibus_path)
        check = results.merge(
            original[["variable", "n_analytic", "omnibus_hc3_p"]],
            on="variable", suffixes=("_new", "_original"),
            how="left", validate="one_to_one"
        )
        if not (check["n_analytic_new"] == check["n_analytic_original"]).all():
            raise ValueError("Outcome-specific N differs from saved omnibus.")
        if not np.allclose(check["omnibus_hc3_p_new"],
                           check["omnibus_hc3_p_original"],
                           rtol=1e-6, atol=1e-12):
            raise ValueError("HC3 omnibus p-values differ from saved omnibus.")
        print("Validated outcome-specific N and HC3 p-values against saved omnibus.")
    else:
        print("No saved omnibus CSV found; model agreement not independently checked.")

    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "k3_60day_actigraphy_partial_eta_squared.csv"
    png_path = output / "k3_60day_actigraphy_partial_eta_squared.png"
    results.to_csv(csv_path, index=False)

    # Reproduce the original Figure S4 formatting.
    effect_plot = results.sort_values("partial_eta_squared")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(effect_plot["label"], effect_plot["partial_eta_squared"])
    for reference in (0.01, 0.06, 0.14):
        ax.axvline(reference, linestyle="--", linewidth=1)
    ax.set_xlabel("Partial η²")
    ax.set_ylabel("")
    ax.set_title(
        "Actigraphy differences across PROMIS sleep clusters\n"
        "ANCOVA adjusted for age and sex"
    )
    ax.grid(axis="x", alpha=0.20)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(results[["label", "n_analytic", "partial_eta_squared"]].to_string(index=False))
    print("Saved:", csv_path)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()

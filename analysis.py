"""
analysis.py

Core analysis for: "Scenario Potential Metrics for Representative Critical
Scenario Discovery in Evacuation Planning"

Produces:
  - Critical scenario labels (median T90 threshold per simulator)
  - Surprise (Z) metric: high T90 + low SP = surprising critical scenario
  - Scenario Potential bins (quintile-based, 5 bins)
  - Completeness metrics: Coverage, Entropy, SP-Diversity, Composite Index
  - Summary statistics tables (data/analysis/summary_stats.csv)
  - Labeled full datasets (data/analysis/{sim}_full_labeled.csv)
  - Plots: T90 dist, SP dist, SP vs T90 scatter, bin coverage

Primary datasets:
  - ladris_full_sp.csv   (8,064 Ladris/Evac-1 scenarios, T90 in hours)
  - fleet_full_sp.csv    (6,034 Fleet scenarios, T90 in hours, 6.5h = timeout)

Sampling context:
  - conv1: broad Latin Hypercube Sampling across all road segments
  - conv2: targeted LHS of segments associated with high T90 (densification)
  - _full: combined dataset (conv1 + conv2 + additional runs)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path


DATA_DIR = Path(__file__).parent / "data"
SP_DIR   = DATA_DIR / "scenario_potential"
OUT_DIR  = DATA_DIR / "analysis"

N_BINS = 5
BIN_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]

# Fleet simulation timeout value (23,400 seconds = 6.5 hours).
# Scenarios reaching this value never achieved 90% clearance — treated as
# the most critical outcome (not filtered).
FLEET_TIMEOUT_HOURS = 6.5


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sp_data(sp_csv):
    """Load a scenario potential CSV produced by scenario_potential.py.

    Args:
        sp_csv: Path to the SP CSV for one dataset.

    Returns:
        DataFrame with columns id, output_90_hours, scenario_potential, etc.
    """
    return pd.read_csv(sp_csv)


# ---------------------------------------------------------------------------
# Critical scenario labeling
# ---------------------------------------------------------------------------

def label_critical(df, threshold=None, threshold_quantile=0.5):
    """Label each scenario as critical (T90 >= threshold).

    If threshold is None, uses the given quantile of the dataset's T90
    distribution (default 0.5 = median). Use a higher quantile (e.g. 0.75)
    for datasets targeted at high-T90 scenarios, where the median would
    make nearly all scenarios critical.

    Note on Fleet timeouts: scenarios at 6.5h (simulation timeout) are kept
    and treated as critical. They represent evacuation failure — the system
    could not clear 90% of vehicles within the simulation window.

    Args:
        df:                 DataFrame with 'output_90_hours' column.
        threshold:          Optional explicit threshold (hours). Overrides quantile.
        threshold_quantile: Quantile used to compute threshold when threshold
                            is None (default 0.5 = median).

    Returns:
        (df_labeled, threshold_used)
    """
    if threshold is None:
        threshold = df["output_90_hours"].quantile(threshold_quantile)

    df = df.copy()
    df["critical"] = df["output_90_hours"] >= threshold
    df["t90_threshold"] = threshold
    return df, threshold


# ---------------------------------------------------------------------------
# Surprise (Z) metric
# ---------------------------------------------------------------------------

def compute_surprise(df, lam1=0.5, lam2=1.0):
    """Compute the surprise metric Z for each scenario.

    Z = lam1 * norm_T90 - lam2 * norm_SP + lam2

    High Z = high evacuation time AND low scenario potential = surprising.
    These are critical scenarios driven by roads the modeler would not expect
    to matter — the primary target of this paper.

    Matches the formulation from the conference paper (publication_surprise.ipynb)
    with the updated normalized SP formula replacing the raw capacity sum.

    Args:
        df: DataFrame with 'output_90_hours' and 'scenario_potential'.
        lam1: Weight on normalized T90 (default 0.5).
        lam2: Weight on normalized SP (default 1.0).

    Returns:
        df with added 'surprise' column. Higher = more surprising.
    """
    df = df.copy()

    t90_min, t90_max = df["output_90_hours"].min(), df["output_90_hours"].max()
    sp_min,  sp_max  = df["scenario_potential"].min(), df["scenario_potential"].max()

    norm_t90 = (df["output_90_hours"] - t90_min) / (t90_max - t90_min) \
               if t90_max > t90_min else 0.0
    norm_sp  = (df["scenario_potential"] - sp_min) / (sp_max - sp_min) \
               if sp_max > sp_min else 0.0

    df["surprise"] = lam1 * norm_t90 - lam2 * norm_sp + lam2
    return df


# ---------------------------------------------------------------------------
# Scenario Potential bins
# ---------------------------------------------------------------------------

def assign_sp_bins(df, bin_edges=None):
    """Assign each scenario to a potential quintile bin.

    Uses percentile-based quintile bins so each bin contains roughly equal
    numbers of scenarios from the full dataset. This is more appropriate than
    fixed [0, 0.2, ...] bins given that SP absolute values are small (all < 0.01)
    but carry meaningful relative information about scenario composition.

    For cross-dataset/cross-method comparisons, pass bin_edges from a reference
    dataset to ensure consistent boundaries.

    Args:
        df: DataFrame with 'scenario_potential' column.
        bin_edges: Optional array of N_BINS+1 edges. If None, fits on df.

    Returns:
        (df_with_bins, bin_edges)
    """
    df = df.copy()

    if bin_edges is None:
        quantiles = np.linspace(0, 100, N_BINS + 1)
        bin_edges = np.percentile(df["scenario_potential"], quantiles)
        # Ensure strictly increasing edges (handles duplicate percentile values)
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) <= N_BINS:
            bin_edges = np.linspace(
                df["scenario_potential"].min(),
                df["scenario_potential"].max(),
                N_BINS + 1
            )

    df["sp_bin"] = pd.cut(
        df["scenario_potential"],
        bins=bin_edges,
        labels=range(1, len(bin_edges)),
        include_lowest=True,
    ).astype("Int64")

    label_map = {i + 1: BIN_LABELS[i] for i in range(min(N_BINS, len(bin_edges) - 1))}
    df["sp_bin_label"] = df["sp_bin"].map(label_map)

    return df, bin_edges


# ---------------------------------------------------------------------------
# Completeness metrics
# ---------------------------------------------------------------------------

def compute_coverage(df_critical, n_bins=N_BINS):
    """Fraction of potential bins with at least one critical scenario.

    Coverage = |{i : bin i has >= 1 critical scenario}| / n_bins
    Range: [0, 1] — 1.0 = complete representation across potential spectrum.
    """
    return df_critical["sp_bin"].nunique() / n_bins


def compute_entropy(df_critical, n_bins=N_BINS):
    """Shannon entropy of critical scenario distribution across bins.

    H      = -sum_i p_i * log2(p_i)
    H_norm = H / log2(n_bins)  in [0, 1]

    Higher H_norm = more uniform distribution across potential bins.
    H_norm = 1.0 means equal critical scenarios in all bins.

    Returns:
        (H_raw, H_norm)
    """
    counts = df_critical["sp_bin"].value_counts()
    # Fill missing bins with zero
    full_counts = counts.reindex(range(1, n_bins + 1), fill_value=0).astype(float)

    total = full_counts.sum()
    if total == 0:
        return 0.0, 0.0

    p = full_counts / total
    nonzero = p[p > 0]
    H = float(-np.sum(nonzero * np.log2(nonzero)))
    H_norm = H / np.log2(n_bins) if n_bins > 1 else 0.0

    return H, H_norm


def compute_sp_diversity(df_critical):
    """Spread of SP values among critical scenarios, normalized to [0, 1].

    Uses normalized IQR (robust to outliers):
        Diversity = IQR(SP_critical) / range(SP_critical)

    Note: The paper outline defines diversity using pairwise input-space
    distances (requires full blocking vectors from the DB). This SP-based
    measure captures distributional spread and is computed here as an
    efficient proxy. Full pairwise diversity can be added in a separate
    script using the raw DB inputs.

    Returns:
        float in [0, 1]
    """
    if len(df_critical) < 4:
        return 0.0

    sp = df_critical["scenario_potential"]
    sp_range = sp.max() - sp.min()
    if sp_range == 0:
        return 0.0

    iqr = sp.quantile(0.75) - sp.quantile(0.25)
    return float(iqr / sp_range)


def compute_completeness_index(coverage, diversity, entropy_norm,
                               w_c=0.5, w_d=0.3, w_e=0.2):
    """Composite Completeness Index (CI).

    CI = w_c * Coverage + w_d * Diversity + w_e * H_norm
    Range: [0, 1] — higher is better.

    Weights follow paper §3.3.4:
        Coverage (w=0.5): most important — need representation across spectrum
        Diversity (w=0.3): important — want spread within spectrum
        Entropy   (w=0.2): nice to have — uniformity across bins
    """
    return w_c * coverage + w_d * diversity + w_e * entropy_norm


def all_completeness_metrics(df, label=""):
    """Compute all completeness metrics for a labeled dataset.

    Args:
        df: DataFrame with 'critical', 'sp_bin', 'scenario_potential',
            'output_90_hours', 't90_threshold' columns.
        label: Identifier string for reporting.

    Returns:
        dict of scalar metrics (bin_counts stored separately as a sub-dict).
    """
    df_crit = df[df["critical"]].copy()

    coverage     = compute_coverage(df_crit)
    H_raw, H_norm = compute_entropy(df_crit)
    diversity    = compute_sp_diversity(df_crit)
    ci           = compute_completeness_index(coverage, diversity, H_norm)

    bin_counts = (
        df_crit["sp_bin"].value_counts()
        .reindex(range(1, N_BINS + 1), fill_value=0)
        .sort_index()
    )

    return {
        "label":                label,
        "n_total":              len(df),
        "n_critical":           int(df_crit.__len__()),
        "pct_critical":         round(len(df_crit) / len(df) * 100, 1),
        "t90_threshold_hrs":    round(df["t90_threshold"].iloc[0], 3),
        "t90_median_hrs":       round(df["output_90_hours"].median(), 3),
        "t90_mean_hrs":         round(df["output_90_hours"].mean(), 3),
        "t90_max_hrs":          round(df["output_90_hours"].max(), 3),
        "sp_mean_all":          round(df["scenario_potential"].mean(), 6),
        "sp_mean_critical":     round(df_crit["scenario_potential"].mean(), 6),
        "sp_median_critical":   round(df_crit["scenario_potential"].median(), 6),
        "coverage":             round(coverage, 4),
        "entropy_raw":          round(H_raw, 4),
        "entropy_norm":         round(H_norm, 4),
        "sp_diversity":         round(diversity, 4),
        "completeness_index":   round(ci, 4),
        "bin_counts":           bin_counts.to_dict(),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _simulator_pairs(axes, ladris, fleet):
    return zip(axes, [ladris, fleet], ["Ladris (Evac-1)", "Fleet"])


def plot_t90_distribution(ladris, fleet, out_dir):
    """T90 distribution histograms with critical threshold marked."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

    for ax, df, title in _simulator_pairs(axes, ladris, fleet):
        threshold = df["t90_threshold"].iloc[0]
        ax.hist(df["output_90_hours"], bins=50,
                color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.4)
        ax.axvline(threshold, color="firebrick", linestyle="--", linewidth=1.5,
                   label=f"Threshold: {threshold:.2f}h")
        ax.set_xlabel("T90 Evacuation Time (hours)")
        ax.set_ylabel("Scenario Count")
        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.suptitle("T90 Distribution by Simulator", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / "t90_distribution.png")


def plot_sp_distribution(ladris, fleet, out_dir):
    """SP distributions for critical vs non-critical scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, df, title in _simulator_pairs(axes, ladris, fleet):
        ax.hist(df.loc[~df["critical"], "scenario_potential"], bins=50,
                alpha=0.65, color="steelblue", edgecolor="white", linewidth=0.4,
                label="Non-critical")
        ax.hist(df.loc[df["critical"], "scenario_potential"], bins=50,
                alpha=0.65, color="firebrick", edgecolor="white", linewidth=0.4,
                label="Critical")
        ax.set_xlabel("Scenario Potential (SP)")
        ax.set_ylabel("Scenario Count")
        ax.set_title(title)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
        ax.legend(fontsize=9)

    fig.suptitle("SP Distribution: Critical vs Non-Critical", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / "sp_distribution.png")


def plot_sp_vs_t90(ladris, fleet, out_dir):
    """Scatter plot of SP vs T90, colored by critical label."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, df, title in _simulator_pairs(axes, ladris, fleet):
        nc = df[~df["critical"]]
        cr = df[df["critical"]]
        ax.scatter(nc["scenario_potential"], nc["output_90_hours"],
                   s=4, alpha=0.25, color="steelblue", label="Non-critical", rasterized=True)
        ax.scatter(cr["scenario_potential"], cr["output_90_hours"],
                   s=4, alpha=0.25, color="firebrick", label="Critical", rasterized=True)
        threshold = df["t90_threshold"].iloc[0]
        ax.axhline(threshold, color="black", linestyle="--", linewidth=1,
                   label=f"Threshold ({threshold:.2f}h)")
        ax.set_xlabel("Scenario Potential (SP)")
        ax.set_ylabel("T90 (hours)")
        ax.set_title(title)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
        ax.legend(fontsize=9, markerscale=3)

    fig.suptitle("Scenario Potential vs T90", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / "sp_vs_t90.png")


def plot_bin_coverage(ladris, fleet, out_dir):
    """Bar chart of critical scenario counts per potential bin."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, df, title in _simulator_pairs(axes, ladris, fleet):
        cr = df[df["critical"]]
        counts = (
            cr["sp_bin"].value_counts()
            .reindex(range(1, N_BINS + 1), fill_value=0)
            .sort_index()
        )
        bars = ax.bar(BIN_LABELS, counts.values,
                      color="firebrick", alpha=0.8, edgecolor="white", linewidth=0.5)
        # Annotate bars with count
        for bar, count in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    str(int(count)), ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("Potential Bin (quintile)")
        ax.set_ylabel("Critical Scenario Count")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)

    fig.suptitle("Critical Scenarios per Potential Bin", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / "bin_coverage.png")


def plot_surprise_distribution(ladris, fleet, out_dir):
    """Distribution of the surprise metric Z, highlighting top surprising scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, df, title in _simulator_pairs(axes, ladris, fleet):
        threshold_z = df["surprise"].quantile(0.9)
        ax.hist(df["surprise"], bins=60,
                color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.4)
        ax.axvline(threshold_z, color="darkorange", linestyle="--", linewidth=1.5,
                   label=f"Top 10% (Z={threshold_z:.2f})")
        ax.set_xlabel("Surprise Score (Z)")
        ax.set_ylabel("Scenario Count")
        ax.set_title(title)
        ax.legend(fontsize=9)

    fig.suptitle("Surprise Metric Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out_dir / "surprise_distribution.png")


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def build_summary_table(metrics_list):
    """Build a paper-ready summary statistics table from a list of metric dicts."""
    rows = []
    for m in metrics_list:
        bc = m["bin_counts"]
        rows.append({
            "Simulator":             m["label"],
            "N Scenarios":           m["n_total"],
            "N Critical":            m["n_critical"],
            "% Critical":            m["pct_critical"],
            "T90 Threshold (h)":     m["t90_threshold_hrs"],
            "T90 Median (h)":        m["t90_median_hrs"],
            "T90 Mean (h)":          m["t90_mean_hrs"],
            "T90 Max (h)":           m["t90_max_hrs"],
            "SP Mean (all)":         m["sp_mean_all"],
            "SP Mean (critical)":    m["sp_mean_critical"],
            "Coverage":              m["coverage"],
            "Entropy (norm)":        m["entropy_norm"],
            "SP Diversity":          m["sp_diversity"],
            "Completeness Index":    m["completeness_index"],
            **{f"Bin {i} ({BIN_LABELS[i-1]}) Count": bc.get(i, 0)
               for i in range(1, N_BINS + 1)},
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    from datasets import add_datasets_arg, parse_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Label critical scenarios and compute completeness metrics."
    )
    add_datasets_arg(parser)
    args = parser.parse_args()
    dataset_keys = parse_datasets_arg(args.datasets)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_dfs      = {}   # key → labeled DataFrame
    all_metrics  = {}   # key → metrics dict
    all_configs  = {}   # key → dataset config

    for key in dataset_keys:
        cfg = get_dataset_config(key)
        sp_csv = cfg["sp_csv"]

        if not sp_csv.exists():
            print(f"Skipping {key}: SP CSV not found ({sp_csv}). "
                  f"Run scenario_potential.py --datasets {key} first.")
            continue

        print(f"\n{'='*60}")
        print(f"  Dataset: {cfg['label']} ({key})")
        print(f"{'='*60}")

        # --- Load ---
        df = load_sp_data(sp_csv)
        print(f"  Loaded {len(df):,} scenarios")

        # --- Critical labels ---
        q = cfg.get("threshold_quantile", 0.5)
        df, threshold = label_critical(df, threshold_quantile=q)
        print(f"  Critical threshold: {threshold:.3f}h (Q{q*100:.0f})  "
              f"→ {df['critical'].sum():,} critical "
              f"({df['critical'].mean()*100:.1f}%)")
        if cfg["sim_type"] == "fleet" and threshold >= FLEET_TIMEOUT_HOURS:
            print(f"  Note: Fleet threshold >= timeout ({FLEET_TIMEOUT_HOURS}h). "
                  f"Critical scenarios include all timeouts.")

        # --- Surprise metric ---
        df = compute_surprise(df)
        top10 = df["surprise"].quantile(0.9)
        n_surp = (df["critical"] & (df["surprise"] >= top10)).sum()
        print(f"  Z 90th pct = {top10:.3f},  "
              f"surprising+critical (top 10% Z): {n_surp:,}")

        # --- SP bins ---
        df, edges = assign_sp_bins(df)
        print(f"  SP bin edges: {[f'{e:.6f}' for e in edges]}")

        # --- Completeness metrics ---
        m = all_completeness_metrics(df, cfg["label"])
        print(f"  Coverage: {m['coverage']:.3f} ({int(m['coverage']*N_BINS)}/{N_BINS} bins)  "
              f"Entropy: {m['entropy_norm']:.3f}  "
              f"Diversity: {m['sp_diversity']:.3f}  "
              f"CI: {m['completeness_index']:.3f}")
        print(f"  Bin counts (critical): "
              + "  ".join(f"B{i}={m['bin_counts'].get(i,0)}"
                          for i in range(1, N_BINS+1)))

        # --- Save labeled CSV ---
        labeled_path = cfg["labeled_csv"]
        df.to_csv(labeled_path, index=False)
        print(f"  Saved: {labeled_path.name}")

        all_dfs[key]     = df
        all_metrics[key] = m
        all_configs[key] = cfg

    if not all_dfs:
        print("No datasets processed.")
        return

    # --- Save combined outputs ---
    print("\nSaving combined outputs...")

    summary_df = build_summary_table(list(all_metrics.values()))
    summary_df.to_csv(OUT_DIR / "summary_stats.csv", index=False)
    print("  Saved: summary_stats.csv")

    metrics_rows = [{k: v for k, v in m.items() if k != "bin_counts"}
                    for m in all_metrics.values()]
    pd.DataFrame(metrics_rows).to_csv(OUT_DIR / "completeness_metrics.csv", index=False)
    print("  Saved: completeness_metrics.csv")

    # --- Plots ---
    # Pair comparison plots require exactly one ladris-type and one fleet-type dataset.
    ladris_keys = [k for k in all_dfs if all_configs[k]["sim_type"] == "ladris"]
    fleet_keys  = [k for k in all_dfs if all_configs[k]["sim_type"] == "fleet"]

    if len(ladris_keys) == 1 and len(fleet_keys) == 1:
        print("\nGenerating comparison plots...")
        ladris_df = all_dfs[ladris_keys[0]]
        fleet_df  = all_dfs[fleet_keys[0]]
        plot_t90_distribution(ladris_df, fleet_df, OUT_DIR)
        plot_sp_distribution(ladris_df, fleet_df, OUT_DIR)
        plot_sp_vs_t90(ladris_df, fleet_df, OUT_DIR)
        plot_bin_coverage(ladris_df, fleet_df, OUT_DIR)
        plot_surprise_distribution(ladris_df, fleet_df, OUT_DIR)
    else:
        print(f"\nSkipping pair comparison plots "
              f"({len(ladris_keys)} ladris-type, {len(fleet_keys)} fleet-type datasets). "
              f"Plots require exactly one of each.")

    print("\nDone.")


if __name__ == "__main__":
    main()

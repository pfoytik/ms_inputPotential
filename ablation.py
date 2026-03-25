"""
ablation.py

Ablation study isolating the contribution of each Z-PRIM component.

The paper proposes two changes relative to standard PRIM:
  (i)  SP metric — replacing the binary T90-critical label with the
       surprise score Z (high T90 + low SP) to redefine what "critical" means
  (ii) Z objective — replacing the density maximisation objective with
       mean(Z) maximisation to steer peeling toward low-SP scenarios

These two changes can be evaluated independently:

  A1: PRIM (baseline)
      - Feature selection: chi2 vs. T90-critical label
      - Objective:         density of T90-critical scenarios
      - Label:             T90 > threshold
      → Standard PRIM; reference point

  A2: PRIM + SP metric
      - Feature selection: chi2 vs. z_high label (Z > median)
      - Objective:         density of z_high scenarios
      - Label for eval:    T90 > threshold
      → Tests whether SP-informed relabelling alone (without a mean-Z objective)
        steers discovery toward surprising scenarios

  A3: Z-PRIM (no feature selection)
      - Feature selection: none (all frequency-filtered features)
      - Objective:         mean(Z) in box
      - Label for eval:    T90 > threshold
      → Tests whether chi2 preselection contributes

  A4: Z-PRIM (full)
      - Feature selection: chi2 vs. z_high label
      - Objective:         mean(Z) in box
      - Label for eval:    T90 > threshold
      → Proposed method

NOTE: For datasets where n_active_features < PRIM_N_FEATURES (chi2 cap = 200),
      chi2 selection passes all features through regardless of ranking, so A3
      and A4 will be numerically identical. This is reported as a finding:
      feature selection has no marginal effect when the feature space is small.

Outputs saved to data/ablation/:
  ablation_results.csv          bias ratio / recall / CI for all 4 conditions
  ablation_table_{key}.png      per-bin recall bar chart (4 methods × 5 bins)
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import chi2
from ema_workbench.analysis import prim as ema_prim

warnings.filterwarnings("ignore")

from analysis import N_BINS, BIN_LABELS
from baselines import (
    build_feature_matrix,
    evaluate_discovered,
    PRIM_N_FEATURES,
    PRIM_DENSITY_THRESHOLD,
)
from potential_prim import (
    compute_z,
    _VectorizedPRIM,
    MASS_MIN,
    MIN_BOX_MASS,
    MAX_PEELS,
    LAMBDA_EVAC,
    LAMBDA_SP,
)

DATA_DIR = Path(__file__).parent / "data"
ANA_DIR  = DATA_DIR / "analysis"
OUT_DIR  = DATA_DIR / "ablation"


# ---------------------------------------------------------------------------
# A1: PRIM baseline  (chi2 on T90-critical, density of T90-critical)
# ---------------------------------------------------------------------------

def run_a1_prim_baseline(X, y, z_scores, scenario_ids, labeled_df):
    """Standard PRIM: chi2 feature selection on T90-critical label, density objective."""
    n_sel = min(PRIM_N_FEATURES, X.shape[1])
    chi2_scores, _ = chi2(X, y.astype(int))
    top_idx = np.argsort(chi2_scores)[::-1][:n_sel]
    X_sel = X[:, top_idx]

    df_x = pd.DataFrame(X_sel, columns=[str(i) for i in range(n_sel)])
    p = ema_prim.Prim(df_x, y,
                      threshold=PRIM_DENSITY_THRESHOLD,
                      peel_alpha=0.05, mass_min=0.01)
    box = p.find_box()
    traj = box.peeling_trajectory

    qualifying = traj[traj["density"] >= PRIM_DENSITY_THRESHOLD]
    selected_step = qualifying.index[0] if len(qualifying) > 0 else traj["density"].idxmax()

    row = traj.loc[selected_step]
    print(f"  A1 PRIM: step={selected_step}  density={row['density']:.3f}  "
          f"coverage={row['coverage']:.3f}  n={int(row['n'])}")

    box.select(selected_step)
    box_mask = np.zeros(len(scenario_ids), dtype=bool)
    box_mask[box.yi] = True
    discovered_ids = [sid for sid, m in zip(scenario_ids, box_mask) if m]
    return discovered_ids, n_sel


# ---------------------------------------------------------------------------
# A2: PRIM + SP metric  (chi2 on z_high, density of z_high)
# ---------------------------------------------------------------------------

def run_a2_prim_sp(X, y, z_scores, scenario_ids, labeled_df):
    """PRIM with SP-informed label: chi2 and density objective applied to
    z_high (Z > median) instead of T90-critical. Tests whether relabelling
    alone steers PRIM toward surprising scenarios.
    """
    z_high = (z_scores > np.median(z_scores)).astype(int)

    n_sel = min(PRIM_N_FEATURES, X.shape[1])
    chi2_scores, _ = chi2(X, z_high)
    top_idx = np.argsort(chi2_scores)[::-1][:n_sel]
    X_sel = X[:, top_idx]

    df_x = pd.DataFrame(X_sel, columns=[str(i) for i in range(n_sel)])
    p = ema_prim.Prim(df_x, z_high.astype(bool),
                      threshold=PRIM_DENSITY_THRESHOLD,
                      peel_alpha=0.05, mass_min=0.01)
    box = p.find_box()
    traj = box.peeling_trajectory

    qualifying = traj[traj["density"] >= PRIM_DENSITY_THRESHOLD]
    selected_step = qualifying.index[0] if len(qualifying) > 0 else traj["density"].idxmax()

    row = traj.loc[selected_step]
    print(f"  A2 PRIM+SP: step={selected_step}  density={row['density']:.3f}  "
          f"coverage={row['coverage']:.3f}  n={int(row['n'])}")

    box.select(selected_step)
    box_mask = np.zeros(len(scenario_ids), dtype=bool)
    box_mask[box.yi] = True
    discovered_ids = [sid for sid, m in zip(scenario_ids, box_mask) if m]
    return discovered_ids, n_sel


# ---------------------------------------------------------------------------
# A3: Z-PRIM (no feature selection)
# ---------------------------------------------------------------------------

def run_a3_zprim_no_fs(X, y, z_scores, scenario_ids, labeled_df):
    """Z-PRIM with mean(Z) objective but NO chi2 feature selection.
    All frequency-filtered features are passed directly to Z-PRIM.
    """
    n_features = X.shape[1]
    print(f"  A3 Z-PRIM(no-FS): using all {n_features} features (no chi2)")

    vprim = _VectorizedPRIM(X, z_scores, scenario_ids,
                            mass_min_frac=MASS_MIN, max_peels=MAX_PEELS)
    discovered_ids, traj_df, selected_step = vprim.run(min_box_mass=MIN_BOX_MASS)

    row = traj_df.iloc[selected_step]
    print(f"    step={selected_step}  n={int(row['n'])}  "
          f"mass={row['mass']:.3f}  mean_Z={row['mean_z']:.4f}")
    return discovered_ids, n_features


# ---------------------------------------------------------------------------
# A4: Z-PRIM (full)
# ---------------------------------------------------------------------------

def run_a4_zprim_full(X, y, z_scores, scenario_ids, labeled_df):
    """Full Z-PRIM: chi2 feature selection on z_high, mean(Z) objective."""
    n_sel = min(PRIM_N_FEATURES, X.shape[1])
    z_high = (z_scores > np.median(z_scores)).astype(int)
    chi2_scores, _ = chi2(X, z_high)
    top_idx = np.argsort(chi2_scores)[::-1][:n_sel]
    X_sel = X[:, top_idx]
    print(f"  A4 Z-PRIM(full): chi2 on z_high, {n_sel} features")

    vprim = _VectorizedPRIM(X_sel, z_scores, scenario_ids,
                            mass_min_frac=MASS_MIN, max_peels=MAX_PEELS)
    discovered_ids, traj_df, selected_step = vprim.run(min_box_mass=MIN_BOX_MASS)

    row = traj_df.iloc[selected_step]
    print(f"    step={selected_step}  n={int(row['n'])}  "
          f"mass={row['mass']:.3f}  mean_Z={row['mean_z']:.4f}")
    return discovered_ids, n_sel


# ---------------------------------------------------------------------------
# Plot: per-bin recall across ablation conditions
# ---------------------------------------------------------------------------

def plot_ablation_bins(results, key, out_dir):
    """Grouped bar chart of per-bin recall for all 4 ablation conditions."""
    labels = [r["method"] for r in results]
    n_methods = len(labels)
    x = np.arange(N_BINS)
    width = 0.8 / n_methods

    colors = ["#90A4AE", "#66BB6A", "#FFA726", "#1565C0"]
    fig, ax = plt.subplots(figsize=(10, 5))

    for k, (r, color) in enumerate(zip(results, colors)):
        recalls = [r.get(f"bin_{i}_recall", 0.0) for i in range(1, N_BINS + 1)]
        offset = (k - n_methods / 2 + 0.5) * width
        ax.bar(x + offset, recalls, width, label=r["method"],
               color=color, alpha=0.88, edgecolor="white", linewidth=0.5)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.4,
               label="Perfect recall")
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS, rotation=15)
    ax.set_xlabel("Scenario Potential Quintile (1 = lowest SP)")
    ax.set_ylabel("Per-Bin Recall (fraction of critical scenarios discovered)")
    ax.set_title(f"Ablation Study — Per-Bin Recall   [{key}]\n"
                 "Bin 1–2 recall relative to Bin 4–5 recall reveals selection bias direction")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0, 1.15)

    path = out_dir / f"ablation_bins_{key}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Per-dataset runner
# ---------------------------------------------------------------------------

def run_ablation(cfg, out_dir):
    sim_label = cfg["label"]
    sim_key   = cfg["sim_key"]

    print(f"\n{'='*64}")
    print(f"  Ablation: {sim_label}")
    print(f"{'='*64}")

    labeled_df = pd.read_csv(cfg["labeled_csv"])
    crit_rate  = labeled_df["critical"].mean()
    print(f"  Scenarios: {len(labeled_df):,}  critical: {int(labeled_df['critical'].sum()):,}  "
          f"({crit_rate*100:.1f}%)")

    if crit_rate == 0.0 or crit_rate == 1.0:
        print("  Skipping: degenerate critical rate.")
        return []

    # Compute Z-scores
    z_all = compute_z(labeled_df)
    labeled_df = labeled_df.copy()
    labeled_df["z_score"] = z_all.values

    # Build feature matrix
    X, y, scenario_ids, segment_ids, _ = build_feature_matrix(cfg["db"], labeled_df)
    n_features = X.shape[1]

    # Align Z-scores to matrix row order
    z_map    = dict(zip(labeled_df["id"], labeled_df["z_score"]))
    z_scores = np.array([z_map[sid] for sid in scenario_ids])

    print(f"  Features: {n_features}  "
          f"(chi2 cap={PRIM_N_FEATURES}; "
          f"{'chi2 reduces features' if n_features > PRIM_N_FEATURES else 'all features pass chi2 — A3=A4'})")

    results = []

    runners = [
        ("A1: PRIM (baseline)",       run_a1_prim_baseline),
        ("A2: PRIM + SP metric",      run_a2_prim_sp),
        ("A3: Z-PRIM (no feat. sel.)",run_a3_zprim_no_fs),
        ("A4: Z-PRIM (full)",         run_a4_zprim_full),
    ]

    for label, fn in runners:
        print(f"\n[{label}]")
        try:
            disc_ids, n_used = fn(X, y, z_scores, scenario_ids, labeled_df)
            r = evaluate_discovered(label, disc_ids, labeled_df)
            r["n_features_used"] = n_used
            results.append(r)
            bias_s = f"{r['bias_ratio']:.3f}" if r['bias_ratio'] != float('inf') else "inf"
            print(f"    bias={bias_s}×  lo_pot={r['low_pot_recall']:.3f}  "
                  f"hi_pot={r['high_pot_recall']:.3f}  "
                  f"recall={r['overall_recall']:.3f}  prec={r['precision']:.3f}  "
                  f"CI={r['completeness_index']:.3f}  N={r['n_discovered_critical']}")
        except Exception as e:
            print(f"    ERROR: {e}")

    # Note equivalence of A3/A4 when all features pass chi2
    if n_features <= PRIM_N_FEATURES:
        print(f"\n  NOTE: {n_features} features ≤ chi2 cap ({PRIM_N_FEATURES}); "
              f"A3 and A4 are numerically identical.")

    plot_ablation_bins(results, sim_key, out_dir)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    from datasets import add_datasets_arg, parse_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Ablation study: isolate Z-PRIM component contributions."
    )
    add_datasets_arg(parser)
    args   = parser.parse_args()
    keys   = parse_datasets_arg(args.datasets)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for key in keys:
        cfg = get_dataset_config(key)
        if not cfg["labeled_csv"].exists():
            print(f"Skipping {key}: run analysis.py first.")
            continue
        results = run_ablation(cfg, OUT_DIR)
        for r in results:
            all_rows.append({"dataset": cfg["label"], "sim_key": key, **r})

    if not all_rows:
        print("No results to save.")
        return

    df = pd.DataFrame(all_rows)
    out_csv = OUT_DIR / "ablation_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")

    # Summary table
    print("\n" + "=" * 90)
    print("ABLATION SUMMARY")
    print("=" * 90)
    cols = ["dataset", "method", "low_pot_recall", "high_pot_recall",
            "bias_ratio", "overall_recall", "precision", "completeness_index",
            "n_discovered_critical", "n_features_used"]
    present = [c for c in cols if c in df.columns]
    print(df[present].to_string(index=False, float_format="{:.3f}".format))
    print("\nDone.")


if __name__ == "__main__":
    main()

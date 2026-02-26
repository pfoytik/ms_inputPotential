"""
potential_prim.py

Surprise-Targeted PRIM (Z-PRIM) for discovering critical-but-surprising
evacuation scenarios that standard methods miss.

Problem: Standard PRIM, CART, and RF optimize for criticality (high T90).
This finds critical scenarios regardless of scenario potential (SP), producing
a bias toward high-potential scenarios (those involving major roads that are
individually predictive of delays). Low-potential critical scenarios — the
"surprising" failures caused by combinations of minor roads — are
systematically underrepresented.

Algorithm — Z-Score PRIM:
  1. Compute the surprise metric Z for every scenario:
         Z = λ₁·normEvac − λ₂·normSP + 1
         normEvac = T90 / max(T90)     [high evac time → high Z]
         normSP   = SP / max(SP)       [low potential  → high Z]
     High Z = critical scenario caused by low-potential inputs (surprising).
  2. Select features by chi2 against z_high label (top-50% Z vs bottom-50%).
     This includes features discriminating surprising FROM expected criticality.
  3. Run vectorized greedy PRIM to maximise mean(Z) in the box.
     Unlike standard PRIM (maximise density of any critical scenario), Z-PRIM
     maximises the concentration of HIGH-SURPRISE critical scenarios, steering
     the box away from low-surprise high-SP scenarios.
  4. Select trajectory step with highest mean(Z) retaining ≥ MIN_BOX_MASS
     fraction of all scenarios.

Expected result: the discovered box contains critical scenarios distributed
more evenly across SP quintiles (lower bias_ratio) than standard PRIM.

Outputs saved to data/potential_prim/:
    {sim}_pprim_discovered.csv    discovered scenario IDs
    {sim}_pprim_trajectory.csv    Z-PRIM peeling trajectory
    pprim_results.csv             completeness metrics (both simulators)
    pprim_trajectory_{sim}.png    mean-Z vs mass trajectory plot
    bin_recall_{sim}_pprim.png    per-bin recall vs baselines
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import chi2

warnings.filterwarnings("ignore")

from analysis import N_BINS, BIN_LABELS
from baselines import (
    build_feature_matrix,
    evaluate_discovered,
    plot_bin_recall_comparison,
    PRIM_N_FEATURES,
)

DATA_DIR = Path(__file__).parent / "data"
ANA_DIR  = DATA_DIR / "analysis"
OUT_DIR  = DATA_DIR / "potential_prim"

# Surprise metric weights (matches analysis.py / publication_surprise.ipynb)
LAMBDA_EVAC = 0.5    # weight on normalised evacuation time
LAMBDA_SP   = 1.0    # weight on normalised scenario potential (negative)

# Peeling parameters
MASS_MIN    = 0.01   # stop peeling below this fraction of all scenarios
MIN_BOX_MASS = 0.05  # select trajectory step with at least this fraction
MAX_PEELS   = 1000   # maximum peel iterations


# ---------------------------------------------------------------------------
# Surprise metric
# ---------------------------------------------------------------------------

def compute_z(labeled_df, lam_evac=LAMBDA_EVAC, lam_sp=LAMBDA_SP):
    """Compute surprise score Z for all scenarios.

    Z = λ₁·normEvac − λ₂·normSP + 1
    High Z = high T90 and low SP = critical scenario with surprising cause.

    Args:
        labeled_df: DataFrame with 'output_90_hours' and 'scenario_potential'
        lam_evac:   weight on normalised evacuation time (positive)
        lam_sp:     weight on normalised scenario potential (subtracted)

    Returns:
        Series of Z values aligned to labeled_df index.
    """
    t90  = labeled_df["output_90_hours"]
    sp   = labeled_df["scenario_potential"]
    norm_evac = (t90  - t90.min())  / (t90.max()  - t90.min()  + 1e-10)
    norm_sp   = (sp   - sp.min())   / (sp.max()   - sp.min()   + 1e-10)
    return lam_evac * norm_evac - lam_sp * norm_sp + 1.0


# ---------------------------------------------------------------------------
# Vectorized PRIM with continuous objective
# ---------------------------------------------------------------------------

class _VectorizedPRIM:
    """Greedy PRIM that maximises mean(Y) in the box.

    When Y = Z-scores, this finds boxes with high mean surprise (high T90 +
    low SP). Unlike binary-density PRIM (which finds any critical scenario),
    mean-Z PRIM explicitly steers away from high-potential (low-Z) scenarios.
    """

    def __init__(self, X, y_continuous, scenario_ids,
                 mass_min_frac=MASS_MIN, max_peels=MAX_PEELS):
        self.X            = X.astype(np.float64)
        self.y            = y_continuous.astype(np.float64)
        self.scenario_ids = list(scenario_ids)
        self.n_total      = len(y_continuous)
        self.mass_min     = mass_min_frac * self.n_total
        self.max_peels    = max_peels

    def _peel_step(self, curr_mask):
        """Find the feature × direction that maximises mean(Y) in the result.

        Returns (best_feat, best_dir, best_mean_y) or (-1, -1, -inf).
        """
        X_c = self.X[curr_mask]        # (n_curr, m)
        y_c = self.y[curr_mask]        # (n_curr,) — continuous Z-scores
        n_c = X_c.shape[0]

        n_1     = X_c.sum(axis=0)      # (m,) count where x_j == 1
        y_sum_1 = X_c.T @ y_c         # (m,) Z-sum where x_j == 1

        n_0     = n_c - n_1
        y_sum_0 = float(y_c.sum()) - y_sum_1

        eps = 1e-10
        mean_y_1 = y_sum_1 / (n_1 + eps)   # mean Z if require x_j == 1
        mean_y_0 = y_sum_0 / (n_0 + eps)   # mean Z if require x_j == 0

        # Mass constraint
        mean_y_1[n_1 < self.mass_min] = -np.inf
        mean_y_0[n_0 < self.mass_min] = -np.inf

        i1 = int(np.argmax(mean_y_1))
        i0 = int(np.argmax(mean_y_0))

        if not np.isfinite(mean_y_1[i1]) and not np.isfinite(mean_y_0[i0]):
            return -1, -1, -np.inf

        if mean_y_1[i1] >= mean_y_0[i0]:
            return i1, 1, float(mean_y_1[i1])
        else:
            return i0, 0, float(mean_y_0[i0])

    def run(self, min_box_mass=MIN_BOX_MASS):
        """Peel until mass < mass_min; select step maximising mean(Y) with
        mass >= min_box_mass.

        Returns:
            discovered_ids: scenario IDs in selected box
            traj_df:        trajectory DataFrame
            selected_step:  trajectory index of selected step
        """
        curr_mask      = np.ones(self.n_total, dtype=bool)
        trajectory     = []
        peel_decisions = []

        for step in range(self.max_peels):
            n_c    = int(curr_mask.sum())
            mean_y = float(self.y[curr_mask].mean()) if n_c > 0 else 0.0
            mass   = n_c / self.n_total

            trajectory.append({
                "step": step, "n": n_c, "mass": mass, "mean_z": mean_y,
            })

            if n_c <= self.mass_min:
                break

            best_feat, best_dir, best_mean = self._peel_step(curr_mask)
            if best_feat < 0:
                break

            peel_decisions.append((best_feat, best_dir))
            x_col = self.X[:, best_feat].astype(bool)
            curr_mask = curr_mask & x_col if best_dir == 1 else curr_mask & ~x_col

        traj_df = pd.DataFrame(trajectory)

        # Select step: maximise mean(Z) with mass >= min_box_mass
        min_n = min_box_mass * self.n_total
        valid = traj_df[traj_df["n"] >= min_n]
        if len(valid) > 0:
            selected_step = int(valid["mean_z"].idxmax())
        else:
            selected_step = int(traj_df["mean_z"].idxmax())

        # Reconstruct box by replaying peel decisions
        final_mask = np.ones(self.n_total, dtype=bool)
        for feat, direc in peel_decisions[:selected_step]:
            x_col = self.X[:, feat].astype(bool)
            final_mask = final_mask & x_col if direc == 1 else final_mask & ~x_col

        discovered_ids = [
            sid for sid, m in zip(self.scenario_ids, final_mask) if m
        ]

        row = traj_df.iloc[selected_step]
        print(f"    step={selected_step:4d}  n={int(row['n']):6,}  "
              f"mass={row['mass']:.3f}  mean_Z={row['mean_z']:.4f}  "
              f"(n_steps={len(traj_df)})")

        return discovered_ids, traj_df, selected_step


# ---------------------------------------------------------------------------
# Z-PRIM runner
# ---------------------------------------------------------------------------

def run_z_prim(X, y, z_scores, scenario_ids, labeled_df,
               n_features=PRIM_N_FEATURES,
               mass_min=MASS_MIN, min_box_mass=MIN_BOX_MASS,
               max_peels=MAX_PEELS):
    """Run Z-score PRIM: find the box with highest mean surprise (Z).

    Feature selection uses chi2 against the z_high label (top-50% Z vs
    bottom-50%), which includes features discriminating surprising scenarios
    from expected-critical scenarios — not just any critical scenario.

    Args:
        X:            binary feature matrix (n, m)
        y:            critical labels (n,), bool — used only for reference
        z_scores:     continuous Z-score array (n,)
        scenario_ids: list of scenario IDs aligned with X rows
        labeled_df:   full labeled DataFrame
        n_features:   chi2 top-k features to select
        mass_min:     peeling stopping fraction
        min_box_mass: step-selection minimum mass fraction
        max_peels:    maximum peel iterations

    Returns:
        discovered_ids: list of scenario IDs in discovered box
        traj_df:        trajectory DataFrame
        selected_step:  trajectory step selected
        top_idx:        column indices selected by chi2
    """
    # Feature selection: chi2 against z_high (cap at available features)
    n_sel = min(n_features, X.shape[1])
    z_high = (z_scores > np.median(z_scores)).astype(int)
    chi2_scores, _ = chi2(X, z_high)
    top_idx = np.argsort(chi2_scores)[::-1][:n_sel]
    X_sel = X[:, top_idx]
    print(f"  Chi2 preselection ({n_sel} features) against z_high label")

    vprim = _VectorizedPRIM(
        X_sel, z_scores, scenario_ids,
        mass_min_frac=mass_min,
        max_peels=max_peels,
    )
    discovered_ids, traj_df, selected_step = vprim.run(min_box_mass=min_box_mass)

    return discovered_ids, traj_df, selected_step, top_idx


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_trajectory(traj_df, sim_label, out_dir):
    """Plot mean(Z) vs mass along the peeling trajectory."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_z, ax_n = axes

    ax_z.plot(traj_df["mass"], traj_df["mean_z"], "o-",
              color="steelblue", linewidth=1.5, markersize=3)

    # Mark selected step
    min_n = MIN_BOX_MASS * traj_df["n"].max()
    valid = traj_df[traj_df["n"] >= min_n]
    if len(valid) > 0:
        sel_idx = valid["mean_z"].idxmax()
        ax_z.scatter(traj_df.loc[sel_idx, "mass"], traj_df.loc[sel_idx, "mean_z"],
                     s=120, color="firebrick", zorder=5, label="Selected step")

    ax_z.set_xlabel("Box Mass (fraction of all scenarios)")
    ax_z.set_ylabel("Mean Surprise Score (Z)")
    ax_z.set_title(f"Z-PRIM Peeling Trajectory — {sim_label}")
    ax_z.legend(fontsize=9)

    ax_n.plot(traj_df["step"], traj_df["n"], color="darkorange", linewidth=1.5)
    ax_n.set_xlabel("Peeling Step")
    ax_n.set_ylabel("Scenarios in Box")
    ax_n.set_title(f"Box Size Along Trajectory — {sim_label}")

    fig.suptitle(
        f"Surprise-Targeted PRIM (Z-PRIM) — {sim_label}\n"
        f"Objective: maximise mean(Z = 0.5·normEvac − 1.0·normSP + 1)",
        fontsize=10
    )
    fig.tight_layout()

    path = out_dir / f"pprim_trajectory_{sim_label.lower()}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_bin_recall_with_baselines(pprim_result, baseline_csv, sim_label, out_dir):
    """Per-bin recall: Z-PRIM + all baselines."""
    results = []
    if baseline_csv.exists():
        base_df = pd.read_csv(baseline_csv)
        for _, row in base_df[base_df["simulator"] == sim_label].iterrows():
            results.append(dict(row))
    else:
        print(f"  Warning: {baseline_csv} not found")

    results.append(pprim_result)
    plot_bin_recall_comparison(
        results,
        f"{sim_label} — Z-PRIM vs Baselines",
        out_dir,
    )


# ---------------------------------------------------------------------------
# Per-simulator runner
# ---------------------------------------------------------------------------

def run_for_simulator(cfg, out_dir):
    """Run Z-PRIM for one simulator."""
    sim_label = cfg["label"]
    sim_key   = cfg["sim_key"]

    print(f"\n{'='*60}")
    print(f"  Simulator: {sim_label} — Z-Score PRIM")
    print(f"{'='*60}")

    labeled_df = pd.read_csv(cfg["labeled_csv"])
    print(f"  Labeled scenarios: {len(labeled_df):,}  "
          f"(critical: {int(labeled_df['critical'].sum()):,})")

    # Compute Z-scores for all scenarios
    z_all = compute_z(labeled_df)
    labeled_df = labeled_df.copy()
    labeled_df["z_score"] = z_all.values
    print(f"  Z-score range: [{z_all.min():.3f}, {z_all.max():.3f}]  "
          f"mean={z_all.mean():.3f}")
    print(f"  Z-score above median: "
          f"{(z_all > z_all.median()).sum():,} scenarios")

    print("\nBuilding feature matrix...")
    X, y, scenario_ids, segment_ids, _ = build_feature_matrix(cfg["db"], labeled_df)

    # Align Z-scores to scenario_ids order
    z_map = dict(zip(labeled_df["id"], labeled_df["z_score"]))
    z_scores = np.array([z_map[sid] for sid in scenario_ids])
    print(f"  Z aligned to matrix: mean={z_scores.mean():.4f}  "
          f"max={z_scores.max():.4f}")

    print(f"\nRunning Z-PRIM  "
          f"(λ_evac={LAMBDA_EVAC}, λ_sp={LAMBDA_SP}, "
          f"min_box_mass={MIN_BOX_MASS}, max_peels={MAX_PEELS})...")

    discovered_ids, traj_df, selected_step, _ = run_z_prim(
        X, y, z_scores, scenario_ids, labeled_df,
        n_features=PRIM_N_FEATURES,
        mass_min=MASS_MIN,
        min_box_mass=MIN_BOX_MASS,
        max_peels=MAX_PEELS,
    )

    # Evaluate
    method_label = (f"Z-PRIM (λ_e={LAMBDA_EVAC}, λ_sp={LAMBDA_SP})")
    results = evaluate_discovered(method_label, discovered_ids, labeled_df)

    # Print summary
    print(f"\n  Results for {sim_label}:")
    print(f"    n_discovered          = {results['n_discovered']:,}")
    print(f"    n_discovered_critical = {results['n_discovered_critical']:,}")
    print(f"    overall_recall        = {results['overall_recall']:.3f}")
    print(f"    precision             = {results['precision']:.3f}")
    print(f"    low_pot_recall        = {results['low_pot_recall']:.3f}")
    print(f"    high_pot_recall       = {results['high_pot_recall']:.3f}")
    bias = results['bias_ratio']
    bias_s = f"{bias:.3f}x" if bias != float('inf') else "inf"
    print(f"    bias_ratio            = {bias_s}")
    print(f"    entropy_norm          = {results['entropy_norm']:.3f}")
    print(f"    completeness_index    = {results['completeness_index']:.3f}")

    print(f"\n  Per-bin recall:")
    for i in range(1, N_BINS + 1):
        r_i = results.get(f"bin_{i}_recall", 0.0)
        c_i = results.get(f"bin_{i}_count", 0)
        print(f"    Bin {i} ({BIN_LABELS[i-1]:9s}): "
              f"recall={r_i:.3f}  n_critical={c_i}")

    # Z-score statistics within discovered vs. not discovered
    disc_set = set(discovered_ids)
    disc_mask = labeled_df["id"].isin(disc_set)
    z_disc    = labeled_df.loc[disc_mask, "z_score"]
    z_notdisc = labeled_df.loc[~disc_mask, "z_score"]
    sp_disc   = labeled_df.loc[disc_mask & labeled_df["critical"],
                               "scenario_potential"]
    print(f"\n  Z-score in discovered: mean={z_disc.mean():.4f}  "
          f"vs. not discovered: {z_notdisc.mean():.4f}")
    print(f"  SP of discovered critical: mean={sp_disc.mean():.6f}  "
          f"(full critical mean="
          f"{labeled_df.loc[labeled_df['critical'], 'scenario_potential'].mean():.6f})")

    # Save outputs
    pd.DataFrame({"id": discovered_ids}).to_csv(
        out_dir / f"{sim_key}_pprim_discovered.csv", index=False
    )
    traj_df.to_csv(out_dir / f"{sim_key}_pprim_trajectory.csv", index=False)

    # Plots
    plot_trajectory(traj_df, sim_label, out_dir)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    from datasets import add_datasets_arg, parse_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Run Surprise-Targeted PRIM (Z-PRIM) scenario discovery."
    )
    add_datasets_arg(parser)
    args = parser.parse_args()
    dataset_keys = parse_datasets_arg(args.datasets)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_csv = DATA_DIR / "baselines" / "comparison_table.csv"

    all_results = {}

    for key in dataset_keys:
        cfg = get_dataset_config(key)
        if not cfg["labeled_csv"].exists():
            print(f"Skipping {key}: labeled CSV not found. "
                  f"Run analysis.py --datasets {key} first.")
            continue
        results = run_for_simulator(cfg, OUT_DIR)
        all_results[cfg["label"]] = results
        plot_bin_recall_with_baselines(results, baseline_csv, cfg["label"], OUT_DIR)

    # Save results table
    rows = [{"simulator": sim, **r} for sim, r in all_results.items()]
    pd.DataFrame(rows).to_csv(OUT_DIR / "pprim_results.csv", index=False)
    print(f"\n  Saved: pprim_results.csv")

    # Final comparison summary
    print("\n" + "=" * 80)
    print("Z-PRIM vs BASELINE COMPARISON")
    print("=" * 80)

    if baseline_csv.exists():
        base_df = pd.read_csv(baseline_csv)
        for sim_label, r_pprim in all_results.items():
            print(f"\n{sim_label}:")
            print(f"  {'Method':<40} {'LoPot':>7} {'HiPot':>7} "
                  f"{'Bias':>7} {'Entropy':>8} {'CI':>8} {'N_crit':>8}")
            print(f"  {'-'*40} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8} {'-'*8}")
            sim_rows = base_df[base_df["simulator"] == sim_label]
            for _, row in sim_rows.iterrows():
                bias_s = (f"{row['bias_ratio']:.2f}x"
                          if row['bias_ratio'] != float('inf') else "    inf")
                print(f"  {row['method']:<40} {row['low_pot_recall']:>7.3f} "
                      f"{row['high_pot_recall']:>7.3f} {bias_s:>7} "
                      f"{row['entropy_norm']:>8.3f} "
                      f"{row['completeness_index']:>8.3f} "
                      f"{row['n_discovered_critical']:>8,}")
            bias_pp = (f"{r_pprim['bias_ratio']:.2f}x"
                       if r_pprim['bias_ratio'] != float('inf') else "    inf")
            print(f"  {r_pprim['method']:<40} "
                  f"{r_pprim['low_pot_recall']:>7.3f} "
                  f"{r_pprim['high_pot_recall']:>7.3f} {bias_pp:>7} "
                  f"{r_pprim['entropy_norm']:>8.3f} "
                  f"{r_pprim['completeness_index']:>8.3f} "
                  f"{r_pprim['n_discovered_critical']:>8,}")
    else:
        for sim_label, r in all_results.items():
            bias_s = (f"{r['bias_ratio']:.2f}x"
                      if r['bias_ratio'] != float('inf') else "inf")
            print(f"\n{sim_label}: {r['method']}")
            print(f"  lo={r['low_pot_recall']:.3f}  hi={r['high_pot_recall']:.3f}  "
                  f"bias={bias_s}  entropy={r['entropy_norm']:.3f}  "
                  f"CI={r['completeness_index']:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()

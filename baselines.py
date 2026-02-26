"""
baselines.py

Implements and evaluates baseline scenario discovery methods for comparison
against the Scenario Potential approach in the paper.

Methods:
  1. Standard PRIM  — EMA Workbench PRIM, criticality-maximizing only (no
                      potential weighting). Expected bias: discovers tight
                      pockets of high-density critical scenarios concentrated
                      in high-potential bins.
  2. CART           — sklearn DecisionTreeClassifier. Greedy splits expected
                      to commit early to high-potential (most predictive)
                      segments, missing low-potential interactions.
  3. Random Forest  — sklearn RandomForestClassifier. Most accurate predictor
                      but black-box; feature importances skew high-potential.

For each method, "discovered scenarios" are scenarios the method identifies
as critical (predicted or found in a PRIM box). Completeness metrics are
then computed on those discovered sets and compared against the full critical
scenario set (the reference).

Outputs saved to data/baselines/:
  - {sim}_feature_matrix.npz         sparse feature matrix
  - {sim}_prim_discovered.csv        scenario IDs in PRIM box
  - {sim}_cart_results.csv           per-scenario CART predictions
  - {sim}_rf_results.csv             per-scenario RF predictions
  - {sim}_rf_feature_importance.csv  segment-level importances
  - comparison_table.csv             completeness metrics for all methods
  - prim_trajectory_{sim}.png        PRIM peeling trajectory
  - completeness_comparison.png      bar chart comparing all methods
"""

import pickle
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_selection import chi2
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

warnings.filterwarnings("ignore")

from ema_workbench.analysis import prim as ema_prim

from analysis import (
    assign_sp_bins,
    compute_coverage,
    compute_entropy,
    compute_sp_diversity,
    compute_completeness_index,
    N_BINS,
    BIN_LABELS,
)

DATA_DIR  = Path(__file__).parent / "data"
ANA_DIR   = DATA_DIR / "analysis"
OUT_DIR   = DATA_DIR / "baselines"

# Minimum number of scenarios a segment must appear in to be included
# as a feature. Keeps the matrix tractable and removes near-zero-variance cols.
MIN_SEGMENT_FREQ = 50

# Number of top features (by chi2) passed to PRIM. PRIM scales as O(features)
# per peel, so we pre-select the most discriminative features.
PRIM_N_FEATURES = 200

# PRIM peeling trajectory selection: pick the step where density first
# exceeds this threshold. Balances density vs. coverage.
PRIM_DENSITY_THRESHOLD = 0.70



# ---------------------------------------------------------------------------
# Feature matrix construction
# ---------------------------------------------------------------------------

def build_feature_matrix(db_path, labeled_df, min_freq=MIN_SEGMENT_FREQ,
                         output_in_seconds=False):
    """Build binary feature matrix X and label vector y from a scenario DB.

    Rows = scenarios (aligned with labeled_df by ID).
    Columns = road segments blocked in at least min_freq scenarios.
    X[i, j] = 1 if scenario i blocks segment j, else 0.

    Scenarios in labeled_df but absent from DB are dropped with a warning.
    Scenarios in DB but absent from labeled_df are excluded (no label).

    Args:
        db_path: Path to SQLite DB.
        labeled_df: DataFrame from analysis.py with 'id', 'critical',
                    'scenario_potential', 'sp_bin' columns.
        min_freq: Minimum blocking frequency to include a segment.
        output_in_seconds: Unused here (T90 already in labeled_df).

    Returns:
        X (np.ndarray, float64): shape (n_scenarios, n_features)
        y (np.ndarray, bool):    critical labels aligned with X rows
        scenario_ids (list):     scenario IDs aligned with X rows
        segment_ids (list):      segment IDs aligned with X columns
        seg_freq (dict):         {seg_id: count} for all observed segments
    """
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT id, input FROM scenarios WHERE output_90 > 0"
    ).fetchall()
    conn.close()

    # Index labeled scenarios for fast lookup
    labeled_set = set(labeled_df["id"])
    label_map = dict(zip(labeled_df["id"], labeled_df["critical"].astype(bool)))

    # First pass: count segment frequencies and collect blocking patterns
    seg_freq = {}
    id_to_blocked = {}
    for row in rows:
        sid = row[0]
        if sid not in labeled_set:
            continue
        blocked = pickle.loads(row[1])
        id_to_blocked[sid] = blocked
        for s in blocked:
            seg_freq[s] = seg_freq.get(s, 0) + 1

    # Select active features
    active_segs = sorted(s for s, c in seg_freq.items() if c >= min_freq)
    seg_idx = {s: i for i, s in enumerate(active_segs)}

    # Build matrix
    id_order = sorted(id_to_blocked.keys())
    n, m = len(id_order), len(active_segs)
    X = np.zeros((n, m), dtype=np.float64)
    y = np.zeros(n, dtype=bool)

    for i, sid in enumerate(id_order):
        y[i] = label_map[sid]
        for s in id_to_blocked[sid]:
            if s in seg_idx:
                X[i, seg_idx[s]] = 1.0

    print(f"  Feature matrix: {n} scenarios × {m} segments "
          f"(density={X.mean():.4f})")
    print(f"  Critical: {y.sum():,} / {len(y):,} ({y.mean()*100:.1f}%)")

    return X, y, id_order, active_segs, seg_freq


def get_labeled_subset(scenario_ids, labeled_df):
    """Return rows of labeled_df aligned to scenario_ids order."""
    idx = labeled_df.set_index("id")
    return idx.loc[scenario_ids].reset_index()


# ---------------------------------------------------------------------------
# Method 1: Standard PRIM
# ---------------------------------------------------------------------------

def run_prim_baseline(X, y, scenario_ids, labeled_df,
                      n_features=PRIM_N_FEATURES,
                      density_threshold=PRIM_DENSITY_THRESHOLD):
    """Run standard PRIM (criticality-maximizing, no potential weighting).

    Pre-selects the top-n_features most discriminative segments (chi2) to keep
    PRIM tractable. Then runs EMA Workbench PRIM and selects the box at the
    first peeling step where density >= density_threshold.

    Returns:
        discovered_ids (list): scenario IDs discovered (inside PRIM box)
        trajectory (pd.DataFrame): full peeling trajectory
        selected_step (int): which trajectory step was selected
        top_segs (list): segment IDs used as PRIM features (chi2-selected)
    """
    # Feature selection (cap at available features)
    n_available = X.shape[1]
    n_sel = min(n_features, n_available)
    chi2_scores, _ = chi2(X, y.astype(int))
    top_idx = np.argsort(chi2_scores)[::-1][:n_sel]
    X_sel = X[:, top_idx]
    top_segs = [None] * n_sel  # placeholder; caller resolves via top_idx
    df_x = pd.DataFrame(X_sel, columns=[str(i) for i in range(n_sel)])

    # Run PRIM
    p = ema_prim.Prim(
        df_x, y,
        threshold=density_threshold,
        peel_alpha=0.05,
        mass_min=0.01,
    )
    box = p.find_box()
    traj = box.peeling_trajectory

    # Select trajectory step: first where density >= threshold, else best
    qualifying = traj[traj["density"] >= density_threshold]
    if len(qualifying) > 0:
        selected_step = qualifying.index[0]
    else:
        selected_step = traj["density"].idxmax()

    row = traj.loc[selected_step]
    print(f"  PRIM selected step {selected_step}: "
          f"density={row['density']:.3f}, coverage={row['coverage']:.3f}, "
          f"mass={row['mass']:.3f}, n={int(row['n'])}")

    # Recover scenario IDs in the box at the selected step
    box.select(selected_step)
    box_mask = np.zeros(len(scenario_ids), dtype=bool)
    box_mask[box.yi] = True
    discovered_ids = [sid for sid, m in zip(scenario_ids, box_mask) if m]

    return discovered_ids, traj, selected_step, top_idx


# ---------------------------------------------------------------------------
# Method 2: CART
# ---------------------------------------------------------------------------

def run_cart(X, y, scenario_ids, max_depth=5, min_samples_leaf=50):
    """Fit a CART classifier and return predicted-critical scenario IDs.

    Predicted-critical scenarios form the "discovered" set. Greedy splitting
    is expected to commit to high-potential (most predictive) segments early,
    missing low-potential interactions.

    Returns:
        discovered_ids (list): scenario IDs predicted as critical
        model (DecisionTreeClassifier): fitted model
        feature_importances (np.ndarray): per-feature Gini importance
    """
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=42,
    )
    clf.fit(X, y)
    preds = clf.predict(X).astype(bool)

    print(f"  CART: {preds.sum():,} predicted critical "
          f"({preds.mean()*100:.1f}%), "
          f"train accuracy={( preds == y ).mean()*100:.1f}%")

    discovered_ids = [sid for sid, p in zip(scenario_ids, preds) if p]
    return discovered_ids, clf, clf.feature_importances_


# ---------------------------------------------------------------------------
# Method 3: Random Forest
# ---------------------------------------------------------------------------

def run_rf(X, y, scenario_ids, n_estimators=100, max_depth=8):
    """Fit a Random Forest classifier and return predicted-critical scenario IDs.

    Also returns segment-level feature importances (mean decrease in impurity)
    which are expected to be dominated by high-potential segments.

    Returns:
        discovered_ids (list): scenario IDs predicted as critical
        model (RandomForestClassifier): fitted model
        feature_importances (np.ndarray): per-feature importance
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)
    preds = clf.predict(X).astype(bool)

    print(f"  RF:   {preds.sum():,} predicted critical "
          f"({preds.mean()*100:.1f}%), "
          f"train accuracy={(preds == y).mean()*100:.1f}%")

    discovered_ids = [sid for sid, p in zip(scenario_ids, preds) if p]
    return discovered_ids, clf, clf.feature_importances_


# ---------------------------------------------------------------------------
# Completeness evaluation
# ---------------------------------------------------------------------------

def evaluate_discovered(method_label, discovered_ids, labeled_df):
    """Compute completeness metrics for a set of discovered scenario IDs.

    Primary metrics use per-bin recall rather than binary coverage. Binary
    coverage is trivially 1.0 for any method that discovers a reasonable
    number of scenarios from a balanced dataset, because quintile bins each
    contain ~20% of scenarios and any sample will hit all bins. Per-bin
    recall exposes the real bias: whether high-potential bins (4-5) are
    discovered at higher rates than low-potential bins (1-2).

    Key metrics:
        bin_recall_{i}     : discovered_critical_in_bin_i / total_critical_in_bin_i
        low_pot_recall     : mean recall across bins 1-2 (low potential)
        high_pot_recall    : mean recall across bins 4-5 (high potential)
        bias_ratio         : high_pot_recall / low_pot_recall  (>1 = high-pot bias)
        entropy_norm       : entropy of bin recall distribution (1.0 = no bias)
        completeness_index : composite CI using per-bin recall fractions

    Args:
        method_label: string name for the method.
        discovered_ids: list of scenario IDs that the method discovered.
        labeled_df: full labeled DataFrame with 'sp_bin', 'critical' columns.

    Returns:
        dict of completeness metrics.
    """
    disc_set = set(discovered_ids)
    discovered_df = labeled_df[labeled_df["id"].isin(disc_set)].copy()

    n_disc       = len(discovered_df)
    n_disc_crit  = int(discovered_df["critical"].sum())
    n_total_crit = int(labeled_df["critical"].sum())

    # Per-bin recall: fraction of critical scenarios in each bin that are discovered
    total_per_bin = (
        labeled_df[labeled_df["critical"]]["sp_bin"]
        .value_counts()
        .reindex(range(1, N_BINS + 1), fill_value=0)
        .sort_index()
    )
    disc_per_bin = (
        discovered_df[discovered_df["critical"]]["sp_bin"]
        .value_counts()
        .reindex(range(1, N_BINS + 1), fill_value=0)
        .sort_index()
    ) if n_disc > 0 else pd.Series(0, index=range(1, N_BINS + 1))

    bin_recall = (disc_per_bin / total_per_bin.replace(0, np.nan)).fillna(0.0)

    low_pot_recall  = float(bin_recall[[1, 2]].mean())
    high_pot_recall = float(bin_recall[[4, 5]].mean())
    bias_ratio      = round(high_pot_recall / low_pot_recall, 3) \
                      if low_pot_recall > 0 else float("inf")

    if n_disc == 0:
        return {
            "method": method_label, "n_discovered": 0,
            "n_discovered_critical": 0, "overall_recall": 0.0,
            "precision": 0.0, "low_pot_recall": 0.0,
            "high_pot_recall": 0.0, "bias_ratio": float("inf"),
            "entropy_norm": 0.0, "sp_diversity": 0.0,
            "completeness_index": 0.0,
            **{f"bin_{i}_recall": 0.0 for i in range(1, N_BINS + 1)},
            **{f"bin_{i}_count": 0 for i in range(1, N_BINS + 1)},
        }

    # Completeness on the critical scenarios within the discovered set
    disc_crit_df = discovered_df[discovered_df["critical"]].copy()
    _, H_norm    = compute_entropy(disc_crit_df)
    diversity    = compute_sp_diversity(disc_crit_df)

    # Redefine coverage using per-bin recall: fraction of bins with recall > 0
    coverage = (bin_recall > 0).sum() / N_BINS
    ci       = compute_completeness_index(coverage, diversity, H_norm)

    return {
        "method":                 method_label,
        "n_discovered":           n_disc,
        "n_discovered_critical":  n_disc_crit,
        "overall_recall":         round(n_disc_crit / n_total_crit, 4),
        "precision":              round(n_disc_crit / n_disc, 4) if n_disc else 0.0,
        "low_pot_recall":         round(low_pot_recall, 4),
        "high_pot_recall":        round(high_pot_recall, 4),
        "bias_ratio":             bias_ratio,
        "entropy_norm":           round(H_norm, 4),
        "sp_diversity":           round(diversity, 4),
        "completeness_index":     round(ci, 4),
        **{f"bin_{i}_recall": round(float(bin_recall[i]), 4)
           for i in range(1, N_BINS + 1)},
        **{f"bin_{i}_count": int(disc_per_bin[i])
           for i in range(1, N_BINS + 1)},
    }


# ---------------------------------------------------------------------------
# Importance vs. potential correlation
# ---------------------------------------------------------------------------

def analyze_importance_bias(importances, segment_ids, segment_potential,
                            method_label, sim_label):
    """Compute Spearman correlation between feature importance and segment potential.

    A positive correlation confirms that methods rank high-capacity road segments
    (high potential) as more important — the selection bias this paper addresses.

    Returns dict with correlation stats and top-segment potential summary.
    """
    from scipy.stats import spearmanr

    potentials = np.array([segment_potential.get(s, 0.0) for s in segment_ids])
    nz = importances > 0
    if nz.sum() < 3:
        return {"method": method_label, "simulator": sim_label,
                "n_nonzero_features": int(nz.sum()), "spearman_r": None, "p_value": None}

    r, p = spearmanr(importances[nz], potentials[nz])
    top10_mean_pot = float(np.mean(potentials[np.argsort(importances)[::-1][:10]]))
    bot10_mean_pot = float(np.mean(potentials[np.argsort(importances)[:10]]))

    return {
        "method":                method_label,
        "simulator":             sim_label,
        "n_nonzero_features":    int(nz.sum()),
        "spearman_r":            round(r, 4),
        "p_value":               round(p, 6),
        "top10_mean_potential":  round(top10_mean_pot, 2),
        "bot10_mean_potential":  round(bot10_mean_pot, 2),
        "potential_ratio":       round(top10_mean_pot / bot10_mean_pot, 3)
                                 if bot10_mean_pot > 0 else float("inf"),
    }


def full_critical_reference(labeled_df, sim_label):
    """Completeness metrics for the full critical scenario set (reference)."""
    return evaluate_discovered(
        f"Full Critical Set ({sim_label})",
        labeled_df.loc[labeled_df["critical"], "id"].tolist(),
        labeled_df,
    )


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_prim_trajectory(trajectory, selected_step, sim_label, out_dir):
    """Plot PRIM peeling trajectory: density vs coverage."""
    traj = trajectory.copy()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(traj["coverage"], traj["density"],
            "o-", color="steelblue", linewidth=1.5, markersize=5, label="Peeling steps")
    ax.scatter(traj.loc[selected_step, "coverage"],
               traj.loc[selected_step, "density"],
               s=120, color="firebrick", zorder=5, label=f"Selected (step {selected_step})")
    ax.axhline(PRIM_DENSITY_THRESHOLD, color="gray", linestyle="--",
               linewidth=1, label=f"Density threshold ({PRIM_DENSITY_THRESHOLD})")
    ax.set_xlabel("Coverage (fraction of critical scenarios in box)")
    ax.set_ylabel("Density (fraction of box that is critical)")
    ax.set_title(f"PRIM Peeling Trajectory — {sim_label}")
    ax.legend(fontsize=9)
    fig.tight_layout()

    path = out_dir / f"prim_trajectory_{sim_label.lower()}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_bin_recall_comparison(results, sim_label, out_dir):
    """Bar chart comparing per-bin recall across methods.

    Per-bin recall (discovered_critical_in_bin / total_critical_in_bin) is the
    key metric: values below 1.0 mean the method under-discovers critical
    scenarios in that potential bin. Methods biased toward high-potential
    segments will show lower recall in bins 1-2 (low potential) vs bins 4-5.
    """
    methods = [r["method"] for r in results]
    n_methods = len(methods)
    x = np.arange(N_BINS)
    width = 0.8 / n_methods

    colors = ["steelblue", "firebrick", "darkorange", "seagreen", "purple"]
    fig, ax = plt.subplots(figsize=(11, 5))

    for k, (r, color) in enumerate(zip(results, colors)):
        recalls = [r.get(f"bin_{i}_recall", 0.0) for i in range(1, N_BINS + 1)]
        offset = (k - n_methods / 2 + 0.5) * width
        ax.bar(x + offset, recalls, width, label=r["method"],
               color=color, alpha=0.8, edgecolor="white", linewidth=0.4)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5,
               label="Perfect recall")
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS, rotation=15)
    ax.set_xlabel("Potential Bin (quintile, 1=lowest SP)")
    ax.set_ylabel("Per-Bin Recall (fraction of critical scenarios discovered)")
    ax.set_title(f"Per-Bin Recall by Method — {sim_label}\n"
                 "Low recall in bins 1-2 = selection bias toward high-potential scenarios")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0, 1.1)
    fig.tight_layout()

    path = out_dir / f"bin_recall_{sim_label.lower()}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_completeness_comparison(all_results, out_dir):
    """Spider/radar-like bar chart of completeness metrics across all methods."""
    metrics = ["coverage", "entropy_norm", "sp_diversity", "completeness_index"]
    metric_labels = ["Coverage", "Entropy\n(norm)", "SP\nDiversity", "Completeness\nIndex"]

    n_metrics = len(metrics)
    colors = ["steelblue", "firebrick", "darkorange", "seagreen", "purple",
              "mediumpurple", "teal", "saddlebrown"]

    fig, axes = plt.subplots(1, len(all_results), figsize=(5 * len(all_results), 5),
                             sharey=True)
    if len(all_results) == 1:
        axes = [axes]

    for ax, (sim_label, results) in zip(axes, all_results.items()):
        x = np.arange(n_metrics)
        width = 0.8 / len(results)

        for k, (r, color) in enumerate(zip(results, colors)):
            vals = [r.get(m, 0.0) for m in metrics]
            offset = (k - len(results) / 2 + 0.5) * width
            ax.bar(x + offset, vals, width, label=r["method"],
                   color=color, alpha=0.8, edgecolor="white", linewidth=0.4)

        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title(sim_label)
        ax.set_ylabel("Score" if ax == axes[0] else "")
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("Completeness Metrics by Method", fontsize=12, fontweight="bold")
    fig.tight_layout()

    path = out_dir / "completeness_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_feature_importances(importances, segment_ids, sim_label,
                             segment_potential, method_label, out_dir, top_n=20):
    """Bar chart of top-N feature importances colored by segment potential."""
    top_n = min(top_n, len(segment_ids))   # cap at available features
    top_idx = np.argsort(importances)[::-1][:top_n]
    top_segs = [segment_ids[i] for i in top_idx]
    top_imp  = importances[top_idx]
    top_pot  = np.array([segment_potential.get(s, 0.0) for s in top_segs])

    # Normalize potential for coloring
    pot_norm = (top_pot - top_pot.min()) / (top_pot.max() - top_pot.min() + 1e-10)
    colors = plt.cm.RdYlGn(pot_norm)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(top_n), top_imp, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(top_n))
    ax.set_xticklabels([str(s) for s in top_segs], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Segment ID")
    ax.set_ylabel("Feature Importance")
    ax.set_title(f"{method_label} Feature Importances — {sim_label}\n"
                 "(color: green=high potential, red=low potential)")

    sm = plt.cm.ScalarMappable(cmap="RdYlGn",
                                norm=plt.Normalize(top_pot.min(), top_pot.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Segment Potential (lanes × speed)")

    fig.tight_layout()
    path = out_dir / f"{method_label.lower()}_importances_{sim_label.lower()}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ---------------------------------------------------------------------------
# Per-simulator runner
# ---------------------------------------------------------------------------

def run_for_simulator(cfg, out_dir):
    """Run all baseline methods for one simulator. Returns list of result dicts."""
    sim_label = cfg["label"]
    sim_key   = cfg["sim_key"]
    print(f"\n{'='*60}")
    print(f"  Simulator: {sim_label}")
    print(f"{'='*60}")

    # Load labeled data (already has sp_bin from analysis.py)
    labeled_df = pd.read_csv(cfg["labeled_csv"])
    print(f"  Labeled scenarios: {len(labeled_df):,}  "
          f"(critical: {labeled_df['critical'].sum():,})")

    # Build feature matrix
    print("\nBuilding feature matrix...")
    X, y, scenario_ids, segment_ids, seg_freq = build_feature_matrix(
        cfg["db"], labeled_df
    )

    # Load per-segment potentials for importance plots (reload network)
    if cfg["sim_type"] == "ladris":
        import json
        with open(cfg["network_path"]) as f:
            network = json.load(f)
        seg_potential = {
            seg["AC91D0B60F78BEFB85DE39CD9C3D2623"]: seg["num_lanes"] * seg["speed_mph"]
            for seg in network
        }
    else:
        import xml.etree.ElementTree as ET
        tree = ET.parse(cfg["segments_path"])
        seg_potential = {
            seg.find("ID").text: int(seg.find("Number_of_Lanes").text) * int(seg.find("Freeflow_Speed").text)
            for seg in tree.getroot().findall("Segment")
        }

    results = []

    # Reference: full critical set
    ref = full_critical_reference(labeled_df, sim_label)
    results.append(ref)
    print(f"\n[Reference: Full Critical Set]")
    print(f"  n={ref['n_discovered_critical']}, "
          f"lo_recall={ref['low_pot_recall']:.3f}, hi_recall={ref['high_pot_recall']:.3f}, entropy={ref['entropy_norm']:.3f}, "
          f"CI={ref['completeness_index']:.3f}")

    # Skip discovery methods if labels are degenerate (all critical or all non-critical)
    crit_rate = y.mean()
    if crit_rate == 0.0 or crit_rate == 1.0:
        print(f"\n  Skipping PRIM/CART/RF: critical rate = {crit_rate*100:.0f}% "
              f"(discovery methods require both classes).")
        return results

    # --- PRIM ---
    print(f"\nRunning Standard PRIM (top {PRIM_N_FEATURES} features by chi2)...")
    prim_ids, prim_traj, prim_step, prim_top_idx = run_prim_baseline(
        X, y, scenario_ids, labeled_df
    )
    prim_results = evaluate_discovered(f"PRIM (standard)", prim_ids, labeled_df)
    results.append(prim_results)
    print(f"  Completeness: lo_recall={prim_results['low_pot_recall']:.3f}, hi_recall={prim_results['high_pot_recall']:.3f}, bias={prim_results['bias_ratio']}, "
          f"entropy={prim_results['entropy_norm']:.3f}, "
          f"CI={prim_results['completeness_index']:.3f}")

    pd.DataFrame({"id": prim_ids}).to_csv(
        out_dir / f"{sim_key}_prim_discovered.csv", index=False)
    plot_prim_trajectory(prim_traj, prim_step, sim_label, out_dir)

    bias_results = []

    # --- CART ---
    print(f"\nRunning CART (max_depth=5, min_samples_leaf=50)...")
    cart_ids, cart_clf, cart_imp = run_cart(X, y, scenario_ids)
    cart_results = evaluate_discovered("CART", cart_ids, labeled_df)
    results.append(cart_results)
    print(f"  Completeness: lo_recall={cart_results['low_pot_recall']:.3f}, hi_recall={cart_results['high_pot_recall']:.3f}, bias={cart_results['bias_ratio']}, "
          f"entropy={cart_results['entropy_norm']:.3f}, "
          f"CI={cart_results['completeness_index']:.3f}")

    # Save CART predictions and importances
    cart_pred_df = get_labeled_subset(scenario_ids, labeled_df).copy()
    cart_pred_df["predicted_critical"] = cart_clf.predict(X).astype(bool)
    cart_pred_df.to_csv(out_dir / f"{sim_key}_cart_results.csv", index=False)

    cart_imp_df = pd.DataFrame({
        "segment_id":  segment_ids,
        "importance":  cart_imp,
        "potential":   [seg_potential.get(s, 0.0) for s in segment_ids],
    }).sort_values("importance", ascending=False)
    cart_imp_df.to_csv(out_dir / f"{sim_key}_cart_importances.csv", index=False)
    plot_feature_importances(cart_imp, segment_ids, sim_label,
                             seg_potential, "CART", out_dir)
    bias_results.append(analyze_importance_bias(
        cart_imp, segment_ids, seg_potential, "CART", sim_label))

    # --- Random Forest ---
    print(f"\nRunning Random Forest (n=100, max_depth=8)...")
    rf_ids, rf_clf, rf_imp = run_rf(X, y, scenario_ids)
    rf_results = evaluate_discovered("Random Forest", rf_ids, labeled_df)
    results.append(rf_results)
    print(f"  Completeness: lo_recall={rf_results['low_pot_recall']:.3f}, hi_recall={rf_results['high_pot_recall']:.3f}, bias={rf_results['bias_ratio']}, "
          f"entropy={rf_results['entropy_norm']:.3f}, "
          f"CI={rf_results['completeness_index']:.3f}")

    rf_pred_df = get_labeled_subset(scenario_ids, labeled_df).copy()
    rf_pred_df["predicted_critical"] = rf_clf.predict(X).astype(bool)
    rf_pred_df.to_csv(out_dir / f"{sim_key}_rf_results.csv", index=False)

    rf_imp_df = pd.DataFrame({
        "segment_id":  segment_ids,
        "importance":  rf_imp,
        "potential":   [seg_potential.get(s, 0.0) for s in segment_ids],
    }).sort_values("importance", ascending=False)
    rf_imp_df.to_csv(out_dir / f"{sim_key}_rf_feature_importance.csv", index=False)
    plot_feature_importances(rf_imp, segment_ids, sim_label,
                             seg_potential, "RF", out_dir)
    bias_results.append(analyze_importance_bias(
        rf_imp, segment_ids, seg_potential, "RF", sim_label))

    # Save importance bias summary
    pd.DataFrame(bias_results).to_csv(
        out_dir / f"{sim_key}_importance_bias.csv", index=False)
    print(f"\n  Importance bias (top-10 vs bottom-10 mean potential):")
    for b in bias_results:
        print(f"    {b['method']:6s}: Spearman r={b['spearman_r']}, "
              f"top10 pot={b['top10_mean_potential']:.1f}, "
              f"bot10 pot={b['bot10_mean_potential']:.1f}, "
              f"ratio={b['potential_ratio']}")

    # --- Plots ---
    plot_bin_recall_comparison(results, sim_label, out_dir)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    from datasets import add_datasets_arg, parse_datasets_arg, get_dataset_config

    parser = argparse.ArgumentParser(
        description="Run baseline scenario discovery methods (PRIM, CART, RF)."
    )
    add_datasets_arg(parser)
    args = parser.parse_args()
    dataset_keys = parse_datasets_arg(args.datasets)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for key in dataset_keys:
        cfg = get_dataset_config(key)
        if not cfg["labeled_csv"].exists():
            print(f"Skipping {key}: labeled CSV not found. "
                  f"Run analysis.py --datasets {key} first.")
            continue
        results = run_for_simulator(cfg, OUT_DIR)
        all_results[cfg["label"]] = results

    # Combined comparison plot
    print("\nGenerating combined completeness comparison...")
    plot_completeness_comparison(all_results, OUT_DIR)

    # Save full comparison table
    rows = []
    for sim_label, results in all_results.items():
        for r in results:
            rows.append({"simulator": sim_label, **r})
    comp_df = pd.DataFrame(rows)
    comp_path = OUT_DIR / "comparison_table.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"  Saved: {comp_path.name}")

    # Print summary
    print("\n" + "="*80)
    print("COMPLETENESS & BIAS COMPARISON SUMMARY")
    print("="*80)
    for sim_label, results in all_results.items():
        print(f"\n{sim_label}:")
        print(f"  {'Method':<30} {'Lo-Pot':>8} {'Hi-Pot':>8} {'Bias':>6} "
              f"{'Entropy':>8} {'CI':>8} {'N crit':>8}")
        print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
        for r in results:
            bias = f"{r['bias_ratio']:.2f}x" if r['bias_ratio'] != float('inf') else "  inf"
            print(f"  {r['method']:<30} {r['low_pot_recall']:>8.3f} "
                  f"{r['high_pot_recall']:>8.3f} {bias:>6} "
                  f"{r['entropy_norm']:>8.3f} {r['completeness_index']:>8.3f} "
                  f"{r['n_discovered_critical']:>8,}")

    print("\nDone.")


if __name__ == "__main__":
    main()

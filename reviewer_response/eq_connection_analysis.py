"""
Reviewer response figure: connection between eq. 4 (Z composite) and eq. 7 (surprisal s(x)).

Demonstrates:
  1. P(critical | SP quintile) is monotone increasing → empirical foundation
  2. s(x) = -log P(critical | SP bin) is near-linearly related to normSP
  3. Z(x) = s(x) + severity component (scatter shows what normEvac adds)
  4. Spearman rank correlations reported as evidence of rank equivalence

Saved to: reviewer_response/eq_connection_figure.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "analysis")
OUT_DIR  = os.path.dirname(__file__)

DATASETS = {
    "Evac-1 C1": "ladris_conv1_labeled.csv",
    "Evac-1 C2": "ladris_conv2_labeled.csv",
    "Fleet C1":  "fleet_conv1_labeled.csv",
    "Fleet C2":  "fleet_conv2_labeled.csv",
}

COLORS = {
    "Evac-1 C1": "#1f77b4",
    "Evac-1 C2": "#aec7e8",
    "Fleet C1":  "#d62728",
    "Fleet C2":  "#f7a6a6",
}

BIN_LABELS = ["Q1\n(Low SP)", "Q2", "Q3", "Q4", "Q5\n(High SP)"]

# ── load and annotate ─────────────────────────────────────────────────────────

records = {}
for name, fname in DATASETS.items():
    df = pd.read_csv(os.path.join(DATA_DIR, fname))

    # normSP  (min-max over the full sample)
    sp_min, sp_max = df["scenario_potential"].min(), df["scenario_potential"].max()
    df["normSP"] = (df["scenario_potential"] - sp_min) / (sp_max - sp_min)

    # normEvac
    y_min, y_max = df["output_90_hours"].min(), df["output_90_hours"].max()
    df["normEvac"] = (df["output_90_hours"] - y_min) / (y_max - y_min)

    # P(critical | sp_bin) — empirical, one value per quintile
    p_crit = (df.groupby("sp_bin")["critical"]
                .apply(lambda x: x.astype(float).mean())
                .to_dict())
    df["p_crit_given_sp"] = df["sp_bin"].map(p_crit)

    # formal surprisal  s(x) = -log P(critical | SP bin)
    # clip to avoid log(0)
    df["surprisal"] = -np.log(df["p_crit_given_sp"].clip(lower=1e-6))

    records[name] = df

# ── correlations ──────────────────────────────────────────────────────────────

print(f"{'Dataset':<14} {'ρ(s, -normSP)':<18} {'ρ(Z, s) all':<16} {'ρ(Z, s) critical'}")
print("-" * 68)
for name, df in records.items():
    rho1, p1 = spearmanr(df["surprisal"], -df["normSP"])
    rho2, p2 = spearmanr(df["surprisal"], df["surprise"])
    crit = df[df["critical"] == True]
    rho3, p3 = spearmanr(crit["surprisal"], crit["surprise"])
    print(f"{name:<14} {rho1:>+.4f} (p={p1:.2e})   "
          f"{rho2:>+.4f} (p={p2:.2e})   "
          f"{rho3:>+.4f} (p={p3:.2e})")

# ── figure ────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(14, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig,
                        hspace=0.42, wspace=0.35,
                        left=0.07, right=0.97, top=0.93, bottom=0.09)

ax_bar   = fig.add_subplot(gs[0, :2])   # top-left wide: P(critical|bin) bars
ax_pcorr = fig.add_subplot(gs[0, 2])    # top-right: P(critical) vs normSP mean
ax_scatter1 = fig.add_subplot(gs[1, 0]) # bottom-left:  s(x) vs normSP
ax_scatter2 = fig.add_subplot(gs[1, 1]) # bottom-mid:   Z vs s(x) all
ax_scatter3 = fig.add_subplot(gs[1, 2]) # bottom-right: Z vs s(x) critical only

# ── Panel A: P(critical | SP quintile) per dataset ──────────────────────────

n_ds  = len(DATASETS)
bins  = np.arange(1, 6)
width = 0.18
offsets = np.linspace(-(n_ds - 1) / 2, (n_ds - 1) / 2, n_ds) * width

for k, (name, df) in enumerate(records.items()):
    p_vals = (df.groupby("sp_bin")["critical"]
                .apply(lambda x: x.astype(float).mean())
                .reindex(range(1, 6))
                .values)
    ax_bar.bar(bins + offsets[k], p_vals, width=width,
               color=COLORS[name], label=name, zorder=3, edgecolor="white", linewidth=0.4)

ax_bar.axhline(0.5, color="k", lw=1.0, ls="--", alpha=0.5, label="Neutral (0.50)")
ax_bar.set_xticks(bins)
ax_bar.set_xticklabels(BIN_LABELS, fontsize=9)
ax_bar.set_ylabel("P(critical | SP quintile)", fontsize=10)
ax_bar.set_xlabel("Scenario Potential quintile", fontsize=10)
ax_bar.set_title("(A)  Empirical P(critical | SP) is monotone increasing in SP",
                 fontsize=10, fontweight="bold")
ax_bar.set_ylim(0, 0.85)
ax_bar.legend(fontsize=8, loc="upper left", ncol=2)
ax_bar.grid(axis="y", alpha=0.3, zorder=0)
ax_bar.set_axisbelow(True)

# annotate: high SP → low surprisal
ax_bar.annotate("", xy=(4.7, 0.70), xytext=(1.1, 0.30),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
ax_bar.text(2.7, 0.51, "High P(critical) →\nlow surprisal s(x)",
            fontsize=7.5, color="gray", ha="center")

# ── Panel B: mean normSP per bin vs mean s(x) per bin (pooled) ───────────────

pooled = pd.concat(records.values(), ignore_index=True)
bin_means = (pooled.groupby("sp_bin")
                   .agg(mean_normSP=("normSP", "mean"),
                        mean_surprisal=("surprisal", "mean"))
                   .reset_index())

ax_pcorr.scatter(bin_means["mean_normSP"], bin_means["mean_surprisal"],
                 s=80, zorder=5, color="#2ca02c", edgecolors="k", linewidths=0.6)
for _, row in bin_means.iterrows():
    ax_pcorr.annotate(f"Q{int(row['sp_bin'])}",
                      (row["mean_normSP"] + 0.008, row["mean_surprisal"] + 0.003),
                      fontsize=8)

# regression line
m, b = np.polyfit(bin_means["mean_normSP"], bin_means["mean_surprisal"], 1)
xs = np.linspace(bin_means["mean_normSP"].min() - 0.02,
                 bin_means["mean_normSP"].max() + 0.02, 50)
ax_pcorr.plot(xs, m * xs + b, "k--", lw=1.2, alpha=0.6)

rho_b, _ = spearmanr(bin_means["mean_normSP"], bin_means["mean_surprisal"])
ax_pcorr.set_xlabel("Mean normSP (per quintile)", fontsize=9)
ax_pcorr.set_ylabel("Mean s(x) (per quintile)", fontsize=9)
ax_pcorr.set_title(f"(B)  Bin-level inverse\nrelationship (pooled)", fontsize=10, fontweight="bold")
ax_pcorr.text(0.97, 0.97, f"ρ = {rho_b:.3f}", transform=ax_pcorr.transAxes,
              ha="right", va="top", fontsize=9,
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
ax_pcorr.grid(alpha=0.3)

# ── Panel C: s(x) vs normSP scatter (pooled, one dot per scenario) ───────────

sample = pooled.sample(n=min(4000, len(pooled)), random_state=42)
ax_scatter1.scatter(sample["normSP"], sample["surprisal"],
                    alpha=0.06, s=5, color="#7f7f7f", rasterized=True)

rho_c, _ = spearmanr(pooled["normSP"], pooled["surprisal"])
ax_scatter1.set_xlabel("normSP(x)", fontsize=9)
ax_scatter1.set_ylabel("s(x) = −log P(critical | SP bin)", fontsize=9)
ax_scatter1.set_title("(C)  s(x) vs normSP\n(scenario-level, all scenarios)",
                      fontsize=10, fontweight="bold")
ax_scatter1.text(0.97, 0.97, f"Spearman ρ = {rho_c:.3f}",
                 transform=ax_scatter1.transAxes,
                 ha="right", va="top", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
ax_scatter1.grid(alpha=0.3)

# ── Panel D: Z vs s(x) — all scenarios, colored by critical ──────────────────

not_crit = sample[sample["critical"] == False]
is_crit  = sample[sample["critical"] == True]

ax_scatter2.scatter(not_crit["surprisal"], not_crit["surprise"],
                    alpha=0.07, s=5, color="#aec7e8", rasterized=True, label="Non-critical")
ax_scatter2.scatter(is_crit["surprisal"], is_crit["surprise"],
                    alpha=0.12, s=5, color="#d62728", rasterized=True, label="Critical")

rho_d_all, _ = spearmanr(sample["surprisal"], sample["surprise"])
ax_scatter2.set_xlabel("s(x) = −log P(critical | SP bin)", fontsize=9)
ax_scatter2.set_ylabel("Z(x)  [eq. 4]", fontsize=9)
ax_scatter2.set_title("(D)  Z(x) vs s(x)\n(all scenarios, coloured by criticality)",
                      fontsize=10, fontweight="bold")
ax_scatter2.text(0.97, 0.03, f"Spearman ρ = {rho_d_all:.3f}",
                 transform=ax_scatter2.transAxes,
                 ha="right", va="bottom", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
ax_scatter2.legend(fontsize=8, markerscale=3, loc="upper left")
ax_scatter2.grid(alpha=0.3)

# ── Panel E: Z vs s(x) — critical scenarios only ─────────────────────────────

crit_all = pooled[pooled["critical"] == True].sample(
    n=min(4000, (pooled["critical"] == True).sum()), random_state=42)

sc = ax_scatter3.scatter(crit_all["surprisal"], crit_all["surprise"],
                         c=crit_all["normEvac"], cmap="YlOrRd",
                         alpha=0.25, s=8, rasterized=True)
cbar = plt.colorbar(sc, ax=ax_scatter3, pad=0.02)
cbar.set_label("normEvac  (severity)", fontsize=8)
cbar.ax.tick_params(labelsize=7)

rho_e, _ = spearmanr(crit_all["surprisal"], crit_all["surprise"])
ax_scatter3.set_xlabel("s(x) = −log P(critical | SP bin)", fontsize=9)
ax_scatter3.set_ylabel("Z(x)  [eq. 4]", fontsize=9)
ax_scatter3.set_title("(E)  Z(x) vs s(x)\n(critical only, coloured by severity)",
                      fontsize=10, fontweight="bold")
ax_scatter3.text(0.97, 0.03, f"Spearman ρ = {rho_e:.3f}",
                 transform=ax_scatter3.transAxes,
                 ha="right", va="bottom", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))
ax_scatter3.grid(alpha=0.3)

# ── save ──────────────────────────────────────────────────────────────────────

fig.suptitle(
    "Connection between eq. 4 (Z composite score) and eq. 7 (formal surprisal s(x))\n"
    "Reviewer response figure — not for publication",
    fontsize=11, y=0.98, style="italic", color="#444"
)

out_path = os.path.join(OUT_DIR, "eq_connection_figure.png")
fig.savefig(out_path, dpi=180, bbox_inches="tight")
print(f"\nFigure saved: {out_path}")
plt.close(fig)

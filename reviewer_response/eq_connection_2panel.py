"""
Publication figure: 2-panel empirical validation of the eq. 4 / eq. 7 connection.

Panel (a): P(critical | SP quintile) — monotonicity across all 4 datasets
Panel (b): Z(x) vs s(x) for critical scenarios only, coloured by normEvac

Output: paper/figures/eq_connection_2panel.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "analysis")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "paper", "figures",
                        "eq_connection_2panel.png")

DATASETS = {
    "Evac-1 C1": "ladris_conv1_labeled.csv",
    "Evac-1 C2": "ladris_conv2_labeled.csv",
    "Fleet C1":  "fleet_conv1_labeled.csv",
    "Fleet C2":  "fleet_conv2_labeled.csv",
}

COLORS = {
    "Evac-1 C1": "#1f77b4",
    "Evac-1 C2": "#6baed6",
    "Fleet C1":  "#d62728",
    "Fleet C2":  "#fc8d59",
}

# ── load data ─────────────────────────────────────────────────────────────────

records = {}
for name, fname in DATASETS.items():
    df = pd.read_csv(os.path.join(DATA_DIR, fname))

    sp_min, sp_max = df["scenario_potential"].min(), df["scenario_potential"].max()
    df["normSP"]   = (df["scenario_potential"] - sp_min) / (sp_max - sp_min)

    y_min, y_max   = df["output_90_hours"].min(), df["output_90_hours"].max()
    df["normEvac"] = (df["output_90_hours"] - y_min) / (y_max - y_min)

    p_crit = (df.groupby("sp_bin")["critical"]
                .apply(lambda x: x.astype(float).mean())
                .to_dict())
    df["p_crit_given_sp"] = df["sp_bin"].map(p_crit)
    df["surprisal"]       = -np.log(df["p_crit_given_sp"].clip(lower=1e-6))

    records[name] = df

pooled = pd.concat(records.values(), ignore_index=True)
crit   = pooled[pooled["critical"] == True]
rho_e, _ = spearmanr(crit["surprisal"], crit["surprise"])

# ── figure layout ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(7.16, 3.3))   # IEEE full-column width
gs  = gridspec.GridSpec(1, 2, figure=fig,
                        wspace=0.38,
                        left=0.08, right=0.97, top=0.90, bottom=0.16)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])

# ── Panel (a): P(critical | SP quintile) ─────────────────────────────────────

n_ds    = len(DATASETS)
bins    = np.arange(1, 6)
width   = 0.17
offsets = np.linspace(-(n_ds - 1) / 2, (n_ds - 1) / 2, n_ds) * width

for k, (name, df) in enumerate(records.items()):
    p_vals = (df.groupby("sp_bin")["critical"]
                .apply(lambda x: x.astype(float).mean())
                .reindex(range(1, 6))
                .values)
    ax_a.bar(bins + offsets[k], p_vals, width=width,
             color=COLORS[name], label=name,
             zorder=3, edgecolor="white", linewidth=0.3)

ax_a.axhline(0.5, color="k", lw=0.9, ls="--", alpha=0.45, label="Neutral (0.50)")

# mean trend line across all datasets
mean_p = np.array([
    np.mean([
        records[name].groupby("sp_bin")["critical"]
                     .apply(lambda x: x.astype(float).mean())[b]
        for name in records
    ])
    for b in range(1, 6)
])
ax_a.plot(bins, mean_p, color="black", lw=1.4, ls="-",
          marker="D", markersize=4, zorder=5, label="Dataset mean")

ax_a.set_xticks(bins)
ax_a.set_xticklabels(["Q1\n(Low SP)", "Q2", "Q3", "Q4", "Q5\n(High SP)"], fontsize=8)
ax_a.set_ylabel(r"$P(\mathrm{critical} \mid \mathrm{SP\ quintile})$", fontsize=9)
ax_a.set_xlabel("Scenario Potential quintile", fontsize=9)
ax_a.set_ylim(0, 0.92)
ax_a.set_title("(a)", fontsize=9, fontweight="bold", loc="left", pad=4)
ax_a.legend(fontsize=7, loc="upper left", ncol=1,
            handlelength=1.2, handletextpad=0.5, borderpad=0.5)
ax_a.grid(axis="y", alpha=0.3, zorder=0)
ax_a.set_axisbelow(True)
ax_a.tick_params(axis="both", labelsize=8)

# ── Panel (b): Z(x) vs s(x), critical only, coloured by normEvac ─────────────

sample = crit.sample(n=min(3000, len(crit)), random_state=42)

sc = ax_b.scatter(sample["surprisal"], sample["surprise"],
                  c=sample["normEvac"],
                  cmap="YlOrRd", vmin=0, vmax=1,
                  alpha=0.30, s=6, rasterized=True,
                  edgecolors="none")

cbar = plt.colorbar(sc, ax=ax_b, pad=0.03, shrink=0.92)
cbar.set_label(r"$\widetilde{y}$  (outcome severity)", fontsize=8)
cbar.ax.tick_params(labelsize=7)

ax_b.text(0.97, 0.05,
          fr"Spearman $\rho = {rho_e:.2f}$",
          transform=ax_b.transAxes,
          ha="right", va="bottom", fontsize=8,
          bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#aaaaaa",
                    alpha=0.85, linewidth=0.6))

ax_b.set_xlabel(r"$s(\mathbf{x}) = -\log\,P(\mathrm{critical}\mid\mathrm{SP})$",
                fontsize=9)
ax_b.set_ylabel(r"$Z(\mathbf{x})$  [Eq.\,4]", fontsize=9)
ax_b.set_title("(b)", fontsize=9, fontweight="bold", loc="left", pad=4)
ax_b.grid(alpha=0.3)
ax_b.tick_params(axis="both", labelsize=8)

# ── save ─────────────────────────────────────────────────────────────────────

fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
print(f"Saved: {OUT_PATH}")
plt.close(fig)

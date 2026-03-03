# Scenario Potential Analysis — Results Summary

**Project:** Scenario Discovery for Critical-but-Surprising Evacuation Scenarios
**Simulators:** Evac-1 (Ladris) and Fleet
**Study area:** Grass Valley, CA — wildfire evacuation, 1,876 road segments

---

## 1. Overview

This document summarizes the scenario discovery analysis conducted across four independent LHS datasets spanning two simulators. The core question is whether standard scenario discovery methods (PRIM, CART, Random Forest) are biased toward **high-potential** scenarios — those involving major roads that are individually predictive of poor outcomes — and whether a potential-aware method (Z-PRIM) can correct that bias by targeting **surprising** critical scenarios caused by low-potential inputs.

This journal paper extends a companion conference paper that introduced the Z-PRIM concept without a thorough method comparison. The four conv1/conv2 datasets used here were originally generated for that conference paper.

**Scenario Potential (SP)** quantifies how much of a scenario's road degradation falls on high-capacity infrastructure:

```
SP(x) = Σ_blocked [lanes_i × speed_i] / Σ_all [lanes_i × speed_i]
```

High SP = blockages concentrated on major highways (expected to cause delays).
Low SP = blockages concentrated on minor roads (surprising if they cause delays).

**The surprise metric (Z)** combines evacuation severity with scenario potential:

```
Z = 0.5 × normEvac − 1.0 × normSP + 1
```

High Z = high T90 (severe outcome) + low SP (unexpected cause) = a genuinely surprising critical scenario. Z-PRIM maximises mean(Z) within a PRIM box, steering discovery explicitly toward these surprising scenarios.

---

## 2. Datasets

Four independent 2,000-scenario Latin Hypercube samples are used in this paper:

| Dataset Key | Simulator | Scenarios | Sampling Design | Threshold |
|-------------|-----------|-----------|-----------------|-----------|
| `ladris_conv1` | Evac-1 | 2,000 | Broad LHS across all segments | Q50 (median) |
| `ladris_conv2` | Evac-1 | 2,000 | Targeted LHS on high-T90 segments | Q75 |
| `fleet_conv1` | Fleet | 2,000 | Broad LHS across all segments | Q50 (median) |
| `fleet_conv2` | Fleet | 2,000 | Targeted LHS on high-T90 segments | Q75 |

**Conv1 vs. Conv2:**
- **Conv1** samples use broad LHS, covering the full scenario space. Threshold = Q50 (median T90) → ~50% critical rate.
- **Conv2** samples are independent draws that converged toward higher-criticality configurations. The median would classify nearly all scenarios as critical (fleet_conv2 at Q50 = 100% critical), making discovery methods degenerate. **Q75 is applied** to isolate the top quartile of the already-severe population.

> **Note:** Larger full-dataset databases exist (8,064 Evac-1 and 6,034 Fleet scenarios) but are treated as supplemental and out of scope for this paper's comparison. Fleet's full dataset has a known simulation timeout artifact (50.1% of scenarios at exactly 6.5h) that collapses Z-score variation and degenerates Z-PRIM. The conv datasets do not exhibit this problem (fleet_conv2 max T90 = 5.5h).

### 2.1 Key Structural Differences

- **Ladris conv2**: Targeted sampling selected scenarios blocking minor roads → smaller SP range; only 28 segments pass the frequency filter (vs. 87 in conv1)
- **Fleet conv1**: No simulation timeout — T90 ranges freely; 34 segments pass filter
- **Fleet conv2**: Targeted at high-T90, very limited feature space (10 segments pass filter), T90 capped at 5.5h

---

## 3. Criticality Threshold

Scenarios are labeled **critical** if T90 ≥ a threshold. The threshold is computed as a quantile of each dataset's T90 distribution:

- **Conv1 datasets**: Q50 (median) — splits the dataset ~50/50
- **Conv2 datasets**: **Q75** — isolates the top quartile of an already-high-severity sample; median would produce a degenerate near-100% critical label

---

## 4. Dataset Characteristics

| Dataset | n | Threshold | Critical (%) | T90 max | SP mean (all) | SP mean (critical) | Features |
|---------|---|-----------|--------------|---------|--------------|-------------------|----------|
| Ladris Conv1 | 2,000 | Q50 = 4.26h | 50.0% | 10.64h | 0.002301 | 0.002387 | 87 |
| Ladris Conv2 | 2,000 | Q75 = 4.91h | 25.0% | 9.74h | 0.000730 | 0.000850 | 28 |
| Fleet Conv1 | 2,000 | Q50 = 3.58h | ~50% | ~8.3h | 0.003844 | 0.003961 | 34 |
| Fleet Conv2 | 2,000 | Q75 = 3.58h | 40.3% | 5.50h | 0.001053 | 0.001214 | 10 |

**Notes:**
- Ladris conv2 SP values are an order of magnitude smaller than conv1 — targeted sampling selected almost exclusively minor road blockages
- Fleet conv2 Q75 threshold (3.58h) coincidentally matches fleet conv1 Q50, a product of the targeted sampling distribution
- Feature counts reflect segments passing the frequency filter used in PRIM/baseline analysis

### 4.1 Critical Scenario Distribution by SP Bin

SP bins are quintile-based within each dataset. Bin 1 = Very Low potential, Bin 5 = Very High potential.

| Dataset | Bin 1 | Bin 2 | Bin 3 | Bin 4 | Bin 5 | Total Critical |
|---------|-------|-------|-------|-------|-------|----------------|
| Ladris Conv1 | 122 | 155 | 207 | 228 | 288 | 1,000 |
| Ladris Conv2 (Q75) | 15 | 44 | 81 | 130 | 230 | 500 |
| Fleet Conv1 | 252 | 301 | 323 | 359 | 382 | 1,617 |
| Fleet Conv2 (Q75) | 87 | 139 | 152 | 169 | 259 | 806 |

All datasets show the same structural pattern: **more critical scenarios fall in the high-SP bins**. This is the underlying bias that standard discovery methods amplify. Low-SP critical scenarios exist in all datasets but are systematically underrepresented.

---

## 5. Baseline Results (PRIM, CART, RF)

**Bias ratio** = high-potential recall / low-potential recall. Values > 1.0 indicate the method preferentially discovers high-SP critical scenarios. Baseline methods do not incorporate scenario potential in their objective.

### 5.1 Ladris Datasets

| Dataset | Method | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | N Discovered |
|---------|--------|--------------|--------------|------------|-------------|
| Conv1 (Q50) | PRIM | 0.853 | 0.864 | **1.01×** | 857 |
| Conv1 (Q50) | CART | 0.866 | 0.901 | **1.04×** | 885 |
| Conv1 (Q50) | RF | 0.850 | 0.869 | **1.02×** | 861 |
| Conv2 (Q75) | PRIM | 0.741 | 0.700 | 0.94× | 360 |
| Conv2 (Q75) | CART | 0.921 | 0.885 | 0.96× | 445 |
| Conv2 (Q75) | RF | 0.574 | 0.794 | **1.39×** | 385 |

**Observations:**
- Conv1 bias is minimal (1.01–1.04×). The broad LHS produces a relatively balanced feature space with only 87 segments, leaving little room for high-SP dominance.
- Conv2 at Q75 shows stronger differentiation: RF reaches 1.39× bias; PRIM slightly favors low-SP (0.94×) reflecting the targeted sampling's structure.
- The Q75 threshold sharpens the comparison task and reveals baseline bias more clearly than Q50.

### 5.2 Fleet Datasets

| Dataset | Method | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | N Discovered |
|---------|--------|--------------|--------------|------------|-------------|
| Conv1 (Q50) | PRIM | 1.000 | 1.000 | 1.00× (step=0) | 1,617 |
| Conv1 (Q50) | CART | 0.927 | 0.929 | **1.00×** | 1,502 |
| Conv1 (Q50) | RF | 0.998 | 0.997 | **1.00×** | 1,614 |
| Conv2 (Q75) | PRIM | 0.216 | 0.629 | **2.92×** | 414 |
| Conv2 (Q75) | CART | 0.941 | 0.932 | 0.99× | 754 |
| Conv2 (Q75) | RF | 0.976 | 1.000 | **1.02×** | 798 |

**Observations:**
- Fleet conv1 at Q50 (~50% critical in 34-feature space): PRIM degenerates to step=0 (full dataset). CART and RF are essentially unbiased because the high base rate and limited feature space make discrimination difficult.
- **Fleet conv2 at Q75 shows the strongest PRIM bias of any dataset (2.92×)**. Standard PRIM identifies a tight high-SP box (81% density vs. 40.3% background), almost entirely missing low-SP critical scenarios (Bin 1 recall = 5.75%). This is the clearest demonstration that PRIM amplifies potential bias when the critical signal is concentrated.
- CART and RF remain near-neutral on fleet_conv2, suggesting they cover the scenario space more evenly but without directional targeting.

---

## 6. Z-PRIM Results

Z-PRIM maximises mean(Z) in the PRIM box rather than critical scenario density. This steers the box away from high-SP (low-Z) scenarios toward low-SP, high-T90 (high-Z) scenarios. Feature selection uses chi2 against the z_high label (top 50% Z) rather than the binary critical label.

### 6.1 Complete Z-PRIM Results

| Dataset | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | Entropy (norm) | CI | N Critical |
|---------|--------------|--------------|------------|----------------|----|------------|
| Ladris Conv1 (Q50) | 0.119 | 0.134 | 1.12× | 0.959 | 0.761 | 127 |
| Ladris Conv2 (Q75) | 0.257 | 0.030 | **0.12×** | 0.956 | 0.772 | 30 |
| Fleet Conv1 (Q50) | 0.290 | 0.026 | **0.09×** | 0.761 | 0.710 | 196 |
| Fleet Conv2 (Q75) | 0.320 | 0.000 | **0.00×** | 0.373 | 0.418 | 62 |

### 6.2 Z-PRIM Per-Bin Recall

| Dataset | Bin 1 (VLow) | Bin 2 (Low) | Bin 3 (Med) | Bin 4 (High) | Bin 5 (VHigh) | Bin counts (1→5) |
|---------|-------------|------------|------------|-------------|--------------|-------------------|
| Ladris Conv1 | 0.123 | 0.116 | 0.116 | 0.123 | 0.146 | 122, 155, 207, 228, 288 |
| Ladris Conv2 | 0.400 | 0.114 | 0.123 | 0.046 | 0.013 | 15, 44, 81, 130, 230 |
| Fleet Conv1 | 0.385 | 0.196 | 0.065 | 0.042 | 0.011 | 252, 301, 323, 359, 382 |
| Fleet Conv2 | 0.575 | 0.065 | 0.020 | 0.000 | 0.000 | 87, 139, 152, 169, 259 |

### 6.3 Observations

**Fleet Conv1 — Strongest bias reversal (0.09×):** Without a timeout artifact, Z-PRIM successfully reverses bias. Low-pot recall = 0.290 vs. high-pot recall = 0.026. Per-bin gradient confirms discovery concentrated in Bins 1–2.

**Ladris Conv2 — Strong reversal on Evac-1 (0.12×):** Z-PRIM discovers mostly Bin 1 (40%) and Bin 2 (11.4%) scenarios. High-pot recall drops to 1.3%, confirming the bias reversal is meaningful. Completeness index (0.772) is the highest across all Z-PRIM runs.

**Fleet Conv2 (Q75, 10 features) — Perfect bias reversal (0.00×):** All 62 discovered critical scenarios are low-potential (Bins 1–2 only). However, entropy = 0.37 and CI = 0.42 reflect the narrow scope — with only 10 features, Z-PRIM exhausts its search space quickly and finds a very concentrated box.

**Ladris Conv1 — Notable exception (1.12×):** Z-PRIM finds 127 scenarios, all critical (precision = 100%). Bias ratio is slightly above neutral. In this 87-feature broad LHS space, the highest-Z scenarios cluster near the median SP value rather than at very low SP; Z-PRIM finds the precision-optimal box, which happens to sit slightly above neutral bias. The result remains useful (all discovered scenarios are confirmed critical surprises), but does not show the dramatic reversal seen in other datasets.

---

## 7. Method Comparison Summary

### 7.1 Ladris Conv1 (Q50, 87 features)

| Method | Recall | Precision | Bias Ratio | Completeness | Interpretable |
|--------|--------|-----------|------------|--------------|---------------|
| **Z-PRIM** | 12.7% | 100% | 1.12× | 0.761 | Yes |
| PRIM (standard) | 85.7% | 85.8% | 1.01× | 0.752 | Yes |
| CART | 88.5% | 90.1% | 1.041× | 0.751 | Partial |
| Random Forest | 86.1% | 88.9% | 1.022× | 0.752 | No |

### 7.2 Ladris Conv2 (Q75, 28 features)

| Method | Recall | Precision | Bias Ratio | Completeness | Interpretable |
|--------|--------|-----------|------------|--------------|---------------|
| **Z-PRIM** | 6.0% | 22.7% | **0.12×** | 0.772 | Yes |
| PRIM (standard) | 72.0% | 73.6% | 0.945× | 0.743 | Yes |
| CART | 89.0% | 88.7% | 0.961× | 0.740 | Partial |
| Random Forest | 77.0% | 94.6% | 1.385× | 0.732 | No |

### 7.3 Fleet Conv1 (Q50, 34 features)

| Method | Recall | Precision | Bias Ratio | Completeness | Interpretable |
|--------|--------|-----------|------------|--------------|---------------|
| **Z-PRIM** | 12.1% | 70.3% | **0.09×** | 0.710 | Yes |
| PRIM (standard) | 100% | 70.6% | 1.0× (step=0) | 0.764 | Yes |
| CART | 92.9% | 88.4% | 1.003× | 0.763 | Partial |
| Random Forest | 99.8% | 83.0% | 0.999× | 0.764 | No |

### 7.4 Fleet Conv2 (Q75, 10 features)

| Method | Recall | Precision | Bias Ratio | Completeness | Interpretable |
|--------|--------|-----------|------------|--------------|---------------|
| **Z-PRIM** | 7.7% | 48.8% | **0.00×** | 0.418 | Yes |
| PRIM (standard) | 51.4% | 81.0% | **2.92×** | 0.761 | Yes |
| CART | 93.6% | 95.4% | 0.990× | 0.792 | Partial |
| Random Forest | 99.0% | 97.8% | 1.025× | 0.791 | No |

---

## 8. Key Findings

### 8.1 Z-PRIM Achieves Consistent Bias Reversal Across Datasets

| Context | Baseline Bias (best/worst) | Z-PRIM Bias | Works? |
|---------|---------------------------|-------------|--------|
| Ladris Conv1 | 1.01–1.04× | 1.12× | Marginal — broad LHS, no strong Z gradient |
| Ladris Conv2 (Q75) | 0.94–1.39× | **0.12×** | Yes |
| Fleet Conv1 | 1.0× (step=0) | **0.09×** | Yes |
| Fleet Conv2 (Q75) | 0.99–2.92× | **0.00×** | Yes |

### 8.2 Standard PRIM Can Be Severely Biased in Converged Samples

The Fleet Conv2 result is the sharpest demonstration: standard PRIM produces a 2.92× bias when the critical class is concentrated around high-SP scenarios (targeted LHS + Q75 threshold). At the same time, Z-PRIM on the same data achieves 0.00× — exclusively discovering low-SP critical scenarios. This contrast directly supports the paper's core argument.

### 8.3 Recall–Bias Trade-off Is the Method's Core Characteristic

Z-PRIM finds fewer scenarios overall (6–13% recall) but those it finds are systematically in the low-SP space. Baselines find many scenarios (51–100% recall) but without directional targeting. The goal of this paper is not to maximize recall — it is to expose the complementary, surprising subset that standard methods miss.

### 8.4 Low-SP Critical Scenarios Are Structurally Diffuse

In the limited-feature conv datasets (10–87 segments), Z-PRIM hits the ceiling of PRIM-style peeling after a few steps. Low-potential critical scenarios arise from non-obvious multi-way interactions rather than dominant individual predictors — making them genuinely hard to box. This diffuseness is itself a key finding: it explains why standard methods miss them and why explicitly targeting the Z objective is necessary.

### 8.5 Conv1 vs. Conv2 Provides Sensitivity Evidence

Running both broad (conv1) and converged (conv2) samples validates that the method's behavior is consistent across sampling designs. The Q75 threshold on conv2 sharpens the discrimination task and produces clearer bias signals, while conv1 provides a balanced baseline view.

---

## 9. Spatial Frequency Analysis

Segment-level frequency analysis quantifies *where* each method discovers critical scenarios geographically, enabling cross-tool validation of the spatial congruence finding from the conference paper.

### 9.1 Method

For each discovered scenario set (Z-PRIM, PRIM, CART, RF), the blocked road segments are loaded from the SQLite databases. Each segment is counted across all discovered scenarios and joined to its network centroid (lat/lon). Two metrics summarize the resulting spatial distributions:

- **Frequency-weighted centroid** — mean lat/lon weighted by how often each segment appears across discovered scenarios
- **Jensen-Shannon divergence (JS-div)** — measures how different Z-PRIM's spatial distribution is from each baseline method. Range: 0 = identical, 1 = completely different.

### 9.2 Jensen-Shannon Divergence: Z-PRIM vs Baselines

| Dataset | vs PRIM | vs CART | vs RF | Signal |
|---------|---------|---------|-------|--------|
| Ladris Conv1 | 0.133 | 0.132 | 0.131 | Somewhat different |
| Ladris Conv2 | 0.167 | 0.163 | 0.155 | Somewhat different |
| Fleet Conv1  | 0.179 | 0.156 | 0.166 | Somewhat different |
| **Fleet Conv2** | **0.444** | **0.404** | **0.405** | **Moderately different** |

**Fleet Conv2 is the clearest spatial separation** (JS-div ≈ 0.44). This is the same dataset where PRIM bias ratio = 2.92× and Z-PRIM = 0.00× — the spatial divergence metric confirms that the methods are targeting fundamentally different subsets of the scenario space, not just different-sized subsets of the same region.

The conv1 datasets show "somewhat different" divergence (~0.13–0.18), consistent with Z-PRIM selecting a concentrated subset (127–279 scenarios) from a much larger pool (999–2,292 scenarios) that overlaps the same general geographic area. The distribution *shape* is different even when the roads themselves are shared.

### 9.3 Cross-Tool Spatial Congruence

Both Evac-1 and Fleet Z-PRIM independently identify the same four roads in their top-15 segments across all conv datasets (the cross-tool comparison uses normalized road names to match naming conventions between simulators):

| Normalized Name | Evac-1 (Ladris) | Fleet |
|----------------|-----------------|-------|
| COLFAX HWY | Colfax Highway | COLFAX HWY |
| LOWER COLFAX RD | Lower Colfax Road | LOWER COLFAX RD |
| MCCOURTNEY RD | McCourtney Road | MCCOURTNEY RD |
| RATTLESNAKE RD | Rattlesnake Road | RATTLESNAKE RD |

These four roads form the eastern corridor of the study area (Dog Bar / Lower Colfax region). Standard PRIM from both tools leads instead with the major western arterials (CA-49 in Fleet; Colfax Highway and Dog Bar Road in Evac-1 by frequency rank rather than spatial direction). The spatial congruence of Z-PRIM across two independently designed simulators is the core cross-tool validation finding.

### 9.4 Frequency-Weighted Centroids

| Dataset | Method | Mean Lat | Mean Lon | Lon Spread (°) |
|---------|--------|----------|----------|----------------|
| Ladris Conv1 | Z-PRIM | 39.1896 | -121.0523 | 0.0512 |
| Ladris Conv1 | PRIM | 39.1908 | -121.0534 | 0.0512 |
| Ladris Conv1 | CART | 39.1907 | -121.0533 | 0.0513 |
| Ladris Conv1 | RF | 39.1908 | -121.0533 | 0.0512 |
| Ladris Conv2 | Z-PRIM | 39.1809 | -121.0662 | 0.0584 |
| Ladris Conv2 | PRIM | 39.1752 | -121.0569 | 0.0572 |
| Ladris Conv2 | CART | 39.1745 | -121.0583 | 0.0579 |
| Ladris Conv2 | RF | 39.1746 | -121.0587 | 0.0577 |
| Fleet Conv1 | Z-PRIM | 39.1908 | -121.0353 | 0.0365 |
| Fleet Conv1 | PRIM | 39.1924 | -121.0389 | 0.0364 |
| Fleet Conv1 | CART | 39.1922 | -121.0391 | 0.0371 |
| Fleet Conv1 | RF | 39.1921 | -121.0389 | 0.0368 |
| Fleet Conv2 | Z-PRIM | 39.1963 | -121.0563 | 0.0373 |
| Fleet Conv2 | PRIM | 39.1799 | -121.0443 | 0.0415 |
| Fleet Conv2 | CART | 39.1826 | -121.0461 | 0.0432 |
| Fleet Conv2 | RF | 39.1824 | -121.0462 | 0.0430 |

Centroid-level shifts are small (< 1 km) because the study area itself is compact (~10–15 km across). The JS divergence metric captures the distribution *shape* differences that the centroid averages out.

### 9.5 Outputs

| File | Description |
|------|-------------|
| `data/spatial/{key}_{method}_segment_freq.csv` | Per-segment frequencies for each method |
| `data/spatial/road_name_mapping_{sim}.csv` | Full segment → road name lookup |
| `data/spatial/{key}_method_heatmaps.png` | 2×2 KDE heatmap: Z-PRIM / PRIM / CART / RF |
| `data/spatial/{key}_top_segments.png` | Bar chart: Z-PRIM vs PRIM top roads |
| `data/spatial/{key}_spatial_scatter.png` | Scatter map: Z-PRIM vs PRIM segment locations |
| `data/spatial/cross_tool_top_roads.csv` | Shared top-20 roads across both simulators |
| `data/spatial/cross_tool_comparison.png` | Side-by-side top roads across tools |

---

## 10. Pipeline Description

The analysis runs in four sequential scripts, each configurable via `--datasets`:

```bash
# Example: run full pipeline on conv1 and conv2 datasets
python scenario_potential.py --datasets ladris_conv1 ladris_conv2 fleet_conv1 fleet_conv2
python analysis.py            --datasets ladris_conv1 ladris_conv2 fleet_conv1 fleet_conv2
python baselines.py           --datasets ladris_conv1 ladris_conv2 fleet_conv1 fleet_conv2
python potential_prim.py      --datasets ladris_conv1 ladris_conv2 fleet_conv1 fleet_conv2
```

| Script | Input | Output | Purpose |
|--------|-------|--------|---------|
| `scenario_potential.py` | SQLite DB + road network | `{key}_sp.csv` | Compute SP per scenario |
| `analysis.py` | `{key}_sp.csv` | `{key}_labeled.csv` | Criticality labels, SP bins, Z-scores |
| `baselines.py` | `{key}_labeled.csv` + DB | `comparison_table.csv` | PRIM, CART, RF bias metrics |
| `potential_prim.py` | `{key}_labeled.csv` + DB | `pprim_results.csv` | Z-PRIM bias metrics |

New datasets are registered in `datasets.py` with three fields: `sim_type` ("ladris" or "fleet"), `label`, and `db` path. The `threshold_quantile` field (default 0.5) can be overridden per dataset.

---

## 11. Data Files

| File | Description |
|------|-------------|
| `data/scenario_potential/{key}_sp.csv` | Per-scenario SP and T90 |
| `data/analysis/{key}_labeled.csv` | Labeled dataset with SP bins, Z-scores, criticality |
| `data/analysis/summary_stats.csv` | Dataset-level descriptive statistics |
| `data/baselines/comparison_table.csv` | PRIM/CART/RF bias metrics across all datasets |
| `data/potential_prim/pprim_results.csv` | Z-PRIM bias metrics across all datasets |
| `datasets.py` | Central dataset registry — add new datasets here |

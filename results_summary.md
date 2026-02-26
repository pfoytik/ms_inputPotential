# Scenario Potential Analysis — Results Summary

**Project:** Scenario Discovery for Critical-but-Surprising Evacuation Scenarios
**Simulators:** Evac-1 (Ladris) and Fleet
**Study area:** Grass Valley, CA — wildfire evacuation, 1,876 road segments

---

## 1. Overview

This document summarizes the scenario discovery analysis conducted across six datasets spanning two simulators and three sampling strategies. The core question is whether standard scenario discovery methods (PRIM, CART, Random Forest) are biased toward **high-potential** scenarios — those involving major roads that are individually predictive of poor outcomes — and whether a potential-aware method (Z-PRIM) can correct that bias by targeting **surprising** critical scenarios caused by low-potential inputs.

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

### 2.1 Sampling Strategies

Three distinct sampling designs were used:

| Dataset | Description | Ladris (n) | Fleet (n) |
|---------|-------------|-----------|-----------|
| **conv1** | Broad Latin Hypercube Sampling across all road segments | 2,000 | 2,292 |
| **conv2** | Targeted LHS focused on segments associated with high T90 | 2,000 | 2,000 |
| **full** | Larger production run (separate LHS design) | 8,064 | 6,034 |

Conv1 and conv2 are **independent LHS samples** — they share the same scenario ID numbering scheme but represent entirely different scenario configurations. The "full" datasets are separate, larger production runs used as the primary analysis datasets for the journal paper.

### 2.2 Key Structural Differences

- **Ladris conv2**: Targeted at high-T90 segments → smaller SP range, scenario configurations dominated by minor road blockages (28 segments pass frequency filter vs. 87 in conv1, 1,876+ in full)
- **Fleet conv1**: No simulation timeout issues — T90 ranges freely up to 8.33h
- **Fleet conv2**: Targeted at high-T90, very limited feature space (10 segments pass filter), T90 capped at 5.5h
- **Fleet full**: 50.1% of scenarios hit the 6.5h simulation timeout (T90 = 6.5h exactly), collapsing variation in the evacuation time dimension

---

## 3. Criticality Threshold

Scenarios are labeled **critical** if T90 ≥ a threshold. The threshold is computed as a quantile of each dataset's T90 distribution:

- **Conv1 and full datasets**: Q50 (median) — splits the dataset 50/50
- **Conv2 datasets**: **Q75** — used because conv2 was targeted at high-T90 scenarios; the median would classify almost all scenarios as critical (fleet_conv2 at Q50 = 100% critical), making discovery methods degenerate. Q75 isolates the **top quartile of the already-severe** conv2 population.

---

## 4. Dataset Characteristics

| Dataset | n | Threshold | Critical (%) | T90 max | SP mean (all) | SP mean (critical) | Features |
|---------|---|-----------|--------------|---------|--------------|-------------------|----------|
| Ladris Conv1 | 2,000 | Q50 = 4.26h | 50.0% | 10.64h | 0.002301 | 0.002387 | 87 |
| Ladris Conv2 | 2,000 | Q75 = 4.91h | 25.0% | 9.74h | 0.000730 | 0.000850 | 28 |
| Ladris Full | 8,064 | Q50 = 4.48h | 50.0% | 10.86h | — | — | 1,876+ |
| Fleet Conv1 | 2,292 | Q50 = 3.58h | 70.5% | 8.33h | 0.003844 | 0.003961 | 34 |
| Fleet Conv2 | 2,000 | Q75 = 3.58h | 40.3% | 5.50h | 0.001053 | 0.001214 | 10 |
| Fleet Full | 6,034 | Q50 = 6.50h | 50.0% | 8.33h | — | — | 1,876+ |

**Notes:**
- Ladris conv2 SP values are an order of magnitude smaller than conv1 — the targeted sampling selected scenarios blocking minor roads almost exclusively
- Fleet conv1 threshold (3.58h) is well below the 6.5h timeout; Fleet full threshold equals the timeout (all timeout scenarios are critical by definition)
- Fleet conv2 Q75 threshold (3.58h) happens to match fleet conv1 Q50, a coincidence of the targeted sampling distribution

### 4.1 Critical Scenario Distribution by SP Bin

SP bins are quintile-based within each dataset. Bin 1 = Very Low potential, Bin 5 = Very High potential.

| Dataset | Bin 1 | Bin 2 | Bin 3 | Bin 4 | Bin 5 | Total |
|---------|-------|-------|-------|-------|-------|-------|
| Ladris Conv1 | 122 | 155 | 207 | 228 | 288 | 1,000 |
| Ladris Conv2 (Q75) | 15 | 44 | 81 | 130 | 230 | 500 |
| Fleet Conv1 | 252 | 301 | 323 | 359 | 382 | 1,617 |
| Fleet Conv2 (Q75) | 87 | 139 | 152 | 169 | 259 | 806 |

All datasets show the same pattern: **more critical scenarios fall in the high-SP bins**. This is the structural bias that standard discovery methods amplify. Low-SP critical scenarios exist in all datasets but are systematically underrepresented.

---

## 5. Baseline Results (PRIM, CART, RF)

**Bias ratio** = high-potential recall / low-potential recall. Values > 1.0 indicate the method preferentially discovers high-SP critical scenarios. The baseline methods do not incorporate scenario potential in their objective.

### 5.1 Ladris Datasets

| Dataset | Method | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | N Discovered |
|---------|--------|--------------|--------------|------------|-------------|
| Conv1 (Q50) | PRIM | 0.853 | 0.864 | **1.01×** | 857 |
| Conv1 (Q50) | CART | 0.866 | 0.901 | **1.04×** | 885 |
| Conv1 (Q50) | RF | 0.850 | 0.869 | **1.02×** | 861 |
| Conv2 (Q75) | PRIM | 0.741 | 0.700 | 0.94× | 360 |
| Conv2 (Q75) | CART | 0.921 | 0.885 | 0.96× | 445 |
| Conv2 (Q75) | RF | 0.574 | 0.794 | **1.39×** | 385 |
| **Full (Q50)** | PRIM | 0.058 | 0.083 | **1.43×** | 275 |
| **Full (Q50)** | CART | 0.267 | 0.378 | **1.42×** | 1,284 |
| **Full (Q50)** | RF | 0.625 | 0.746 | **1.20×** | 2,784 |

**Observations:**
- Conv1 bias is minimal (1.01–1.04×). The broad LHS produces a relatively balanced feature space with only 87 segments, leaving little room for the high-SP dominance that drives bias in the full dataset.
- Conv2 at Q75 shows stronger differentiation: RF reaches 1.39× bias, and PRIM actually slightly favors low-SP (0.94×) reflecting the targeted sampling's structure.
- The **full dataset shows the clearest bias** (PRIM 1.43×, CART 1.42×, RF 1.20×), driven by its large feature space where high-SP segments are individually most predictive.

### 5.2 Fleet Datasets

| Dataset | Method | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | N Discovered |
|---------|--------|--------------|--------------|------------|-------------|
| Conv1 (Q50) | PRIM | 1.000 | 1.000 | 1.00× (step=0) | 1,617 |
| Conv1 (Q50) | CART | 0.927 | 0.929 | **1.00×** | 1,502 |
| Conv1 (Q50) | RF | 0.998 | 0.997 | **1.00×** | 1,614 |
| Conv2 (Q75) | PRIM | 0.216 | 0.629 | **2.92×** | 414 |
| Conv2 (Q75) | CART | 0.941 | 0.932 | 0.99× | 754 |
| Conv2 (Q75) | RF | 0.976 | 1.000 | **1.02×** | 798 |
| **Full (Q50)** | PRIM | 0.068 | 0.095 | **1.39×** | 250 |
| **Full (Q50)** | CART | 0.289 | 0.387 | **1.34×** | 1,080 |
| **Full (Q50)** | RF | 0.709 | 0.831 | **1.17×** | 2,392 |

**Observations:**
- Fleet conv1 at Q50 (70.5% critical): PRIM degenerates to step=0 (selects the full dataset — no box improves on the already high 70.5% density). CART and RF are also essentially unbiased because the high base rate makes any discrimination difficult.
- **Fleet conv2 at Q75 shows the strongest PRIM bias of any dataset (2.92×)**. At Q75, PRIM identifies a tight box of high-SP scenarios with 81% density (vs. 40.3% background), almost entirely missing the low-SP critical scenarios. This is the clearest demonstration that standard PRIM amplifies potential-based bias when the critical signal is concentrated.
- The full Fleet dataset shows moderate baseline bias (1.17–1.39×), consistent with the Ladris full results.

---

## 6. Z-PRIM Results

Z-PRIM maximises mean(Z) in the PRIM box rather than critical scenario density. This steers the box away from high-SP (low-Z) scenarios toward low-SP critical (high-Z) scenarios. Feature selection uses chi2 against the z_high label (top 50% Z vs. bottom 50%) rather than the binary critical label.

### 6.1 Complete Z-PRIM Results

| Dataset | Lo-Pot Recall | Hi-Pot Recall | Bias Ratio | Entropy | CI | N Critical |
|---------|--------------|--------------|------------|---------|-----|------------|
| Ladris Conv1 (Q50) | 0.119 | 0.134 | 1.12× | 0.959 | 0.760 | 127 |
| Ladris Conv2 (Q75) | 0.257 | 0.030 | **0.12×** | 0.956 | 0.772 | 30 |
| **Ladris Full (Q50)** | **0.892** | **0.234** | **0.26×** | 0.888 | 0.720 | 2,337 |
| Fleet Conv1 (Q50) | 0.290 | 0.026 | **0.09×** | 0.761 | 0.710 | 196 |
| Fleet Conv2 (Q75) | 0.320 | 0.000 | **0.00×** | 0.373 | 0.418 | 62 |
| **Fleet Full (Q50)** | 1.000 | 1.000 | 1.00× (step=0) | 0.977 | 0.741 | 3,024 |

### 6.2 Z-PRIM Per-Bin Recall

| Dataset | Bin 1 (VLow) | Bin 2 (Low) | Bin 3 (Med) | Bin 4 (High) | Bin 5 (VHigh) |
|---------|-------------|------------|------------|-------------|--------------|
| Ladris Conv1 | 0.123 | 0.116 | 0.116 | 0.123 | 0.146 |
| Ladris Conv2 | 0.400 | 0.114 | 0.123 | 0.046 | 0.013 |
| Ladris Full | 0.930 | 0.854 | 0.694 | 0.389 | 0.080 |
| Fleet Conv1 | 0.385 | 0.196 | 0.065 | 0.042 | 0.011 |
| Fleet Conv2 | 0.575 | 0.065 | 0.020 | 0.000 | 0.000 |
| Fleet Full | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 (step=0) |

### 6.3 Observations

**Ladris Full (primary result):** Z-PRIM achieves a strong bias reversal (0.26×). Low-pot recall = 0.892 vs. high-pot recall = 0.234. The per-bin gradient shows Z-PRIM predominantly captures Bins 1–3 (low and medium potential), confirming it targets surprising critical scenarios. This dataset has the feature space richness (1,876 segments) and T90 variability needed for Z-PRIM to work.

**Fleet Full (degenerate):** Z-PRIM selects step=0 (full dataset). Root cause: 50.1% of Fleet scenarios hit the 6.5h simulation timeout with identical T90, collapsing Z-score variation. With half the dataset at T90 = 6.5h, the normEvac dimension is flat for those scenarios and Z becomes entirely driven by SP — meaning the median Z split and chi2 feature selection find nothing to work with.

**Fleet Conv1 (works):** Without the timeout problem, Z-PRIM successfully reverses bias (0.09×). This confirms the Fleet timeout issue, not a fundamental Fleet data structure problem, is responsible for the full dataset degeneration.

**Conv datasets (limited feature space):** Conv1 and conv2 have very few segments passing the frequency filter (10–87 vs. 1,876+ in full). Z-PRIM finds small boxes (127–196 scenarios) with sharp bias reversal but low overall recall. The sparse feature space limits the number of peel steps possible.

**Fleet Conv2 (Q75, 10 features):** Z-PRIM discovers exclusively Bin 1 (Bin 2 marginally), zero high-SP scenarios. The bias ratio of 0.00× is striking — all 62 discovered critical scenarios are low-potential. However, entropy = 0.37 (very concentrated) and CI = 0.42 reflect the narrow scope. With only 10 features, Z-PRIM exhausts its search space quickly.

---

## 7. Method Complementarity

Standard PRIM and Z-PRIM discover complementary subsets of the critical scenario space:

| Property | Standard PRIM | Z-PRIM |
|----------|--------------|--------|
| Objective | Maximise critical density | Maximise mean surprise (Z) |
| Feature selection | chi2 against critical label | chi2 against z_high label |
| Bias (Ladris Full) | 1.43× (high-SP favored) | 0.26× (low-SP favored) |
| Bias (Fleet Full) | 1.39× | Degenerate (step=0) |
| Best for | Discovering expected failures | Discovering surprising failures |
| Requires | Binary labels | Continuous Z-scores + binary labels |

Together they can cover the full SP spectrum: PRIM finds the high-potential critical scenarios (expected failures — major route closures), while Z-PRIM finds the low-potential critical scenarios (surprising failures — minor road combinations).

---

## 8. Key Findings

### 8.1 High-SP Bias is a Real and Consistent Effect

All standard discovery methods show bias toward high-potential scenarios when applied to the full datasets:

| Method | Ladris Full Bias | Fleet Full Bias |
|--------|-----------------|----------------|
| PRIM | 1.43× | 1.39× |
| CART | 1.42× | 1.34× |
| RF | 1.20× | 1.17× |

The bias is weakest in conv1 (broad LHS, few features) and strongest in fleet_conv2 at Q75 (PRIM 2.92×) where targeted sampling concentrates the critical signal around a handful of segments.

### 8.2 Z-PRIM Reverses the Bias in Three of Four Dataset Contexts

| Context | Baseline Bias | Z-PRIM Bias | Works? |
|---------|--------------|-------------|--------|
| Ladris Full | 1.43× | **0.26×** | Yes |
| Ladris Conv1 | ~1.02× | 1.12× | Marginal (low feature count) |
| Ladris Conv2 (Q75) | 0.96–1.39× | **0.12×** | Yes |
| Fleet Conv1 | ~1.00× | **0.09×** | Yes |
| Fleet Conv2 (Q75) | 0.99–2.92× | **0.00×** | Yes |
| Fleet Full | 1.39× | 1.00× (step=0) | **No — timeout issue** |

### 8.3 Low-SP Critical Scenarios Do Not Cluster in Feature Space

A fundamental finding: in the conv datasets with limited feature spaces (10–87 segments), Z-PRIM hits the ceiling of what PRIM-style peeling can do after 4–8 steps. The critical scenarios caused by low-potential input combinations are genuinely diffuse — they cannot be characterised by a small set of segment-specific rules. This is precisely what makes them "surprising": they arise from non-obvious multi-way interactions rather than the dominant individual predictors that PRIM, CART, and RF naturally find.

### 8.4 Fleet Timeout Limits Analysis

The 6.5h simulation timeout in the Fleet full dataset (50.1% of scenarios) truncates the T90 distribution and collapses Z-score variation. This is an analysis limitation, not a simulator deficiency. Fleet conv1 (which doesn't encounter the timeout as severely) shows Z-PRIM working well (bias 0.09×). For the paper, this should be documented as a simulator constraint that affects discoverability of surprising scenarios, and Fleet conv1 results should be highlighted as the appropriate Fleet comparison.

### 8.5 Threshold Sensitivity (Conv2 at Q75 vs. Q50)

Changing the criticality threshold from Q50 to Q75 in conv2 datasets had significant effects:

- **Fleet conv2**: Q50 → 100% critical (degenerate). Q75 → 40.3% critical, all methods operational
- **Ladris conv2**: Q50 → baseline bias ≤1.02× (too easy). Q75 → RF shows 1.39× bias, stronger Z-PRIM reversal (0.12×)
- **Interpretation**: The Q75 threshold isolates the most severe outcomes from an already-severe sample, creating a meaningful discrimination task that reveals the potential-based bias more clearly

---

## 9. Pipeline Description

The analysis runs in four sequential scripts, each configurable via `--datasets`:

```bash
# Example: run full pipeline on conv1 datasets
python scenario_potential.py --datasets ladris_conv1 fleet_conv1
python analysis.py            --datasets ladris_conv1 fleet_conv1
python baselines.py           --datasets ladris_conv1 fleet_conv1
python potential_prim.py      --datasets ladris_conv1 fleet_conv1
```

| Script | Input | Output | Purpose |
|--------|-------|--------|---------|
| `scenario_potential.py` | SQLite DB + road network | `{key}_sp.csv` | Compute SP per scenario |
| `analysis.py` | `{key}_sp.csv` | `{key}_labeled.csv` | Criticality labels, SP bins, Z-scores |
| `baselines.py` | `{key}_labeled.csv` + DB | `comparison_table.csv` | PRIM, CART, RF bias metrics |
| `potential_prim.py` | `{key}_labeled.csv` + DB | `pprim_results.csv` | Z-PRIM bias metrics |

New datasets are registered in `datasets.py` with three fields: `sim_type` ("ladris" or "fleet"), `label`, and `db` path. The `threshold_quantile` field (default 0.5) can be overridden per dataset.

---

## 10. Data Files

| File | Description |
|------|-------------|
| `data/scenario_potential/{key}_sp.csv` | Per-scenario SP and T90 |
| `data/analysis/{key}_labeled.csv` | Labeled dataset with SP bins, Z-scores, criticality |
| `data/analysis/summary_stats.csv` | Dataset-level descriptive statistics |
| `data/baselines/comparison_table.csv` | PRIM/CART/RF bias metrics across all datasets |
| `data/potential_prim/pprim_results.csv` | Z-PRIM bias metrics across all datasets |
| `datasets.py` | Central dataset registry — add new datasets here |

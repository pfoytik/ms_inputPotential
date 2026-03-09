# Note: Table VII — Full Method Comparison Across All Datasets

Table VII compares all four methods (Z-PRIM, PRIM, CART, RF) across all four datasets on four metrics: Recall, Precision, Bias Ratio, and Completeness Index (CI).

The examples below use **C2-F** (Fleet targeted LHS, ~806 critical scenarios out of 2,000) as the reference dataset since it has the sharpest contrasts, with C1-E noted as the important exception.

---

## Recall

**"Of all critical scenarios, what fraction did the method find?"**

```
Recall = |discovered ∩ critical| / |all critical|
```

On C2-F:
- **Z-PRIM: 7.7%** — found ~62 of 806 critical scenarios. Low by design: Z-PRIM targets a tight box in the low-SP corner and deliberately ignores the bulk of critical scenarios that happen to be high-SP.
- **PRIM: 51.4%** — found ~414
- **CART: 93.6%** — found ~755
- **RF: 99.0%** — found ~798

CART and RF cast a wide net and catch nearly everything. Z-PRIM casts a small, deliberately targeted net aimed at the surprising corner rather than the high-density corner.

---

## Precision

**"Of the scenarios the method discovered, what fraction were actually critical?"**

```
Precision = |discovered ∩ critical| / |all discovered|
```

On C2-F:
- **Z-PRIM: 48.8%** — roughly half the scenarios in the box are critical. Lower precision reflects the lower base rate of critical scenarios in the low-SP corner (they're rarer there by definition), but still meaningfully above the background rate of 40.3%.
- **PRIM: 81.0%** — most of PRIM's box is critical
- **CART: 95.4%** / **RF: 97.8%** — very clean classifications

Note: on C1-E, Z-PRIM achieves **100% precision** — the tightest, purest box in the entire table.

---

## Bias Ratio

**"Do the discovered scenarios tend to be high- or low-potential compared to all critical scenarios?"**

```
Bias Ratio = mean SP of discovered scenarios / mean SP of all critical scenarios
```

- = 1.0 → neutral, discovered scenarios look like the average critical scenario
- > 1.0 → biased toward high-SP (finding the obvious, expected failures)
- < 1.0 → biased toward low-SP (finding the surprising failures)

On C2-F:
- **PRIM: 2.92×** — the scenarios PRIM finds have nearly 3× higher mean SP than the average critical scenario. It drills straight into high-capacity road failures.
- **Z-PRIM: 0.00×** — the scenarios Z-PRIM finds have essentially zero scenario potential. Every discovered scenario involves only low-capacity road degradations. The major roads (e.g., CA-49) are untouched in all of them.
- **CART/RF: ~1.0×** — neutral, discovering critical scenarios roughly proportional to their distribution across the SP spectrum.

The 2.92× vs. 0.00× contrast on the same dataset — two interpretable methods, same data, completely opposite corners of the input space — is the core argument of the paper.

**Important note on 0.00×:** This does not mean zero high-potential segments exist in the network. It means none of the scenarios Z-PRIM discovered involved blocking any of them. Z-PRIM found a set of critical scenarios where the evacuation fails even though none of the major roads are blocked.

---

## Completeness Index (CI)

**"Across the full SP spectrum, how evenly does the method cover critical scenarios?"**

```
CI = 1 - (1/5) Σ |recall_bin_k - overall_recall|
```

CI measures coverage across all five SP quintile bins. A perfect CI = 1.0 means equal recall in every bin. A method that finds everything in one bin and nothing in others gets a low CI.

On C2-F:
- **Z-PRIM: 0.418** — low by design. It only discovers scenarios from Bins 1–2 (low SP); Bins 3–5 have near-zero recall. Intentionally lopsided.
- **PRIM: 0.761** — higher, but driven by strong Bin 4–5 coverage and weak Bin 1–2 coverage.
- **CART: 0.792** / **RF: 0.791** — highest, because near-neutral bias means fairly even coverage across all bins.

Bias ratio tells you *which direction* a method leans. CI tells you *how uneven* the coverage is across the whole spectrum. Z-PRIM scores low on CI by design.

---

## The C1-E Exception

C1-E is the exception: Z-PRIM gets a bias ratio of **1.12×** — slightly above neutral, meaning it found scenarios with slightly *higher* SP than the average critical scenario. That's the opposite direction from the other three datasets.

However, context matters:
- **Precision: 100%** — every single scenario in the box is critical (the strongest precision result in the entire table)
- **Recall: 12.7%** — tight box, but perfectly pure

What happened: Z-PRIM found the highest mean-Z box it could, and on this dataset that box happened to be a precision-perfect cluster sitting just above the median SP. The Z score rewards both low SP *and* high T90 — and in C1-E, the strongest concentration of high-T90 scenarios clusters slightly into the medium-to-high SP range.

Z-PRIM didn't fail — it did exactly what it's designed to do (maximize mean Z). It just didn't achieve SP reversal on this dataset because the low-SP, high-T90 corner isn't as densely populated in C1-E as in the others. The 100% precision confirms it found a real, tight, meaningful cluster.

---

## Summary Table (C2-F)

| Method | What it's doing | Recall | Bias Ratio | CI |
|--------|----------------|--------|------------|-----|
| Z-PRIM | Hunting low-SP surprises | 7.7% | 0.00× | 0.418 |
| PRIM | Following density | 51.4% | 2.92× | 0.761 |
| CART/RF | Covering everything | ~94–99% | ~1.0× | ~0.79 |

No single method dominates all four metrics. The right choice depends on whether the goal is comprehensive coverage or targeted discovery of surprising failures.

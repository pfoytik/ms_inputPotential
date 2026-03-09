# Note: Algorithm 1 — Z-PRIM

## Big Picture

Z-PRIM is standard PRIM with one change: what it maximizes during peeling. Standard PRIM maximizes the density of critical scenarios inside the box. Z-PRIM maximizes the **mean surprise score Z** inside the box instead. Everything else is the same structure.

---

## Step 0: Pre-computation (before the algorithm runs)

For every scenario `i` in the dataset, compute:

```
Z(i) = 0.5·normEvac(i) − 1.0·normSP(i) + 1.0
```

This is a single number per scenario. High Z means: bad evacuation outcome **and** low scenario potential (the surprising combination). Low Z means: either the outcome wasn't bad, or the scenario was obviously high-potential. Z is the quantity the algorithm will chase.

---

## Step 1: Create Binary Label

Label each scenario as `z_high = 1` if its Z ≥ median(Z), else 0. This is a binary "is this scenario surprising?" flag used only in the feature selection step.

---

## Step 2: Feature Selection (Chi-Squared)

You have 1,876 road segments — too many dimensions for PRIM to peel through efficiently. So:

1. Run a chi-squared (χ²) test between each segment's speed values and the `z_high` label
2. Keep the top-K segments (default 200) most statistically associated with high-surprise outcomes

χ² is standard notation for the chi-squared statistic — it measures statistical association between two variables. In code this is `sklearn`'s `chi2` function.

This reduces the input space from 1,876 to ~200 dimensions, keeping only the segments that actually correlate with surprising outcomes.

---

## Step 3: Initialize

Set box B = the entire dataset (all N scenarios). Record the current mean Z of the full box as Z*.

---

## Step 4: The Peeling Loop (4a → 4b → 4c → 4d, repeat)

**4a.** For every retained feature j, try two candidate peels: shave α% (default 5%) off the lower boundary, and shave α% off the upper boundary. For each candidate box B', compute its mean Z. This generates roughly 400 candidates per iteration (200 segments × 2 boundaries).

**4b.** Pick the candidate with the highest mean Z — call it B_best.

**4c.** Check two stopping conditions:
- Did mean Z improve? If `mean_Z(B_best) ≤ Z*` — no improvement, stop.
- Is the box too small? If `|B_best| < n_min` (default 50) — stop.

**4d.** If neither condition fired: commit the peel. Set B = B_best, update Z* to the new mean Z, go back to 4a.

One full pass through 4a–4d removes one thin slice from one edge of the box. This repeats potentially hundreds of times, each time choosing whichever single cut most increases the concentration of high-Z scenarios inside.

---

## Why This Achieves Bias Reversal

Each peel removes 5% of scenarios from one edge of the box. The algorithm always picks the edge where removing those scenarios **most increases mean Z**. Scenarios with high SP drag down mean Z (because `−1.0·normSP` is a strong penalty). So the algorithm continuously sheds high-SP scenarios from the box edges, converging toward the low-SP, high-T90 corner of the space.

Standard PRIM peeling toward high density accidentally includes high-SP scenarios because they're disproportionately critical. Z-PRIM peeling toward high mean Z actively excludes them.

---

## Output

The final box B defined by (lower bound, upper bound) constraints on each segment's speed, plus:
- **Recall**: fraction of all critical scenarios inside B
- **Precision**: fraction of scenarios inside B that are critical
- **Bias ratio**: mean SP of B / mean SP of all critical scenarios

---

## Summary in One Sentence

Z-PRIM is iterative box refinement where every cut is chosen to maximize the concentration of scenarios with bad outcomes **and** low road network potential — the two conditions that together define "surprising."

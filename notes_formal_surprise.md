# Note: Formal Definition of Surprise

## The Core Distinction: Entropy vs. Surprisal

"Surprise" in this paper does not mean entropy. Entropy is a property of a **distribution** — it is maximized when outcomes are uniform, which points toward completeness or coverage. That is not the claim here.

The formal grounding is **self-information** (also called **surprisal**), which is a property of a **single event**:

```
s(x) = -log P(x)
```

Rare events have high surprisal. Common events have low surprisal. This is a standard, formally defined quantity in Shannon information theory (Shannon, 1948), distinct from entropy, which is simply the *expected* surprisal over a distribution.

---

## Formal Definition for This Paper

For a scenario x, define its surprisal as:

```
s(x) = -log P(critical | SP = SP(x))
```

Where P(critical | SP(x)) is the empirical probability of a scenario being critical given its scenario potential level, estimated directly from the SP bin distribution in the dataset.

- **High SP** → P(critical | SP) is high → low surprisal → *expected* failure
- **Low SP** → P(critical | SP) is low → high surprisal → *surprising* failure

This is empirically verifiable: the bin distribution tables show that critical scenario counts increase monotonically from Bin 1 (low SP) to Bin 5 (high SP) across all four datasets. A critical scenario in Bin 1 has the lowest prior probability of criticality — and therefore the highest surprisal.

---

## How the Z Score Connects to Surprisal

The Z score:

```
Z = 0.5·normEvac − 1.0·normSP + 1.0
```

is a **continuous proxy for surprisal weighted by outcome severity**. It combines two components:

- **normEvac**: how severe the outcome is — the scenario produced a bad result
- **normSP**: how expected the scenario is given its inputs — high SP means criticality was predictable

The `−1.0·normSP` term penalizes high-potential scenarios because high SP is a proxy for high P(critical | SP). Rather than computing −log P directly from bin counts, Z provides a smooth, continuous relaxation that rewards both unexpectedness of inputs (low SP) and severity of outcomes (high T90) simultaneously.

Z-PRIM then maximizes mean Z during peeling — which is equivalent to steering the discovered box toward the region of highest composite surprisal in the dataset.

---

## The Formal Defense

A scenario is *surprising* if its criticality has high self-information under the prior induced by its scenario potential — formally:

```
s(x) = −log P(critical | SP(x))
```

This definition is grounded in Shannon information theory and is directly estimable from the empirical bin distribution. Standard discovery methods (PRIM, CART, RF) implicitly minimize surprisal by targeting the high-SP region where P(critical | SP) is highest. Z-PRIM inverts this by maximizing mean Z, a composite score that serves as a continuous proxy for surprisal weighted by outcome severity. The result is discovery of the scenarios with the lowest prior probability of criticality — the formal blind spot of density-based methods.

---

## Why This is Stronger Than "Completeness"

Reframing the contribution as "more complete scenario discovery" is difficult to defend against the numbers: Z-PRIM achieves 6–13% recall and the lowest CI scores in Table VII. CART and RF achieve 88–99% recall — they are objectively more complete in coverage.

The surprisal framing is stronger because:

1. **It points at a specific, measurable blind spot** — not a general coverage claim
2. **It is empirically verifiable** from the bin tables already in the paper
3. **It distinguishes Z-PRIM from CART/RF**, which do achieve completeness but treat all critical scenarios as equivalent regardless of their prior probability
4. **It is theoretically grounded** in a well-established framework that reviewers cannot easily dismiss
5. **The recall–bias trade-off becomes a feature, not a bug** — low recall is expected when targeting the rarest, most surprising subset

---

## Important Caveat to Acknowledge

The Z score uses fixed weights (λ₁ = 0.5, λ₂ = 1.0) rather than deriving weights directly from the data, and adds a normalization offset (+1.0). Z is therefore a **proxy for surprisal**, not a direct estimate of −log P(critical | SP). The sensitivity of results to these weight choices is the subject of companion work (Paper 2). Acknowledging this honestly in the paper strengthens rather than weakens the contribution — it is transparent about what Z is and frames the follow-on work naturally.

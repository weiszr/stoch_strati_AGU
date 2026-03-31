#!/usr/bin/env python3
"""
Comparison of Redistribution Models for Hill Numbers Elasticity
================================================================

This script compares TWO alternative models for handling the constraint Σpⱼ = 1:

1. SINGLE-BUFFER MODEL (used in manuscript):
   - ∂pⱼ/∂pᵢ = 0 for j ≠ i, n
   - ∂pₙ/∂pᵢ = -1
   - Only the designated "buffer" species absorbs changes

2. PROPORTIONAL REDISTRIBUTION MODEL (alternative):
   - ∂pⱼ/∂pᵢ = -pⱼ/(1-pᵢ) for all j ≠ i
   - All other species decrease proportionally to their abundance

Both models satisfy the constraint: Σⱼ (∂pⱼ/∂pᵢ) = 0

Author: Comparison analysis for manuscript verification
Date: 2025-12-03
"""

import sympy as sp
from sympy import symbols, ln, diff, simplify, Rational
import numpy as np

# Set up pretty printing
sp.init_printing(use_unicode=True)

print("=" * 80)
print("COMPARISON: Single-Buffer vs Proportional Redistribution Models")
print("=" * 80)

# =============================================================================
# PART 1: SYMBOL DEFINITIONS
# =============================================================================
print("\n" + "=" * 80)
print("PART 1: SYMBOL DEFINITIONS")
print("=" * 80)

# For general symbolic work
p_i = symbols('p_i', positive=True, real=True)
p_n = symbols('p_n', positive=True, real=True)
S = symbols('S', positive=True, real=True)  # S = Σpⱼ²

# For k=4 species (explicit)
p_1, p_2, p_3, p_4 = symbols('p_1 p_2 p_3 p_4', positive=True, real=True)

print("\nSymbols defined for comparative analysis")

# =============================================================================
# PART 2: SINGLE-BUFFER MODEL (Review)
# =============================================================================
print("\n" + "=" * 80)
print("PART 2: SINGLE-BUFFER MODEL (Manuscript Approach)")
print("=" * 80)

print("""
Assumption: ∂pⱼ/∂pᵢ = 0 for j ≠ i, n
            ∂pₙ/∂pᵢ = -1

Physical meaning: Only the buffer species pₙ absorbs changes
""")

# N₁ elasticity (single-buffer)
epsilon_1_buffer = p_i * ln(p_n / p_i)
print(f"N₁ Elasticity (buffer): ε₁ᵇ = {epsilon_1_buffer}")

# N₂ elasticity (single-buffer)
epsilon_2_buffer = -2 * p_i * (p_i - p_n) / S
print(f"N₂ Elasticity (buffer): ε₂ᵇ = {epsilon_2_buffer}")

# =============================================================================
# PART 3: PROPORTIONAL REDISTRIBUTION MODEL
# =============================================================================
print("\n" + "=" * 80)
print("PART 3: PROPORTIONAL REDISTRIBUTION MODEL")
print("=" * 80)

print("""
Assumption: ∂pⱼ/∂pᵢ = -pⱼ/(1-pᵢ) for all j ≠ i

Physical meaning: ALL other species decrease proportionally to their abundance
""")

# Verify constraint is satisfied
print("\n--- Verification: Does this satisfy Σⱼ (∂pⱼ/∂pᵢ) = 0? ---")
print("Σⱼ (∂pⱼ/∂pᵢ) = 1 + Σⱼ≠ᵢ (-pⱼ/(1-pᵢ))")
print("            = 1 - (Σⱼ≠ᵢ pⱼ)/(1-pᵢ)")
print("            = 1 - (1-pᵢ)/(1-pᵢ)")
print("            = 1 - 1 = 0  ✓")

# -----------------------------------------------------------------------------
# 3a. N₁ Elasticity under Proportional Redistribution
# -----------------------------------------------------------------------------
print("\n" + "-" * 80)
print("3a. N₁ Elasticity under Proportional Redistribution")
print("-" * 80)

print("""
H = -Σⱼ pⱼ ln pⱼ

∂H/∂pᵢ = ∂(-pᵢ ln pᵢ)/∂pᵢ + Σⱼ≠ᵢ ∂(-pⱼ ln pⱼ)/∂pᵢ

For j = i:  ∂(-pᵢ ln pᵢ)/∂pᵢ = -ln pᵢ - 1

For j ≠ i:  ∂(-pⱼ ln pⱼ)/∂pᵢ = (-ln pⱼ - 1) × (-pⱼ/(1-pᵢ))
                              = (ln pⱼ + 1) × pⱼ/(1-pᵢ)
""")

# Define partial entropy H₋ᵢ = -Σⱼ≠ᵢ pⱼ ln pⱼ
H_minus_i = symbols('H_minus_i', real=True)

print("Combining all j ≠ i terms:")
print("  Σⱼ≠ᵢ (ln pⱼ + 1) × pⱼ/(1-pᵢ) = [Σⱼ≠ᵢ pⱼ ln pⱼ + Σⱼ≠ᵢ pⱼ] / (1-pᵢ)")
print("                                = [-H₋ᵢ + (1-pᵢ)] / (1-pᵢ)")
print("                                = -H₋ᵢ/(1-pᵢ) + 1")
print("")
print("Therefore:")
print("  ∂H/∂pᵢ|prop = (-ln pᵢ - 1) + (-H₋ᵢ/(1-pᵢ) + 1)")
print("              = -ln pᵢ - H₋ᵢ/(1-pᵢ)")
print("")
print("N₁ Elasticity (proportional):")

# Symbolic formula
epsilon_1_prop_symbolic = p_i * (-ln(p_i) - H_minus_i / (1 - p_i))
print(f"  ε₁ᵖʳ = pᵢ × [-ln pᵢ - H₋ᵢ/(1-pᵢ)]")
print(f"       = {epsilon_1_prop_symbolic}")

# -----------------------------------------------------------------------------
# 3b. N₂ Elasticity under Proportional Redistribution
# -----------------------------------------------------------------------------
print("\n" + "-" * 80)
print("3b. N₂ Elasticity under Proportional Redistribution")
print("-" * 80)

print("""
D = Σⱼ pⱼ²

∂D/∂pᵢ = ∂(pᵢ²)/∂pᵢ + Σⱼ≠ᵢ ∂(pⱼ²)/∂pᵢ

For j = i:  ∂(pᵢ²)/∂pᵢ = 2pᵢ

For j ≠ i:  ∂(pⱼ²)/∂pᵢ = 2pⱼ × (-pⱼ/(1-pᵢ))
                       = -2pⱼ²/(1-pᵢ)
""")

# Define D₋ᵢ = Σⱼ≠ᵢ pⱼ² (partial Simpson sum excluding species i)
D_minus_i = symbols('D_minus_i', positive=True, real=True)

print("Combining:")
print("  ∂D/∂pᵢ|prop = 2pᵢ + Σⱼ≠ᵢ (-2pⱼ²/(1-pᵢ))")
print("              = 2pᵢ - 2D₋ᵢ/(1-pᵢ)")
print("")
print("where D₋ᵢ = Σⱼ≠ᵢ pⱼ² = D - pᵢ²")
print("")
print("Substituting D₋ᵢ = D - pᵢ²:")
print("  ∂D/∂pᵢ|prop = 2pᵢ - 2(D - pᵢ²)/(1-pᵢ)")

# Symbolic
dD_dpi_prop = 2*p_i - 2*(S - p_i**2)/(1 - p_i)
dD_dpi_prop_simplified = simplify(dD_dpi_prop)
print(f"              = {dD_dpi_prop_simplified}")

print("")
print("N₂ Elasticity (proportional):")
print("  ∂ln(N₂)/∂pᵢ = -∂D/∂pᵢ / D")

epsilon_2_prop_symbolic = p_i * (-dD_dpi_prop_simplified / S)
epsilon_2_prop_simplified = simplify(epsilon_2_prop_symbolic)
print(f"  ε₂ᵖʳ = pᵢ × [-∂D/∂pᵢ / D]")
print(f"       = {epsilon_2_prop_simplified}")

# =============================================================================
# PART 4: SYMBOLIC COMPARISON
# =============================================================================
print("\n" + "=" * 80)
print("PART 4: SYMBOLIC COMPARISON")
print("=" * 80)

print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│                    COMPARISON OF ELASTICITY FORMULAS                        │
├─────────────┬───────────────────────────┬───────────────────────────────────┤
│   Metric    │    Single-Buffer Model    │   Proportional Redistribution     │
├─────────────┼───────────────────────────┼───────────────────────────────────┤
│     ε₁      │  pᵢ ln(pₙ/pᵢ)             │  pᵢ[-ln pᵢ - H₋ᵢ/(1-pᵢ)]          │
├─────────────┼───────────────────────────┼───────────────────────────────────┤
│     ε₂      │  -2pᵢ(pᵢ-pₙ)/D            │  complex (depends on all pⱼ)      │
├─────────────┼───────────────────────────┼───────────────────────────────────┤
│  Depends on │  (pᵢ, pₙ) for ε₁          │  ALL k species                    │
│             │  (pᵢ, pₙ, D) for ε₂       │  (no distinguished buffer)        │
└─────────────┴───────────────────────────┴───────────────────────────────────┘
""")

# =============================================================================
# PART 5: NUMERICAL EXAMPLES
# =============================================================================
print("\n" + "=" * 80)
print("PART 5: NUMERICAL EXAMPLES")
print("=" * 80)

def compute_elasticities_buffer(p_target, p_buffer, D_val):
    """Compute elasticities under single-buffer model."""
    eps1 = p_target * np.log(p_buffer / p_target)
    eps2 = -2 * p_target * (p_target - p_buffer) / D_val
    return eps1, eps2

def compute_elasticities_proportional(p_target, other_props, D_val):
    """
    Compute elasticities under proportional redistribution model.

    Parameters:
    - p_target: proportion of target species
    - other_props: dict of {name: proportion} for all OTHER species
    - D_val: Simpson's D = Σpⱼ²
    """
    # H₋ᵢ = -Σⱼ≠ᵢ pⱼ ln pⱼ (partial entropy excluding target)
    H_minus_i = -sum(p * np.log(p) for p in other_props.values())

    # D₋ᵢ = Σⱼ≠ᵢ pⱼ² (partial Simpson excluding target)
    D_minus_i = sum(p**2 for p in other_props.values())

    # ε₁ᵖʳ = pᵢ × [-ln pᵢ - H₋ᵢ/(1-pᵢ)]
    eps1 = p_target * (-np.log(p_target) - H_minus_i / (1 - p_target))

    # ∂D/∂pᵢ|prop = 2pᵢ - 2D₋ᵢ/(1-pᵢ)
    dD_dpi = 2*p_target - 2*D_minus_i/(1 - p_target)

    # ε₂ᵖʳ = pᵢ × [-∂D/∂pᵢ / D]
    eps2 = p_target * (-dD_dpi / D_val)

    return eps1, eps2

# Example: k = 4 assemblage
print("\n--- Example: k = 4 (no tsunami) ---")
print("Assemblage: mud=0.50, marsh=0.30, upper_marsh=0.15, soil=0.05")

k4_props = {'mud': 0.50, 'marsh': 0.30, 'upper_marsh': 0.15, 'soil': 0.05}
D_k4 = sum(p**2 for p in k4_props.values())
print(f"D = Σpⱼ² = {D_k4:.4f}")

print(f"\n{'Target':<12} {'pᵢ':>6} │ {'ε₁ᵇ':>8} {'ε₂ᵇ':>8} │ {'ε₁ᵖʳ':>8} {'ε₂ᵖʳ':>8} │ {'Δε₁':>8} {'Δε₂':>8}")
print("-" * 85)

# Using mud (0.50) as buffer for single-buffer model
buffer_name = 'mud'
p_buffer = k4_props[buffer_name]

for target_name, p_target in k4_props.items():
    if target_name == buffer_name:
        continue

    # Single-buffer model
    eps1_b, eps2_b = compute_elasticities_buffer(p_target, p_buffer, D_k4)

    # Proportional model (all OTHER species)
    other = {k: v for k, v in k4_props.items() if k != target_name}
    eps1_p, eps2_p = compute_elasticities_proportional(p_target, other, D_k4)

    # Differences
    delta_eps1 = eps1_p - eps1_b
    delta_eps2 = eps2_p - eps2_b

    print(f"{target_name:<12} {p_target:>6.2f} │ {eps1_b:>8.4f} {eps2_b:>8.4f} │ {eps1_p:>8.4f} {eps2_p:>8.4f} │ {delta_eps1:>+8.4f} {delta_eps2:>+8.4f}")

# Example: k = 5 assemblage
print("\n--- Example: k = 5 (with tsunami) ---")
print("Assemblage: mud=0.50, marsh=0.25, upper_marsh=0.12, soil=0.08, sand=0.05")

k5_props = {'mud': 0.50, 'marsh': 0.25, 'upper_marsh': 0.12, 'soil': 0.08, 'sand': 0.05}
D_k5 = sum(p**2 for p in k5_props.values())
print(f"D = Σpⱼ² = {D_k5:.4f}")

print(f"\n{'Target':<12} {'pᵢ':>6} │ {'ε₁ᵇ':>8} {'ε₂ᵇ':>8} │ {'ε₁ᵖʳ':>8} {'ε₂ᵖʳ':>8} │ {'Δε₁':>8} {'Δε₂':>8}")
print("-" * 85)

buffer_name = 'mud'
p_buffer = k5_props[buffer_name]

for target_name, p_target in k5_props.items():
    if target_name == buffer_name:
        continue

    eps1_b, eps2_b = compute_elasticities_buffer(p_target, p_buffer, D_k5)
    other = {k: v for k, v in k5_props.items() if k != target_name}
    eps1_p, eps2_p = compute_elasticities_proportional(p_target, other, D_k5)

    delta_eps1 = eps1_p - eps1_b
    delta_eps2 = eps2_p - eps2_b

    print(f"{target_name:<12} {p_target:>6.2f} │ {eps1_b:>8.4f} {eps2_b:>8.4f} │ {eps1_p:>8.4f} {eps2_p:>8.4f} │ {delta_eps1:>+8.4f} {delta_eps2:>+8.4f}")

# =============================================================================
# PART 6: SENSITIVITY RATIO COMPARISON
# =============================================================================
print("\n" + "=" * 80)
print("PART 6: SENSITIVITY RATIO COMPARISON")
print("=" * 80)

print("""
Sensitivity ratio R = |ε₁| / |ε₂|
  • R > 1: N₁ more sensitive to changes in pᵢ
  • R < 1: N₂ more sensitive to changes in pᵢ
""")

print(f"\n--- k = 4 assemblage (buffer = mud) ---")
print(f"{'Target':<12} {'pᵢ':>6} │ {'Rᵇ':>8} {'Rᵖʳ':>8} │ {'ΔR':>8} │ {'Buffer says':>15} {'Prop says':>15}")
print("-" * 95)

for target_name, p_target in k4_props.items():
    if target_name == buffer_name:
        continue

    eps1_b, eps2_b = compute_elasticities_buffer(p_target, k4_props['mud'], D_k4)
    other = {k: v for k, v in k4_props.items() if k != target_name}
    eps1_p, eps2_p = compute_elasticities_proportional(p_target, other, D_k4)

    R_buffer = abs(eps1_b) / abs(eps2_b) if eps2_b != 0 else float('inf')
    R_prop = abs(eps1_p) / abs(eps2_p) if eps2_p != 0 else float('inf')

    buffer_regime = "N₁ > N₂" if R_buffer > 1 else "N₂ > N₁"
    prop_regime = "N₁ > N₂" if R_prop > 1 else "N₂ > N₁"

    print(f"{target_name:<12} {p_target:>6.2f} │ {R_buffer:>8.4f} {R_prop:>8.4f} │ {R_prop-R_buffer:>+8.4f} │ {buffer_regime:>15} {prop_regime:>15}")

print(f"\n--- k = 5 assemblage (buffer = mud) ---")
print(f"{'Target':<12} {'pᵢ':>6} │ {'Rᵇ':>8} {'Rᵖʳ':>8} │ {'ΔR':>8} │ {'Buffer says':>15} {'Prop says':>15}")
print("-" * 95)

for target_name, p_target in k5_props.items():
    if target_name == buffer_name:
        continue

    eps1_b, eps2_b = compute_elasticities_buffer(p_target, k5_props['mud'], D_k5)
    other = {k: v for k, v in k5_props.items() if k != target_name}
    eps1_p, eps2_p = compute_elasticities_proportional(p_target, other, D_k5)

    R_buffer = abs(eps1_b) / abs(eps2_b) if eps2_b != 0 else float('inf')
    R_prop = abs(eps1_p) / abs(eps2_p) if eps2_p != 0 else float('inf')

    buffer_regime = "N₁ > N₂" if R_buffer > 1 else "N₂ > N₁"
    prop_regime = "N₁ > N₂" if R_prop > 1 else "N₂ > N₁"

    print(f"{target_name:<12} {p_target:>6.2f} │ {R_buffer:>8.4f} {R_prop:>8.4f} │ {R_prop-R_buffer:>+8.4f} │ {buffer_regime:>15} {prop_regime:>15}")

# =============================================================================
# PART 7: KEY INSIGHTS
# =============================================================================
print("\n" + "=" * 80)
print("PART 7: KEY INSIGHTS")
print("=" * 80)

print("""
COMPARISON SUMMARY:
-------------------

1. STRUCTURAL DIFFERENCE:
   • Buffer model: Changes only affect (target, buffer) pair
   • Proportional: Changes redistribute across ALL species

2. FORMULA COMPLEXITY:
   • Buffer model: Simple closed-form formulas
   • Proportional: Requires computing H₋ᵢ, D₋ᵢ for each target

3. PHYSICAL INTERPRETATION:
   • Buffer model: Threshold-based transitions (one boundary at a time)
   • Proportional: Gradual redistribution across all facies

4. SENSITIVITY REGIME:
   • Both models may give DIFFERENT qualitative conclusions
   • The choice of model affects interpretation of which metric is "more sensitive"

5. WHEN DO THEY AGREE?
   • For k = 2: Both models are IDENTICAL
   • For k > 2: They diverge, especially when assemblage is diverse

RECOMMENDATION:
---------------
The choice between models depends on the PHYSICAL MECHANISM:
  • If accommodation changes shift ONE threshold at a time → Buffer model
  • If changes redistribute smoothly across all facies → Proportional model

For stratigraphic applications, the buffer model is defensible because
facies transitions occur at discrete elevation thresholds.
""")

print("=" * 80)
print("COMPARISON COMPLETE")
print("=" * 80)

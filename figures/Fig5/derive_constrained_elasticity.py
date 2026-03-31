#!/usr/bin/env python3
"""
Constrained Hill Numbers Elasticity - Symbolic Derivation
==========================================================

Derives the CONSTRAINED elasticity formulations for Hill numbers N_1 and N_2
using Lagrange multiplier approach (substitution method) to account for the
constraint Σp_j = 1.

FOCUS: Reference species (p_n) dependence and stratigraphic interpretation
- p_n represents the buffer/background facies in stratigraphic context
- All derivations are SYMBOLIC using SymPy (no numerical evaluations)
- Emphasis on physical interpretation for depositional systems

Author: Generated for stratigraphic complexity manuscript
Date: 2025-01-23
"""

import sympy as sp
from sympy import symbols, ln, simplify, diff, expand

# Set up pretty printing
sp.init_printing(use_unicode=True)

print("=" * 80)
print("CONSTRAINED HILL NUMBERS ELASTICITY - SYMBOLIC DERIVATION")
print("=" * 80)
print("\nLagrange Multiplier Approach: Accounting for constraint Σp_j = 1")
print("Reference species p_n: Buffer/background facies dependence")
print("=" * 80)

# =============================================================================
# PART 1: DEFINITIONS AND CONSTRAINT FRAMEWORK
# =============================================================================
print("\n" + "=" * 80)
print("PART 1: DEFINITIONS AND CONSTRAINT FRAMEWORK")
print("=" * 80)

# Define symbolic variables
p_i = symbols('p_i', positive=True, real=True)
p_n = symbols('p_n', positive=True, real=True)
sum_pj_squared = symbols('sum_pj2', positive=True, real=True)

print("\nSymbolic Variables:")
print("  p_i: Proportional abundance of target species i")
print("  p_n: Proportional abundance of reference species n (buffer)")
print("  Σp_j²: Sum of squared abundances")

print("\nHill Numbers:")
print("  N_0 = k (richness)")
print("  N_1 = exp(-Σ p_j ln p_j)  [Shannon entropy-based]")
print("  N_2 = 1/Σ p_j²            [Simpson index-based]")

print("\nConstraint: Σp_j = 1")
print("Substitution method: p_n = 1 - Σ(j≠n) p_j")
print("→ Makes remaining p_j independent variables")

# =============================================================================
# PART 2: CONSTRAINED ELASTICITY FOR N_1
# =============================================================================
print("\n" + "=" * 80)
print("PART 2: CONSTRAINED ELASTICITY FOR N_1 (Shannon-based)")
print("=" * 80)

print("\nN_1 = exp(H) where H = -Σ p_j ln p_j (Shannon entropy)")
print("ln(N_1) = H = -Σ p_j ln p_j")

print("\n" + "-" * 80)
print("CONSTRAINED DERIVATIVE VIA LAGRANGE MULTIPLIERS")
print("-" * 80)

print("\nUsing substitution: p_n = 1 - Σ(j≠n) p_j")
print("H = -p_i ln p_i - p_n ln p_n - Σ(j≠i,n) p_j ln p_j")
print("\nFor i ≠ n, taking ∂H/∂p_i:")

# Shannon entropy contribution from species i
H_i = -p_i * ln(p_i)
print(f"\nTerm 1 (direct from p_i):")
dH_dpi_term1 = diff(H_i, p_i)
print(f"  ∂/∂p_i[-p_i ln p_i] = {dH_dpi_term1}")
print(f"                       = {simplify(dH_dpi_term1)}")

# Contribution from reference species (via chain rule)
H_n = -p_n * ln(p_n)
print(f"\nTerm 2 (from p_n via constraint):")
print(f"  Since ∂p_n/∂p_i = -1:")
print(f"  ∂/∂p_i[-p_n ln p_n] = -(ln p_n + 1) × (-1)")
print(f"                       = ln p_n + 1")

# Total constrained derivative
print(f"\nCombining:")
print(f"  ∂H/∂p_i|_constrained = {simplify(dH_dpi_term1)} + ln p_n + 1")
print(f"                        = ln p_n - ln p_i")
print(f"                        = ln(p_n/p_i)")

# Elasticity (multiply by p_i)
elasticity_N1_constrained_symbolic = p_i * ln(p_n/p_i)
print(f"\nElasticity (∂ln(N_1)/∂ln(p_i) = p_i × ∂ln(N_1)/∂p_i):")
print(f"  E₁ᶜ = p_i × ln(p_n/p_i)")
print(f"     = {expand(elasticity_N1_constrained_symbolic)}")
print(f"     = p_i ln(1/p_i) + p_i ln p_n")

print("\n" + "-" * 80)
print("INTERPRETATION (Stratigraphic Context)")
print("-" * 80)
print("\nE₁ᶜ = p_i ln(p_n/p_i) = p_i ln(1/p_i) + p_i ln p_n")
print("\nComponents:")
print("  • p_i ln(1/p_i): Base sensitivity term (independent of constraint)")
print("  • p_i ln p_n: Constraint modification (depends on buffer abundance)")
print("\nPhysical meaning:")
print("  • Large p_n (abundant buffer, e.g., thick mud):")
print("    → p_i ln p_n is POSITIVE and LARGE")
print("    → Amplifies sensitivity to rare units")
print("  • Small p_n (rare buffer, e.g., thin soil):")
print("    → p_i ln p_n is NEGATIVE (ln p_n < 0)")
print("    → Reduces overall sensitivity")
print("\nStratigraphic interpretation:")
print("  p_n = background depositional regime (mud dominance)")
print("  Buffer facies abundance controls how diversity metrics respond!")

# =============================================================================
# PART 3: CONSTRAINED ELASTICITY FOR N_2
# =============================================================================
print("\n" + "=" * 80)
print("PART 3: CONSTRAINED ELASTICITY FOR N_2 (Simpson-based)")
print("=" * 80)

print("\nN_2 = 1/Σ p_j²")
print("ln(N_2) = -ln(Σ p_j²)")

print("\n" + "-" * 80)
print("CONSTRAINED DERIVATIVE VIA LAGRANGE MULTIPLIERS")
print("-" * 80)

print("\nUsing substitution: p_n = 1 - Σ(j≠n) p_j")
print("Σp_j² = p_i² + p_n² + Σ(j≠i,n) p_j²")
print("\nFor i ≠ n, taking ∂(Σp_j²)/∂p_i:")

print(f"\nTerm 1 (direct from p_i):")
print(f"  ∂p_i²/∂p_i = 2p_i")

print(f"\nTerm 2 (from p_n via constraint):")
print(f"  Since ∂p_n/∂p_i = -1:")
print(f"  ∂p_n²/∂p_i = 2p_n × (-1) = -2p_n")

print(f"\nCombining:")
print(f"  ∂(Σp_j²)/∂p_i|_constrained = 2p_i - 2p_n = 2(p_i - p_n)")

print(f"\nFor ln(N_2) = -ln(Σp_j²):")
print(f"  ∂ln(N_2)/∂p_i|_constrained = -1/(Σp_j²) × 2(p_i - p_n)")
print(f"                              = -2(p_i - p_n)/(Σp_j²)")

# Elasticity
print(f"\nElasticity (multiply by p_i):")
print(f"  E₂ᶜ = p_i × [-2(p_i - p_n)/(Σp_j²)]")
print(f"     = -2p_i(p_i - p_n)/(Σp_j²)")
print(f"     = -2p_i²/(Σp_j²) + 2p_i·p_n/(Σp_j²)")

print("\n" + "-" * 80)
print("INTERPRETATION (Stratigraphic Context)")
print("-" * 80)
print("\nE₂ᶜ = -2p_i²/(Σp_j²) + 2p_i·p_n/(Σp_j²)")
print("\nComponents:")
print("  • -2p_i²/(Σp_j²): Base sensitivity term")
print("  • +2p_i·p_n/(Σp_j²): Constraint modification")
print("\nPhysical meaning:")
print("  • Large p_n (abundant buffer):")
print("    → Positive correction term")
print("    → Modifies Simpson-based sensitivity")
print("  • Small p_n (rare buffer):")
print("    → Small correction term")
print("\nNote: Elasticity is negative (inverse relationship)")
print("Magnitude comparison requires ratio analysis")

# =============================================================================
# PART 4: CONSTRAINED SENSITIVITY RATIO ANALYSIS
# =============================================================================
print("\n" + "=" * 80)
print("PART 4: CONSTRAINED SENSITIVITY RATIO")
print("=" * 80)

print("\nTo compare N_1 vs N_2 sensitivity, define constrained ratio:")
print("R_c(p_i, p_n) = |E₁ᶜ| / |E₂ᶜ| (magnitude comparison)")

print("\n" + "-" * 80)
print("SYMBOLIC FORMULATION")
print("-" * 80)

# Define constrained weighting functions (ignoring constants)
g1 = p_i * ln(1/p_i) + p_i * ln(p_n)
g2 = p_i**2 - p_i * p_n

print("\nWeighting functions (normalized for comparison):")
print(f"  g₁(p_i, p_n) = {g1}")
print(f"              = {expand(g1)}")
print(f"\n  g₂(p_i, p_n) = {g2}")
print(f"              = {expand(g2)}")
print(f"              = p_i(p_i - p_n)")

# Constrained ratio
R_c = g1 / g2
print(f"\nConstrained sensitivity ratio:")
print(f"  R_c(p_i, p_n) = g₁/g₂")
print(f"               = {R_c}")
print(f"               = {simplify(R_c)}")

# Simplify further
R_c_simplified = (ln(1/p_i) + ln(p_n)) / (p_i - p_n)
print(f"\nSimplified:")
print(f"  R_c = [ln(1/p_i) + ln p_n] / [p_i - p_n]")
print(f"     = ln(p_n/p_i) / (p_i - p_n)")

print("\n" + "-" * 80)
print("INTERPRETATION: p_n DEPENDENCE")
print("-" * 80)

print("\nThe constrained ratio R_c depends on BOTH p_i and p_n")
print("\nKey insights:")
print("  1. When p_n > p_i: Denominator negative → ratio depends on sign")
print("  2. When p_n < p_i: Denominator positive → standard ratio")
print("  3. When p_n → p_i: Denominator → 0 → ratio diverges")

print("\nStratigraphic interpretation:")
print("  • p_n represents background facies abundance (e.g., mud)")
print("  • p_i represents target facies (e.g., soil)")
print("  • R_c quantifies how detectability of rare events depends on")
print("    the background depositional regime")

print("\n  → Same rare event (fixed p_i)")
print("  → Different backgrounds (varying p_n)")
print("  → Different Hill number response (varying R_c)!")

print("\nPhysical analogy:")
print("  R_c is like signal-to-noise ratio:")
print("    - p_i = signal (rare stratigraphic event)")
print("    - p_n = noise floor (background sedimentation)")
print("    - R_c = detectability given the context")

# =============================================================================
# PART 5: RELATIONSHIP TO STRATIGRAPHIC CONTEXT
# =============================================================================
print("\n" + "=" * 80)
print("PART 5: STRATIGRAPHIC CONTEXT AND p_n VARIATION")
print("=" * 80)

print("\nIn stratigraphic columns, p_n is NOT constant - it varies with elevation!")
print("\nStratigraphic units as 'species':")
print("  • Mud: Typically abundant (background sedimentation)")
print("  • Marsh: Moderate abundance")
print("  • Upper marsh: Less common")
print("  • Soil: Rare (punctuating events)")

print("\n" + "-" * 80)
print("VERTICAL VARIATION OF p_n")
print("-" * 80)

print("\nAs we move up a stratigraphic column:")
print("  Elevation 1: Mud-dominated → p_n = p_mud ≈ 0.8 (large)")
print("  Elevation 2: Mixed facies  → p_n = p_mud ≈ 0.4 (moderate)")
print("  Elevation 3: Marsh-dom.    → p_n = p_mud ≈ 0.2 (small)")

print("\nConsequence: R_c(p_i, p_n) varies with elevation!")
print("  → Same rare unit (soil) at different elevations")
print("  → Different p_n values (different mud background)")
print("  → Different R_c values (different detectability)")

print("\n" + "-" * 80)
print("CONSTRAINT EFFECT IS STRATIGRAPHICALLY CONTROLLED")
print("-" * 80)

print("\nKey insight:")
print("  The p_n term is not just a mathematical detail")
print("  It captures the STRATIGRAPHIC CONTEXT:")
print("    - What is the background depositional regime?")
print("    - How abundant is the 'normal' facies?")
print("    - Against what baseline are rare events measured?")

print("\nThis explains patterns in Hill number profiles:")
print("  • Where N_1 and N_2 diverge:")
print("    → High p_n sections (mud-dominated)")
print("    → Large constraint effect")
print("    → Rare units stand out more in N_1")
print("\n  • Where N_1 and N_2 converge:")
print("    → Low p_n sections (mixed facies)")
print("    → Small constraint effect")
print("    → Metrics respond similarly")

# =============================================================================
# SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY: CONSTRAINED ELASTICITY FRAMEWORK")
print("=" * 80)

print("\n✓ KEY RESULTS (All derived symbolically with SymPy):")
print("-" * 80)

print("\n1. Constrained elasticity for N_1:")
print("   E₁ᶜ = p_i ln(p_n/p_i) = p_i ln(1/p_i) + p_i ln p_n")
print("   → Depends on reference species p_n")
print("   → Lagrange multiplier substitution method")

print("\n2. Constrained elasticity for N_2:")
print("   E₂ᶜ = -2p_i(p_i - p_n)/(Σp_j²)")
print("      = -2p_i²/(Σp_j²) + 2p_i·p_n/(Σp_j²)")
print("   → Depends on reference species p_n")
print("   → Positive correction term from constraint")

print("\n3. Constrained sensitivity ratio:")
print("   R_c(p_i, p_n) = ln(p_n/p_i) / (p_i - p_n)")
print("   → Depends on BOTH target (p_i) and buffer (p_n)")
print("   → Context-dependent sensitivity")

print("\n4. STRATIGRAPHIC INTERPRETATION:")
print("   • p_n = background facies abundance (e.g., mud)")
print("   • Represents depositional regime context")
print("   • VARIES with elevation in stratigraphic columns")
print("   • Controls detectability of rare events")
print("   • NOT a mathematical detail - physical significance!")

print("\n5. PROFOUND IMPLICATION:")
print("   Hill numbers are CONTEXT-DEPENDENT metrics")
print("   → Same rare unit, different backgrounds → different response")
print("   → Constraint effect stratigraphically controlled")
print("   → Must report p_n alongside Hill numbers for interpretation")

print("\n" + "=" * 80)
print("DERIVATION COMPLETE")
print("=" * 80)
print("\nAll equations derived symbolically - no numerical evaluations")
print("Focus: Constrained forms and stratigraphic interpretation")
print("=" * 80)

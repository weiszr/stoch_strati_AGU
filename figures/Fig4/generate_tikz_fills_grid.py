#!/usr/bin/env python3
"""
Generate TikZ fill commands for 4x4 grid Figure 4.

This script generates TikZ fill commands for a 4x4 grid of stratigraphic columns:
- Columns: 0 Earthquakes (reference), 3 Earthquakes, 5 Earthquakes, 7 Earthquakes
- Rows: Scenarios A, B, C, D

The "0 Earthquakes" column uses Scenario E from eq05_115 for all 4 rows.
"""

import numpy as np
import pandas as pd
import os
import argparse
from pathlib import Path

# Configuration
EQ_RUNS = {
    'eq03': 'run_eq03_110',
    'eq05': 'run_eq05_110',
    'eq07': 'run_eq07_110'
}
BASE_DATA_DIR = "/mnt/rwsyna/syndata/stochastic_strati"
SCENARIOS = ['a', 'b', 'c', 'd']

# Color mapping for stratigraphic units (matches Fig4.tex)
COLOR_MAP = {
    1: 'soil',        # Red - Soil
    2: 'uppermarsh',  # Blue - Upper Marsh
    3: 'marsh',       # Green - Marsh
    4: 'mud',         # Brown/Chocolate - Mud
    5: 'sand'         # Yellow - Sand (tsunami deposits)
}


def load_strati_data(data_dir):
    """Load stratigraphic data from .npy files."""
    sx_file = os.path.join(data_dir, 'strati_x.npy')
    sy_file = os.path.join(data_dir, 'strati_y.npy')

    if not (os.path.exists(sx_file) and os.path.exists(sy_file)):
        return None, None

    try:
        strati_x = np.load(sx_file, mmap_mode='r')
        strati_y = np.load(sy_file, mmap_mode='r')
        return strati_x, strati_y
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None


def load_optimal_combinations(csv_dir="."):
    """Load optimal combinations from all earthquake runs."""
    combinations = {}
    for key, run_name in EQ_RUNS.items():
        csv_file = os.path.join(csv_dir, f"{run_name}_optimal_combinations.csv")
        if os.path.exists(csv_file):
            combinations[key] = pd.read_csv(csv_file)
            print(f"  Loaded: {csv_file}")
        else:
            print(f"  WARNING: {csv_file} not found")
            combinations[key] = None
    return combinations


def get_panel_assignments(combinations, rank=1):
    """
    Get panel assignments for 4x4 grid.

    Returns dict mapping (eq_key, scenario, realization) for each unique panel.
    """
    panels = {}

    # Reference column (0 Earthquakes) - uses eq05's scenario_e
    ref_combo = combinations['eq05'].iloc[rank - 1]
    ref_real = int(ref_combo['scenario_e'])
    panels[('eq05', 'e', ref_real)] = 'reference'

    # Earthquake columns: eq03, eq05, eq07
    for eq_key in ['eq03', 'eq05', 'eq07']:
        combo = combinations[eq_key].iloc[rank - 1]
        for scenario in SCENARIOS:
            real = int(combo[f'scenario_{scenario}'])
            panels[(eq_key, scenario, real)] = f"{eq_key}_{scenario}"

    return panels, ref_real


def extract_segments_for_column(elevations, categories):
    """
    Extract segments from a single stratigraphic column.

    Calculates elevation EDGES from cell centers and identifies
    segments of consecutive identical categories.
    """
    n_cells = len(elevations)

    # Calculate elevation boundaries (cell edges)
    dz = np.diff(elevations)
    if dz.size > 0:
        dz_first = dz[0]
        dz_last = dz[-1]
    else:
        dz_first = dz_last = 0.1

    # Create elevation edges array
    z_edges = np.concatenate([
        [elevations[0] - dz_first/2],
        elevations[:-1] + dz/2,
        [elevations[-1] + dz_last/2]
    ])

    # Find segments (consecutive identical categories)
    segments = []
    current_cat = categories[0]
    segment_start = z_edges[0]

    for i in range(1, n_cells):
        if categories[i] != current_cat:
            segment_end = z_edges[i]
            segments.append((segment_start, segment_end, int(current_cat)))
            current_cat = categories[i]
            segment_start = z_edges[i]

    # Final segment
    segment_end = z_edges[-1]
    segments.append((segment_start, segment_end, int(current_cat)))

    return segments


def select_representative_columns(strati_x, strati_y, n_select=100, seed=42):
    """Select representative columns for visualization."""
    n_total = strati_y.shape[1]

    if n_total <= n_select:
        return np.arange(n_total)

    rng = np.random.RandomState(seed)

    # Mix of evenly spaced and random columns
    n_even = n_select // 2
    n_random = n_select - n_even

    even_indices = np.linspace(0, n_total-1, n_even, dtype=int)
    remaining = np.setdiff1d(np.arange(n_total), even_indices)
    random_indices = rng.choice(remaining, n_random, replace=False)

    return np.sort(np.concatenate([even_indices, random_indices]))


def generate_tikz_fills(strati_x, strati_y, output_file, max_cols=100):
    """
    Generate TikZ fill commands for stratigraphic columns.

    Returns statistics about generated fills.
    """
    col_indices = select_representative_columns(strati_x, strati_y, n_select=max_cols)

    bar_width = 1.2  # Column width in axis coordinates

    stats = {unit: [] for unit in COLOR_MAP.values()}
    fill_count = 0

    with open(output_file, 'w') as f:
        f.write("% Generated stratigraphic column rectangles\n")
        f.write(f"% Columns: {len(col_indices)} selected from {strati_y.shape[1]} total\n")
        f.write(f"% Data shape: {strati_x.shape[0]} layers x {strati_y.shape[1]} realizations\n\n")

        for col_num, col_idx in enumerate(col_indices):
            elevations = strati_x[:, col_idx]
            categories = strati_y[:, col_idx]

            segments = extract_segments_for_column(elevations, categories)

            x_left = col_num * bar_width
            x_right = (col_num + 1) * bar_width

            for z_start, z_end, category in segments:
                if category == 0:
                    continue

                color = COLOR_MAP.get(category, 'gray')

                f.write(f"\\fill[{color}] (axis cs:{x_left:.2f},{z_start:.3f}) ")
                f.write(f"rectangle (axis cs:{x_right:.2f},{z_end:.3f});\n")

                thickness = z_end - z_start
                stats[color].append(thickness)
                fill_count += 1

    return stats, fill_count


def generate_all_fills(combinations, rank=1, output_dir=".", base_data_dir=None, max_cols=100):
    """
    Generate TikZ fill commands for all panels in the 4x4 grid.
    """
    if base_data_dir is None:
        base_data_dir = BASE_DATA_DIR

    panels, ref_real = get_panel_assignments(combinations, rank)

    generated_files = []

    print("\nGenerating fill commands...")
    print("-" * 60)

    for (eq_key, scenario, real), panel_type in panels.items():
        run_name = EQ_RUNS[eq_key]
        folder_name = f"test_{scenario}{real:03d}_2"
        data_dir = os.path.join(base_data_dir, run_name, folder_name, "data")

        # Check for data directory (some scenarios don't have data/ subdirectory)
        if not os.path.exists(os.path.join(data_dir, 'strati_x.npy')):
            data_dir = os.path.join(base_data_dir, run_name, folder_name)

        print(f"  {eq_key} scenario_{scenario} realization {real:03d}...")

        strati_x, strati_y = load_strati_data(data_dir)
        if strati_x is None:
            print(f"    ERROR: Could not load data from {data_dir}")
            continue

        # Generate output filename
        output_file = os.path.join(output_dir, f"fill_commands_{eq_key}_{scenario}{real:03d}.txt")

        stats, fill_count = generate_tikz_fills(strati_x, strati_y, output_file, max_cols)
        generated_files.append(output_file)

        print(f"    Generated: {os.path.basename(output_file)} ({fill_count} fill commands)")

        # Report sand layer statistics
        if stats['sand']:
            print(f"    Sand layers: {len(stats['sand'])}, avg thickness: {np.mean(stats['sand']):.3f}m")

    return generated_files, ref_real


def print_panel_mapping(combinations, rank=1, ref_real=None):
    """Print the panel-to-file mapping for Fig4.tex."""
    print("\n" + "=" * 60)
    print("PANEL MAPPING FOR Fig4.tex")
    print("=" * 60)

    # Get realizations for each earthquake run
    eq03_combo = combinations['eq03'].iloc[rank - 1]
    eq05_combo = combinations['eq05'].iloc[rank - 1]
    eq07_combo = combinations['eq07'].iloc[rank - 1]

    if ref_real is None:
        ref_real = int(eq05_combo['scenario_e'])

    grid = [
        # Row 1: Scenario A
        [('a', f"fill_commands_eq05_e{ref_real:03d}.txt", "0 EQ ref"),
         ('b', f"fill_commands_eq03_a{int(eq03_combo['scenario_a']):03d}.txt", "3 EQ"),
         ('c', f"fill_commands_eq05_a{int(eq05_combo['scenario_a']):03d}.txt", "5 EQ"),
         ('d', f"fill_commands_eq07_a{int(eq07_combo['scenario_a']):03d}.txt", "7 EQ")],
        # Row 2: Scenario B
        [('e', f"fill_commands_eq05_e{ref_real:03d}.txt", "0 EQ ref"),
         ('f', f"fill_commands_eq03_b{int(eq03_combo['scenario_b']):03d}.txt", "3 EQ"),
         ('g', f"fill_commands_eq05_b{int(eq05_combo['scenario_b']):03d}.txt", "5 EQ"),
         ('h', f"fill_commands_eq07_b{int(eq07_combo['scenario_b']):03d}.txt", "7 EQ")],
        # Row 3: Scenario C
        [('i', f"fill_commands_eq05_e{ref_real:03d}.txt", "0 EQ ref"),
         ('j', f"fill_commands_eq03_c{int(eq03_combo['scenario_c']):03d}.txt", "3 EQ"),
         ('k', f"fill_commands_eq05_c{int(eq05_combo['scenario_c']):03d}.txt", "5 EQ"),
         ('l', f"fill_commands_eq07_c{int(eq07_combo['scenario_c']):03d}.txt", "7 EQ")],
        # Row 4: Scenario D
        [('m', f"fill_commands_eq05_e{ref_real:03d}.txt", "0 EQ ref"),
         ('n', f"fill_commands_eq03_d{int(eq03_combo['scenario_d']):03d}.txt", "3 EQ"),
         ('o', f"fill_commands_eq05_d{int(eq05_combo['scenario_d']):03d}.txt", "5 EQ"),
         ('p', f"fill_commands_eq07_d{int(eq07_combo['scenario_d']):03d}.txt", "7 EQ")],
    ]

    row_labels = ['Scenario A', 'Scenario B', 'Scenario C', 'Scenario D']
    col_headers = ['0 Earthquakes', '3 Earthquakes', '5 Earthquakes', '7 Earthquakes']

    print(f"\n{'':15} {col_headers[0]:25} {col_headers[1]:25} {col_headers[2]:25} {col_headers[3]:25}")
    print("-" * 115)

    for row_idx, row in enumerate(grid):
        row_str = f"{row_labels[row_idx]:15}"
        for panel_label, filename, eq_type in row:
            row_str += f" ({panel_label}) {filename:22}"
        print(row_str)

    print("\nNote: Panels (a), (e), (i), (m) all use the SAME reference file")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Generate TikZ fill commands for 4x4 grid Figure 4"
    )
    parser.add_argument("--rank", type=int, default=1,
                       help="Which ranked combination to use (default: 1 = best)")
    parser.add_argument("--csv-dir", default=".",
                       help="Directory containing optimal_combinations.csv files")
    parser.add_argument("--output-dir", default=".",
                       help="Output directory for fill command files")
    parser.add_argument("--data-dir", default=BASE_DATA_DIR,
                       help=f"Base directory for simulation data (default: {BASE_DATA_DIR})")
    parser.add_argument("--max-cols", type=int, default=100,
                       help="Maximum columns per panel (default: 100)")

    args = parser.parse_args()

    print("=" * 60)
    print("FIGURE 4 TIKZ FILL GENERATION (4x4 GRID)")
    print("=" * 60)
    print(f"CSV directory: {args.csv_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Data directory: {args.data_dir}")
    print(f"Rank: {args.rank}")
    print(f"Max columns: {args.max_cols}")
    print()

    # Load optimal combinations
    print("Loading optimal combinations...")
    combinations = load_optimal_combinations(args.csv_dir)

    # Check all CSVs loaded
    if any(v is None for v in combinations.values()):
        print("\nERROR: Missing CSV files. Cannot proceed.")
        return

    # Generate fill commands
    generated_files, ref_real = generate_all_fills(
        combinations,
        rank=args.rank,
        output_dir=args.output_dir,
        base_data_dir=args.data_dir,
        max_cols=args.max_cols
    )

    # Print panel mapping
    print_panel_mapping(combinations, args.rank, ref_real)

    print("\n" + "=" * 60)
    print(f"COMPLETE: Generated {len(generated_files)} fill command files")
    print("=" * 60)
    print("\nNext step: Update Fig4.tex and compile with:")
    print("  pdflatex Fig4.tex")
    print("  # or: lualatex --shell-escape Fig4.tex")


if __name__ == "__main__":
    main()

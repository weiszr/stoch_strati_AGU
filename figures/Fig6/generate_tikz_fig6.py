#!/usr/bin/env python3
"""Generate clean CSV data and TikZ background-shading commands for Fig6.

Reads pre-computed panel CSVs from scratch/fig6/data/ and produces:
  - fig6_data/fractions_{eq}.csv        (clean fixed-point, no NaN)
  - fig6_data/hill_stepped_{eq}.csv     (pre-stepped for pgfplots fill-between)
  - fig6_data/Rc_{unit}_{eq}.csv        (per-unit mean lines)
  - fig6_data/Rc_env_{unit}_{eq}.txt    (per-unit envelope fill commands)
  - fig6_data/bg_hill_{eq}.txt          (background shading for Row 2)
  - fig6_data/bg_Rc_{eq}.txt            (background shading for Row 3)

Usage:
    python generate_tikz_fig6.py [--panel-dir PATH] [--output-dir PATH]
"""

import os
import argparse
import numpy as np
import pandas as pd

# Column mapping: EQ count label → panel file suffixes
EQ_LABELS = ['0eq', '1eq', '3eq', '5eq', '7eq']
FRAC_PANELS = ['a', 'b', 'c', 'd', 'e']
HILL_PANELS = ['f', 'g', 'h', 'i', 'j']
RC_PANELS = ['k', 'l', 'm', 'n', 'o']
EQ_COUNTS = [0, 1, 3, 5, 7]

DZ = 0.05
HILL_XMIN, HILL_XMAX = 1.0, 5.0
RC_XMIN, RC_XMAX = 0.0, 3.0
RC_CLIP_MAX = 4.5

UNIT_COLOR_MAP = {
    0: 'soil',
    1: 'uppermarsh',
    2: 'marsh',
    3: 'mud',
}

TIKZ_COLOR_MAP = {
    'soil': 'soil',
    'upper_marsh': 'uppermarsh',
    'marsh': 'marsh',
    'mud': 'mud',
}


def read_panel_csv(panel_dir, panel_letter, panel_type, eq_count):
    """Read a panel CSV with comment lines skipped."""
    eq_suffix = f'{eq_count}eq'
    fname = f'panel_{panel_letter}_{panel_type}_{eq_suffix}.csv'
    path = os.path.join(panel_dir, fname)
    df = pd.read_csv(path, comment='#')
    df.rename(columns={'elevation_m': 'elevation'}, inplace=True)
    return df


def process_fractions(panel_dir, panel_letter, eq_label, eq_count, output_dir):
    """Read fractions panel CSV, clean, write fixed-point CSV."""
    df = read_panel_csv(panel_dir, panel_letter, 'unit_fractions', eq_count)
    for col in df.columns:
        df[col] = df[col].round(6)
    outpath = os.path.join(output_dir, f'fractions_{eq_label}.csv')
    df.to_csv(outpath, index=False, float_format='%.6f')
    print(f"  Wrote {outpath} ({len(df)} rows)")
    return df


def find_max_hill_z(hill_df):
    """Find max elevation with valid Hill number data."""
    valid = hill_df[['N0_mean', 'N1_mean', 'N2_mean']].notna().any(axis=1)
    if valid.any():
        return hill_df.loc[valid, 'elevation'].max()
    return 0.0


def process_hill(panel_dir, panel_letter, eq_label, eq_count, output_dir):
    """Read Hill panel CSV, generate pre-stepped CSV and background shading."""
    df = read_panel_csv(panel_dir, panel_letter, 'hill_numbers', eq_count)

    # Extract dominant unit for background shading
    dominant_units = df[['elevation', 'dominant_unit_idx']].copy()

    # Drop rows where all Hill means are NaN
    hill_cols = ['N0_mean', 'N1_mean', 'N2_mean']
    valid = df[hill_cols].notna().any(axis=1)
    df_clean = df.loc[valid].copy()

    max_hill_z = find_max_hill_z(df)
    print(f"    max_hill_z = {max_hill_z:.2f} m")

    # Generate pre-stepped CSV
    half_dz = DZ / 2.0
    data_cols = [c for c in df_clean.columns
                 if c not in ('elevation', 'dominant_unit_idx')]
    stepped_rows = []
    for _, row in df_clean.iterrows():
        z = row['elevation']
        vals = {c: row[c] for c in data_cols}
        stepped_rows.append({'elevation': round(z - half_dz, 6), **vals})
        stepped_rows.append({'elevation': round(z + half_dz, 6), **vals})

    df_stepped = pd.DataFrame(stepped_rows)
    for col in df_stepped.columns:
        if df_stepped[col].dtype == np.float64:
            df_stepped[col] = df_stepped[col].round(6)
    stepped_path = os.path.join(output_dir, f'hill_stepped_{eq_label}.csv')
    df_stepped.to_csv(stepped_path, index=False, float_format='%.6f')
    print(f"  Wrote {stepped_path} ({len(df_stepped)} rows, pre-stepped)")

    # Generate background shading
    bg_path = os.path.join(output_dir, f'bg_hill_{eq_label}.txt')
    with open(bg_path, 'w') as f:
        f.write(f'% Background shading for Hill panel, {eq_label}\n')
        for _, row in dominant_units.iterrows():
            z = row['elevation']
            if z > max_hill_z:
                break
            buf_unit = int(row['dominant_unit_idx'])
            if buf_unit not in UNIT_COLOR_MAP:
                continue
            color = UNIT_COLOR_MAP[buf_unit]
            f.write(f'\\fill[{color}, opacity=0.15] '
                    f'(axis cs:{HILL_XMIN:.1f},{z - half_dz:.4f}) rectangle '
                    f'(axis cs:{HILL_XMAX:.1f},{z + half_dz:.4f});\n')
    print(f"  Wrote {bg_path}")

    return max_hill_z, dominant_units


def process_Rc(panel_dir, panel_letter, eq_label, eq_count, output_dir,
               max_hill_z, dominant_units):
    """Read Rc panel CSV, write per-unit mean CSVs + envelope TikZ fills."""
    df = read_panel_csv(panel_dir, panel_letter, 'Rc_sensitivity', eq_count)
    half_dz = DZ / 2.0

    units = ['soil', 'upper_marsh', 'marsh', 'mud']

    # Background shading for Rc panel
    bg_path = os.path.join(output_dir, f'bg_Rc_{eq_label}.txt')
    with open(bg_path, 'w') as f:
        f.write(f'% Background shading for Rc panel, {eq_label}\n')
        for _, row in dominant_units.iterrows():
            z = row['elevation']
            if z > max_hill_z:
                break
            buf_unit = int(row['dominant_unit_idx'])
            if buf_unit not in UNIT_COLOR_MAP:
                continue
            color = UNIT_COLOR_MAP[buf_unit]
            f.write(f'\\fill[{color}, opacity=0.15] '
                    f'(axis cs:{RC_XMIN:.1f},{z - half_dz:.4f}) rectangle '
                    f'(axis cs:{RC_XMAX:.1f},{z + half_dz:.4f});\n')
    print(f"  Wrote {bg_path}")

    for unit in units:
        cols_mean = f'Rc_{unit}_mean'
        cols_min = f'Rc_{unit}_min'
        cols_max = f'Rc_{unit}_max'

        valid = (df[cols_mean].notna() &
                 (df[cols_mean] < 50) &
                 (df['elevation'] <= max_hill_z))
        df_unit = df.loc[valid, ['elevation', cols_mean, cols_min, cols_max]].copy()

        if len(df_unit) == 0:
            print(f"  Skipped Rc_{unit}_{eq_label} (no valid data)")
            continue

        for col in [cols_mean, cols_min, cols_max]:
            df_unit[col] = df_unit[col].clip(lower=0, upper=RC_CLIP_MAX)

        # Write mean-only CSV
        mean_df = df_unit[['elevation', cols_mean]].copy()
        for col in mean_df.columns:
            if mean_df[col].dtype == np.float64:
                mean_df[col] = mean_df[col].round(6)
        mean_path = os.path.join(output_dir, f'Rc_{unit}_{eq_label}.csv')
        mean_df.to_csv(mean_path, index=False, float_format='%.6f')

        # Write envelope as TikZ fill commands
        tikz_color = TIKZ_COLOR_MAP[unit]
        env_path = os.path.join(output_dir, f'Rc_env_{unit}_{eq_label}.txt')
        with open(env_path, 'w') as f:
            f.write(f'% Rc envelope for {unit}, {eq_label}\n')
            for _, row in df_unit.iterrows():
                z = row['elevation']
                rc_min = row[cols_min]
                rc_max = row[cols_max]
                if np.isnan(rc_min) or np.isnan(rc_max):
                    continue
                f.write(f'\\fill[{tikz_color}, opacity=0.2] '
                        f'(axis cs:{rc_min:.4f},{z - half_dz:.4f}) rectangle '
                        f'(axis cs:{rc_max:.4f},{z + half_dz:.4f});\n')

        print(f"  Wrote {env_path} + {mean_path} ({len(df_unit)} rows)")


def main():
    parser = argparse.ArgumentParser(description='Generate Fig6 TikZ data')
    parser.add_argument('--panel-dir', default=None,
                        help='Path to panel CSV directory')
    parser.add_argument('--output-dir', default='fig6_data',
                        help='Output directory for generated files')
    args = parser.parse_args()

    if args.panel_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(script_dir, '..', '..', 'scratch', 'fig6', 'data')
        if os.path.isdir(candidate):
            args.panel_dir = os.path.abspath(candidate)
        else:
            args.panel_dir = os.path.abspath(
                os.path.join('scratch', 'fig6', 'data'))

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Panel data: {args.panel_dir}")
    print(f"Output dir: {args.output_dir}")
    print()

    for i, eq_label in enumerate(EQ_LABELS):
        eq_count = EQ_COUNTS[i]
        print(f"Processing {eq_label} (column {i+1})...")

        # 1. Fractions
        process_fractions(args.panel_dir, FRAC_PANELS[i], eq_label,
                          eq_count, args.output_dir)

        # 2. Hill numbers + background shading
        max_hill_z, dominant_units = process_hill(
            args.panel_dir, HILL_PANELS[i], eq_label, eq_count,
            args.output_dir)

        # 3. Rc + envelopes + Rc background shading
        process_Rc(args.panel_dir, RC_PANELS[i], eq_label, eq_count,
                   args.output_dir, max_hill_z, dominant_units)
        print()

    n_files = len(os.listdir(args.output_dir))
    print(f"Done. Generated {n_files} files in {args.output_dir}/")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Generate clean CSV data and TikZ background-shading commands for Fig5.

Reads summary CSVs from writing/Fig5/run_eq03_110_data/ and produces:
  - fig5_data/fractions_{scenario}.csv   (clean fixed-point, no NaN)
  - fig5_data/hill_{scenario}.csv        (NaN rows stripped)
  - fig5_data/Rc_{scenario}.csv          (NaN rows stripped, clipped)
  - fig5_data/bg_hill_{scenario}.txt     (TikZ fill commands for Row 2 background)
  - fig5_data/bg_Rc_{scenario}.txt       (TikZ fill commands for Row 3 background)

Usage:
    python generate_tikz_fig5.py [--data-dir PATH]
"""

import os
import argparse
import numpy as np
import pandas as pd

SCENARIOS = ['e', 'a', 'b', 'c', 'd']

# buffer_unit index -> TikZ color name (matches Fig4 color definitions)
UNIT_COLOR_MAP = {
    0: 'soil',         # red
    1: 'uppermarsh',   # blue
    2: 'marsh',        # green
    3: 'mud',          # brown
}

DZ = 0.05  # elevation spacing in the summary data

# Axis x-ranges for background shading rectangles
HILL_XMIN, HILL_XMAX = 1.0, 5.0
RC_XMIN, RC_XMAX = 0.0, 3.0

RC_CLIP_MAX = 4.5  # clip Rc values for display


def find_max_hill_z(hill_df):
    """Find the maximum elevation with valid (non-NaN) Hill number data."""
    valid = hill_df[['N0_mean', 'N1_mean', 'N2_mean']].notna().any(axis=1)
    if valid.any():
        return hill_df.loc[valid, 'elevation'].max()
    return 0.0


def process_fractions(scenario, data_dir, output_dir):
    """Read fractions_summary.csv, clean, and write fixed-point CSV."""
    path = os.path.join(data_dir, f'scenario_{scenario}',
                        f'scenario_{scenario}', 'fractions_summary.csv')
    df = pd.read_csv(path)
    # Round to 6 decimal places and write fixed-point
    for col in df.columns:
        df[col] = df[col].round(6)
    outpath = os.path.join(output_dir, f'fractions_{scenario}.csv')
    df.to_csv(outpath, index=False, float_format='%.6f')
    print(f"  Wrote {outpath} ({len(df)} rows)")
    return df


def process_hill(scenario, data_dir, output_dir):
    """Read hill_summary.csv, strip NaN rows, write clean + pre-stepped CSVs.

    The pre-stepped CSV duplicates each row at (z - dz/2) and (z + dz/2) to
    create step-mid coordinates that pgfplots can render as regular line plots.
    This avoids the fill-between + const-plot-mark-mid rendering artifacts.
    """
    path = os.path.join(data_dir, f'scenario_{scenario}',
                        f'scenario_{scenario}', 'hill_summary.csv')
    df = pd.read_csv(path)
    # Drop rows where ALL Hill number means are NaN
    valid = df[['N0_mean', 'N1_mean', 'N2_mean']].notna().any(axis=1)
    df_clean = df[valid].copy()
    for col in df_clean.columns:
        df_clean[col] = df_clean[col].round(6)

    # Write standard clean CSV
    outpath = os.path.join(output_dir, f'hill_{scenario}.csv')
    df_clean.to_csv(outpath, index=False, float_format='%.6f')
    print(f"  Wrote {outpath} ({len(df_clean)} rows)")

    # Generate pre-stepped CSV for pgfplots fill-between compatibility
    half_dz = DZ / 2.0
    stepped_rows = []
    data_cols = [c for c in df_clean.columns if c != 'elevation']
    for _, row in df_clean.iterrows():
        z = row['elevation']
        vals = {c: row[c] for c in data_cols}
        # Lower edge of step
        stepped_rows.append({'elevation': round(z - half_dz, 6), **vals})
        # Upper edge of step
        stepped_rows.append({'elevation': round(z + half_dz, 6), **vals})

    df_stepped = pd.DataFrame(stepped_rows)
    stepped_path = os.path.join(output_dir, f'hill_stepped_{scenario}.csv')
    df_stepped.to_csv(stepped_path, index=False, float_format='%.6f')
    print(f"  Wrote {stepped_path} ({len(df_stepped)} rows, pre-stepped)")

    return df, df_clean


def process_Rc(scenario, data_dir, output_dir, max_hill_z):
    """Read Rc_summary.csv, write per-unit mean CSVs and envelope TikZ fills.

    Instead of using pgfplots fill-between (which creates closure artifacts),
    generate explicit \\fill rectangles for each elevation band, exactly like
    the background shading approach. This gives pixel-perfect envelopes.
    """
    path = os.path.join(data_dir, f'scenario_{scenario}',
                        f'scenario_{scenario}', 'Rc_summary.csv')
    df = pd.read_csv(path)

    units = ['soil', 'upper_marsh', 'marsh', 'mud']
    tikz_color_map = {
        'soil': 'soil',
        'upper_marsh': 'uppermarsh',
        'marsh': 'marsh',
        'mud': 'mud',
    }
    half_dz = DZ / 2.0

    for unit in units:
        cols_mean = f'Rc_{unit}_mean'
        cols_min = f'Rc_{unit}_min'
        cols_max = f'Rc_{unit}_max'

        # Keep only rows where this unit has valid data AND within max_hill_z
        valid = (df[cols_mean].notna() &
                 (df[cols_mean] < 50) &
                 (df['elevation'] <= max_hill_z))
        df_unit = df.loc[valid, ['elevation', cols_mean, cols_min, cols_max]].copy()

        if len(df_unit) == 0:
            print(f"  Skipped Rc_{unit}_{scenario} (no valid data)")
            continue

        # Clip to display range
        for col in [cols_mean, cols_min, cols_max]:
            df_unit[col] = df_unit[col].clip(lower=0, upper=RC_CLIP_MAX)

        # Write mean-only CSV for the line plot
        mean_df = df_unit[['elevation', cols_mean]].copy()
        for col in mean_df.columns:
            if mean_df[col].dtype == np.float64:
                mean_df[col] = mean_df[col].round(6)
        mean_path = os.path.join(output_dir, f'Rc_{unit}_{scenario}.csv')
        mean_df.to_csv(mean_path, index=False, float_format='%.6f')

        # Write envelope as TikZ fill commands
        tikz_color = tikz_color_map[unit]
        env_path = os.path.join(output_dir,
                                f'Rc_env_{unit}_{scenario}.txt')
        with open(env_path, 'w') as f:
            f.write(f'% Rc envelope for {unit}, scenario {scenario.upper()}\n')
            for _, row in df_unit.iterrows():
                z = row['elevation']
                rc_min = row[cols_min]
                rc_max = row[cols_max]
                if np.isnan(rc_min) or np.isnan(rc_max):
                    continue
                z_lo = z - half_dz
                z_hi = z + half_dz
                f.write(f'\\fill[{tikz_color}, opacity=0.2] '
                        f'(axis cs:{rc_min:.4f},{z_lo:.4f}) rectangle '
                        f'(axis cs:{rc_max:.4f},{z_hi:.4f});\n')
        n_bands = sum(1 for _ in open(env_path)) - 1
        print(f"  Wrote {env_path} ({n_bands} bands) + {mean_path} "
              f"({len(mean_df)} rows)")

    return df


def generate_background_shading(scenario, rc_df, max_hill_z, output_dir):
    """Generate TikZ fill commands for background unit-dominance shading."""
    half_dz = DZ / 2.0

    for row_type, xmin, xmax in [('hill', HILL_XMIN, HILL_XMAX),
                                  ('Rc', RC_XMIN, RC_XMAX)]:
        outpath = os.path.join(output_dir, f'bg_{row_type}_{scenario}.txt')
        with open(outpath, 'w') as f:
            f.write(f'% Background unit-dominance shading for {row_type} '
                    f'panel, scenario {scenario.upper()}\n')
            for _, row in rc_df.iterrows():
                z = row['elevation']
                if z > max_hill_z:
                    break
                buf_unit = int(row['buffer_unit'])
                if buf_unit not in UNIT_COLOR_MAP:
                    continue
                color = UNIT_COLOR_MAP[buf_unit]
                z_lo = z - half_dz
                z_hi = z + half_dz
                f.write(f'\\fill[{color}, opacity=0.15] '
                        f'(axis cs:{xmin:.1f},{z_lo:.4f}) rectangle '
                        f'(axis cs:{xmax:.1f},{z_hi:.4f});\n')
        n_lines = sum(1 for _ in open(outpath)) - 1  # subtract comment line
        print(f"  Wrote {outpath} ({n_lines} bands)")


def main():
    parser = argparse.ArgumentParser(description='Generate Fig5 TikZ data')
    parser.add_argument('--data-dir', default=None,
                        help='Path to run_eq03_110_data/ directory')
    parser.add_argument('--output-dir', default='fig5_data',
                        help='Output directory for generated files')
    args = parser.parse_args()

    # Default data directory: relative to writing/Fig5/
    if args.data_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # Try relative path first (when running from scratch)
        candidate = os.path.join(script_dir, '..', '..', 'writing', 'Fig5',
                                 'run_eq03_110_data')
        if os.path.isdir(candidate):
            args.data_dir = os.path.abspath(candidate)
        else:
            args.data_dir = os.path.abspath(
                os.path.join('writing', 'Fig5', 'run_eq03_110_data'))

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Data source: {args.data_dir}")
    print(f"Output dir:  {args.output_dir}")
    print()

    for scenario in SCENARIOS:
        print(f"Processing scenario {scenario.upper()}...")

        # 1. Fractions
        process_fractions(scenario, args.data_dir, args.output_dir)

        # 2. Hill numbers (need full df for max_hill_z, clean df for output)
        hill_full, hill_clean = process_hill(scenario, args.data_dir,
                                             args.output_dir)
        max_hill_z = find_max_hill_z(hill_full)
        print(f"    max_hill_z = {max_hill_z:.2f} m")

        # 3. Rc (also provides buffer_unit for shading)
        rc_df = process_Rc(scenario, args.data_dir, args.output_dir,
                           max_hill_z)

        # 4. Background shading
        generate_background_shading(scenario, rc_df, max_hill_z,
                                    args.output_dir)
        print()

    print(f"Done. Generated {len(os.listdir(args.output_dir))} files "
          f"in {args.output_dir}/")


if __name__ == '__main__':
    main()

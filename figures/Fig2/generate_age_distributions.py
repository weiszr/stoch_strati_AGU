#!/usr/bin/env python3
"""
Enhanced plot for test_C_1 scenario using RANGE detection mode

This script creates the same enhanced visualization but using range detection mode
to show age distributions for events within specific elevation bands rather than
below cumulative thresholds.

Author: Generated for range mode test_C_1 visualization  
Date: 2025-01-09
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import multiprocessing as mp
from scipy import stats

# ================================================================
# CONFIGURATION PARAMETERS
# ================================================================

STORAGE_DIR = "/mnt/rwsyna/syndata/stochastic_strati"
SCENARIO = "d"
REPLICATE = "2"


# Conditions using RANGE detection mode - specific elevation bands (reduced to 2)
CONDITIONS = [
    (0.1, 0.4, 5),   # Condition 1: sand units between 0.1-0.4m elevation
    (0.8, 1.2, 5),   # Condition 2: sand units between 0.8-1.2m elevation
]

MIN_CONSEC_ROWS = 5
SX_IS_ELEVATION = True
DETECTION_MODE = 'range'  # Use RANGE mode instead of below
BIN_WIDTH = 20  # Fixed bin width for consistent binning

# Colors for two distributions
COLORS = ['#5dade2', '#f4a460']  # Light blue, sandy brown
CONDITION_LABELS = [
    'Cond 1 (0.1-0.4m, 1st event - youngest)',
    'Cond 2 (0.8-1.2m, 2nd event)',
]

MAX_WORKERS = 12  # Optimized: Reduced from 48 to prevent CPU thrashing and network contention

# ================================================================
# DATA LOADING FUNCTIONS (same as enhanced version)
# ================================================================

def _runs(arr):
    """Find consecutive runs of True values in a boolean array"""
    # Add padding to handle edge cases
    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(int))
    
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    
    return list(zip(starts, ends))


def read_stratigraphy(folder, storage_dir):
    """Load stratigraphic data for a folder"""
    folder_path = Path(storage_dir) / folder / "data"
    sx_file = folder_path / "strati_x.npy"
    sy_file = folder_path / "strati_y.npy"
    
    if not (sx_file.exists() and sy_file.exists()):
        return None, None
    
    try:
        sx = np.load(sx_file)
        sy = np.load(sy_file)
        return sx, sy
    except Exception:
        return None, None


def load_timing(folder, storage_dir):
    """Load timing data for a folder"""
    folder_path = Path(storage_dir) / folder / "data"
    aux_file = folder_path / "auxiliary.npz"
    
    if not aux_file.exists():
        return None
    
    try:
        with np.load(aux_file) as data:
            timing = data['timing']
            return timing
    except Exception:
        return None


def analyse_one_folder(folder, storage_dir, conditions, min_consec_rows, sx_is_elevation, detection_mode='range'):
    """Analyze one simulation folder for geological conditions using RANGE detection"""

    # Load data
    sx, sy = read_stratigraphy(folder, storage_dir)
    timing = load_timing(folder, storage_dir)

    if sx is None or sy is None or timing is None:
        return folder, [[] for _ in conditions]

    n_rows, n_cols = sx.shape
    results = [[] for _ in conditions]
    
    # Sample columns (use all columns for comprehensive analysis)
    sampled_cols = list(range(0, n_cols, max(1, n_cols // 5000)))
    
    for col in sampled_cols:
        # Step 1: Find ALL sand events in this column
        all_sand_mask = (sy[:, col] == 5)  # Look for all sand deposits (unit 5)
        all_events = []
        
        for s, e in _runs(all_sand_mask):
            if e - s < min_consec_rows:
                continue
            # Check that run is bounded by different units
            above_ok = (s == 0) or (sy[s-1, col] != 5)
            below_ok = (e == n_rows) or (sy[e, col] != 5)
            if above_ok and below_ok:
                mean_elevation = sx[s:e, col].mean()
                all_events.append((s, e, mean_elevation))
        
        # Step 2: Sort events by elevation (bottom to top, oldest to youngest stratigraphically)
        events_sorted = sorted(all_events, key=lambda x: x[2])


        # Step 3: Check each condition with proper chronological event assignment
        # OPTIMIZATION: Pre-compute events_below_range for all conditions to avoid redundant calculations
        events_below_cache = {}
        for cond_idx, (zmin, zmax, _) in enumerate(conditions):
            events_below_cache[cond_idx] = sum(1 for _, _, elev in events_sorted if elev < zmin)

        for condition_idx, (zmin, zmax, target_unit) in enumerate(conditions):
            target_event_number = condition_idx  # 0 for Cond1, 1 for Cond2, 2 for Cond3

            # Find events within this elevation range
            events_in_range = []
            for event_idx, (s, e, mean_elev) in enumerate(events_sorted):
                if zmin <= mean_elev <= zmax:
                    events_in_range.append((event_idx, mean_elev))

            # OPTIMIZATION: Use cached events_below_range value
            events_below_range = events_below_cache[condition_idx]

            # For each event in range, check if it's at the correct chronological position
            for event_idx, mean_elev in events_in_range:
                # This event's chronological position relative to the range
                chronological_position = events_below_range + events_in_range.index((event_idx, mean_elev))

                # Check if this is the correct chronological event for this condition
                is_correct_event = (chronological_position == target_event_number)


                # Step 4: Only add if this is the correct chronological event
                if is_correct_event and event_idx < timing.shape[0] and col < timing.shape[1]:
                    event_age = timing[event_idx, col]
                    if not np.isnan(event_age) and event_age > 0:
                        results[condition_idx].append(event_age)


                        # OPTIMIZATION: Early termination - break after finding the correct event
                        break
    
    return folder, results


# ================================================================
# STATISTICAL CALCULATION FUNCTIONS (same as enhanced version)
# ================================================================

def calculate_mode_from_histogram(data, bins):
    """Calculate mode from histogram bins"""
    if len(data) == 0:
        return np.nan
        
    hist_counts, bin_edges = np.histogram(data, bins=bins, density=True)
    max_bin_idx = np.argmax(hist_counts)
    # Mode is the center of the bin with highest density
    mode = (bin_edges[max_bin_idx] + bin_edges[max_bin_idx + 1]) / 2
    return mode


def calculate_statistics(data):
    """Calculate mean, median, and mode for a dataset"""
    if len(data) == 0:
        return {'mean': np.nan, 'median': np.nan, 'mode': np.nan}
    
    data_array = np.array(data)
    
    # Basic statistics
    mean_val = np.mean(data_array)
    median_val = np.median(data_array)
    
    # Mode using scipy stats (for comparison)
    try:
        mode_result = stats.mode(data_array, keepdims=False)
        mode_val = mode_result.mode if hasattr(mode_result, 'mode') else mode_result[0]
    except:
        mode_val = mean_val  # Fallback to mean if mode calculation fails
    
    return {
        'mean': mean_val,
        'median': median_val,
        'mode': mode_val
    }


# ================================================================
# DATA EXPORT FUNCTIONS FOR TIKZ
# ================================================================

def export_violin_coordinates(condition_data, condition_stats, bin_edges):
    """Export violin plot coordinates for TikZ with dynamic positioning"""
    from scipy.stats import gaussian_kde

    # Calculate max density to position violins above histograms (like matplotlib version)
    max_density = 0
    for cond_data in condition_data:
        if len(cond_data) > 0:
            hist_counts, _ = np.histogram(cond_data, bins=bin_edges, density=True)
            max_density = max(max_density, np.max(hist_counts))

    # Calculate violin positioning (matching matplotlib logic)
    violin_spacing = max_density * 0.1  # spacing between histograms and violins
    violin_baseline = max_density + violin_spacing
    violin_width = max_density * 0.4 / 3 * 0.7  # violin height
    violin_level_spacing = violin_width + (violin_spacing * 0.3)  # spacing between violin levels

    violin_files = []

    for i, cond_data in enumerate(condition_data):
        if len(cond_data) > 1:
            # Generate KDE
            kde = gaussian_kde(cond_data)
            x_violin = np.linspace(min(cond_data), max(cond_data), 200)
            y_violin_raw = kde(x_violin)

            # Normalize and scale for TikZ to match violin_width
            y_violin_normalized = y_violin_raw / np.max(y_violin_raw) * violin_width

            # Calculate center position dynamically (matching statistics export)
            violin_level_offset = i * violin_level_spacing
            violin_center = violin_baseline + violin_level_offset + (violin_width / 2)

            # Upper and lower boundaries
            y_upper = violin_center + y_violin_normalized / 2
            y_lower = violin_center - y_violin_normalized / 2

            # Save upper boundary file
            upper_file = f'Fig2_violin{i+1}_upper.dat'
            np.savetxt(upper_file,
                      np.column_stack([x_violin, y_upper]),
                      fmt='%.6f', header='x y', comments='')
            violin_files.append(upper_file)

            # Save lower boundary file
            lower_file = f'Fig2_violin{i+1}_lower.dat'
            np.savetxt(lower_file,
                      np.column_stack([x_violin, y_lower]),
                      fmt='%.6f', header='x y', comments='')
            violin_files.append(lower_file)

    return violin_files


def export_histogram_data(condition_data, bin_edges):
    """Export histogram data for TikZ const plot (uses bin edges, not centers)"""
    histogram_data = []

    for i, cond_data in enumerate(condition_data):
        if len(cond_data) > 0:
            hist_counts, _ = np.histogram(cond_data, bins=bin_edges, density=True)
            histogram_data.append(hist_counts)
        else:
            histogram_data.append(np.zeros(len(bin_edges)-1))

    # For const plot in TikZ, we need bin edges with their corresponding densities
    # Each bin edge gets the density of the bin to its right
    # Format: [left_edge, density_for_this_bin, density_for_this_bin]
    output_data = []

    # Add each bin edge with its density
    for i in range(len(bin_edges)-1):
        x_val = bin_edges[i]
        cond1_density = histogram_data[0][i] if len(histogram_data) > 0 else 0.0
        cond2_density = histogram_data[1][i] if len(histogram_data) > 1 else 0.0
        output_data.append([x_val, cond1_density, cond2_density])

    # Add final bin edge with zero densities to close the plot
    x_val = bin_edges[-1]
    output_data.append([x_val, 0.0, 0.0])

    output = np.array(output_data)

    hist_file = 'Fig2_histogram_data.dat'
    np.savetxt(hist_file, output,
               fmt='%.6f', header='x cond1 cond2', comments='')
    return hist_file


def export_tikz_statistics(condition_data, condition_stats, bin_edges):
    """Export statistics for TikZ macros with dynamic violin positioning"""

    # Calculate max density to position violins above histograms (like matplotlib version)
    max_density = 0
    for cond_data in condition_data:
        if len(cond_data) > 0:
            hist_counts, _ = np.histogram(cond_data, bins=bin_edges, density=True)
            max_density = max(max_density, np.max(hist_counts))

    # Calculate violin positioning (matching matplotlib logic)
    violin_spacing = max_density * 0.1  # spacing between histograms and violins
    violin_baseline = max_density + violin_spacing
    violin_width = max_density * 0.4 / 3 * 0.7  # violin height
    violin_level_spacing = violin_width + (violin_spacing * 0.3)  # spacing between violin levels

    stats_file = 'Fig2_violin_stats.tex'

    with open(stats_file, 'w') as f:
        f.write("% Violin plot statistics for TikZ\n")
        f.write("% Generated by example.py\n")
        f.write(f"% Max density: {max_density:.6f}\n")
        f.write(f"% Violin baseline: {violin_baseline:.6f}\n\n")

        condition_names = ['A', 'B']  # For TikZ macro names

        for i, (stats, name) in enumerate(zip(condition_stats, condition_names)):
            if not np.isnan(stats['mean']):
                # Calculate additional statistics
                q1 = np.percentile(condition_data[i], 25) if len(condition_data[i]) > 0 else np.nan
                q3 = np.percentile(condition_data[i], 75) if len(condition_data[i]) > 0 else np.nan
                hist_mode = stats.get('hist_mode', stats['mode'])

                # Calculate violin center (matching matplotlib positioning)
                violin_level_offset = i * violin_level_spacing
                violin_center = violin_baseline + violin_level_offset + (violin_width / 2)

                f.write(f"% Condition {i+1} statistics:\n")
                f.write(f"% Mean: {stats['mean']:.1f}, Median: {stats['median']:.1f}, Mode: {hist_mode:.1f}\n")
                f.write(f"% Q1: {q1:.1f}, Q3: {q3:.1f}\n")

                # TikZ macros
                f.write(f"\\def\\condition{name}Median{{{stats['median']:.1f}}}\n")
                f.write(f"\\def\\condition{name}Mode{{{hist_mode:.1f}}}\n")
                f.write(f"\\def\\condition{name}QOne{{{q1:.1f}}}\n")
                f.write(f"\\def\\condition{name}QThree{{{q3:.1f}}}\n")
                f.write(f"\\def\\condition{name}ViolinCenter{{{violin_center:.6f}}}\n")
                f.write("\n")

    return stats_file


# ================================================================
# MAIN PLOTTING FUNCTION
# ================================================================

def create_enhanced_c1_range_plot():
    """Create enhanced plot for test_C_1 with RANGE detection mode"""
    
    
    # Discover folders for test_C_1
    storage_path = Path(STORAGE_DIR)
    pattern = f"test_{SCENARIO}???_{REPLICATE}"
    folders = sorted([p.name for p in storage_path.glob(pattern) if p.is_dir()])

    print(f"Found {len(folders)} folders matching {pattern}")
    
    # Parallel analysis of folders
    
    if os.name != "nt":  # POSIX systems
        ctx = mp.get_context("fork")
    else:  # Windows
        ctx = mp.get_context("spawn")
        
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx) as executor:
        futures = []
        for folder in folders:
            future = executor.submit(analyse_one_folder,
                                   folder, STORAGE_DIR,
                                   CONDITIONS, MIN_CONSEC_ROWS, SX_IS_ELEVATION, DETECTION_MODE)
            futures.append(future)
        
        # Collect results
        all_results = {}
        for future in tqdm(futures, desc="Processing"):
            folder, results = future.result()
            all_results[folder] = results
    
    # Aggregate data across all folders for each condition
    condition_data = [[] for _ in CONDITIONS]
    
    for folder_results in all_results.values():
        for i, condition_vals in enumerate(folder_results):
            condition_data[i].extend(condition_vals)
    
    # Calculate summary statistics
    total_events = sum(len(cond_data) for cond_data in condition_data)

    # Validation: Check for potential issues
    total_folders = len(all_results)
    expected_total = total_folders * 5000 * 7  # folders * sampled_cols * events_per_col (approx)



    # Check if ranges are truly exclusive (no overlapping elevations)
    range_overlaps = []
    for i, (zmin1, zmax1, _) in enumerate(CONDITIONS):
        for j, (zmin2, zmax2, _) in enumerate(CONDITIONS[i+1:], i+1):
            if not (zmax1 < zmin2 or zmax2 < zmin1):  # Check for overlap
                range_overlaps.append((i+1, j+1))



    
    # Calculate bin edges for consistent binning
    all_data = [val for cond_data in condition_data for val in cond_data if cond_data]
    if not all_data:
        print("No data found!")
        return None, None, None
        
    data_min, data_max = min(all_data), max(all_data)
    bin_edges = np.arange(0, data_max + BIN_WIDTH, BIN_WIDTH)
    
    
    # Calculate statistics for each condition
    condition_stats = []
    for i, cond_data in enumerate(condition_data):
        stats_dict = calculate_statistics(cond_data)
        # Also calculate histogram-based mode
        if len(cond_data) > 0:
            hist_mode = calculate_mode_from_histogram(cond_data, bin_edges)
            stats_dict['hist_mode'] = hist_mode
            # Calculate interquartile range
            q1 = np.percentile(cond_data, 25)
            q3 = np.percentile(cond_data, 75)
            iqr = q3 - q1
            stats_dict['q1'] = q1
            stats_dict['q3'] = q3
            stats_dict['iqr'] = iqr
        else:
            stats_dict['hist_mode'] = np.nan
            stats_dict['q1'] = np.nan
            stats_dict['q3'] = np.nan
            stats_dict['iqr'] = np.nan
        condition_stats.append(stats_dict)

    
    # Return the processed data for visualization
    
    return condition_data, condition_stats, bin_edges


def plot_enhanced_visualization_range(condition_data, condition_stats, bin_edges):
    """Create unified plot with violin plots directly above histograms in same coordinate system"""

    # Create figure with single axis
    fig, ax = plt.subplots(figsize=(12, 10))

    # Get x-axis limits from data
    all_data = [val for cond_data in condition_data for val in cond_data if cond_data]
    x_min, x_max = 0, max(all_data) if all_data else 2000
    x_lim = (x_min, x_max)

    # ================================================================
    # STEP 1: Calculate histogram densities to determine max height
    # ================================================================

    histogram_data = []
    max_density = 0

    for i, (cond_data, color, label) in enumerate(zip(condition_data, COLORS, CONDITION_LABELS)):
        if len(cond_data) > 0:
            # Calculate histogram to get density values
            hist_counts, hist_edges = np.histogram(cond_data, bins=bin_edges, density=True)
            max_density = max(max_density, np.max(hist_counts))
            histogram_data.append((cond_data, hist_counts, hist_edges, color, label))

    # ================================================================
    # STEP 2: Draw histograms at bottom of plot
    # ================================================================

    for cond_data, hist_counts, hist_edges, color, label in histogram_data:
        ax.hist(cond_data, bins=bin_edges, density=True, alpha=0.6,
                color=color, label=label)

    # ================================================================
    # STEP 3: Calculate violin positioning above histograms
    # ================================================================

    # Add spacing between histograms and violins
    violin_spacing = max_density * 0.1  # Reduced spacing for multiple levels
    violin_baseline = max_density + violin_spacing

    # Width for each violin (reduced to 1/3 of original size, then further reduced by 0.7)
    violin_width = max_density * 0.4 / 3 * 0.7  # Violin height reduced to 1/3 then 0.7x

    # Calculate individual y-positions for each violin plot
    violin_level_spacing = violin_width + violin_spacing * 0.5  # Space between violin levels

    # ================================================================
    # STEP 4: Draw violin plots above histograms
    # ================================================================

    valid_data = [cond_data for cond_data in condition_data if len(cond_data) > 0]
    valid_indices = [i for i, cond_data in enumerate(condition_data) if len(cond_data) > 0]

    if valid_data:
        # For each condition, draw a violin plot positioned above its histogram
        for i, (orig_idx, cond_data) in enumerate([(valid_indices[j], valid_data[j]) for j in range(len(valid_indices))]):

            # Calculate kernel density estimation for the violin shape
            from scipy.stats import gaussian_kde

            if len(cond_data) > 1:
                # Create KDE for smooth violin shape
                kde = gaussian_kde(cond_data)
                x_violin = np.linspace(min(cond_data), max(cond_data), 200)
                y_violin_raw = kde(x_violin)

                # Scale the violin width and position it at individual y-level
                y_violin_scaled = (y_violin_raw / np.max(y_violin_raw)) * violin_width

                # Position each violin at its own level (stacked vertically)
                violin_level_offset = orig_idx * violin_level_spacing
                violin_center = violin_baseline + violin_level_offset + (violin_width / 2)
                y_violin_upper = violin_center + (y_violin_scaled / 2)
                y_violin_lower = violin_center - (y_violin_scaled / 2)

                # Fill the violin shape (no label to avoid legend clutter)
                ax.fill_between(x_violin, y_violin_lower, y_violin_upper,
                               color=COLORS[orig_idx], alpha=0.7)

                # Add statistical markers
                mean_val = np.mean(cond_data)
                median_val = np.median(cond_data)
                mode_val = condition_stats[orig_idx]['hist_mode']
                q1 = np.percentile(cond_data, 25)
                q3 = np.percentile(cond_data, 75)

                # Draw statistical markers as circles at violin center
                # Black circle for median
                ax.plot(median_val, violin_center, 'o', color='black', markersize=6, alpha=0.9, zorder=5)

                # Blue circle for mode
                if not np.isnan(mode_val):
                    ax.plot(mode_val, violin_center, 'o', color='darkblue', markersize=6, alpha=0.9, zorder=5)

                # Add IQR lines at the individual violin center
                ax.plot([q1, q3], [violin_center, violin_center], color='gray', linewidth=2, alpha=0.8)

                # Add statistical labels above the circle markers
                label_offset = violin_spacing * 0.3

                # Median label above black circle
                # ax.text(median_val, violin_center + label_offset, f"Med={median_val:.0f}",
                #        ha='center', va='bottom', fontsize=8, color='black', fontweight='bold')

                # Mode label above blue circle
                # if not np.isnan(mode_val):
                #     ax.text(mode_val, violin_center + label_offset, f"Mo={mode_val:.0f}",
                #            ha='center', va='bottom', fontsize=8, color='darkblue', fontweight='bold')

    # ================================================================
    # STEP 5: Add separator line between histograms and violins
    # ================================================================

    separator_y = max_density + (violin_spacing / 2)
    ax.axhline(separator_y, color='gray', linestyle=':', alpha=0.5, linewidth=1)

    # ================================================================
    # STEP 6: Configure the plot
    # ================================================================

    # Set axis limits - extend y-axis to accommodate all violin levels and labels
    num_conditions = len([cond_data for cond_data in condition_data if len(cond_data) > 0])
    total_violin_height = violin_baseline + (num_conditions * violin_level_spacing) + (violin_spacing * 0.8)
    ax.set_ylim(0, total_violin_height)
    ax.set_xlim(x_lim)

    # Statistical circles are now drawn in the violin plotting loop above
    # This section is no longer needed

    # Labels and title
    ax.set_xlabel('Time (years)', fontsize=12)
    ax.set_ylabel('Density / Distribution Shape', fontsize=12)
    #ax.set_title('test_C_1 (RANGE mode) - Age Distributions with Violin Plots', fontsize=14, fontweight='bold')

    # Grid and legend
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')

    # Tight layout
    plt.tight_layout()

    # Save the plot
    output_file = 'fig2_example.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


# ================================================================
# MAIN EXECUTION
# ================================================================

if __name__ == "__main__":
    try:
        # Extract and process data
        result = create_enhanced_c1_range_plot()
        if result is not None:
            condition_data, condition_stats, bin_edges = result

            # Export all data for TikZ
            export_violin_coordinates(condition_data, condition_stats, bin_edges)
            export_histogram_data(condition_data, bin_edges)
            export_tikz_statistics(condition_data, condition_stats, bin_edges)

            # Create the visualization
            plot_enhanced_visualization_range(condition_data, condition_stats, bin_edges)
        else:
            pass  # No data found

    except Exception as e:
        raise
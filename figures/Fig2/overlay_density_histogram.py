#!/usr/bin/env python3
"""
Overlaid Density Histogram for Stochastic Stratigraphy Analysis

This script generates overlaid density histograms showing the distribution of event ages
for columns that satisfy ALL specified geological conditions, with duplicates removed.

Generates data files for Fig2.tex visualization.
"""

from pathlib import Path
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from scipy import stats

@dataclass
class Configuration:
    """Configuration settings for the analysis."""
    storage_dir: str = "/mnt/rwsyna/syndata/stochastic_strati"
    folder_glob: str = "test_d???_2"
    use_test_data: bool = False
    conditions: List[Tuple[float, float, int]] = None
    min_consec_rows: int = 1
    sx_is_elevation: bool = True
    binning_method: Union[str, int] = "auto"
    n_bins: int = 100
    bin_width: Optional[float] = None
    output_dir: Path = Path(".")
    n_jobs: int = -1
    show_progress: bool = True
    
    def __post_init__(self):
        """Initialize default conditions and validate parameters."""
        if self.conditions is None:
            self.conditions = [
                (0.15, 0.35, 5),   # condition 1: sand units between 0.9-1.1m elevation
                (0.6, 0.8, 5),   # condition 2: sand units between 4.0-4.2m elevation
            ]
        self.output_dir = Path(self.output_dir)
        
        if self.n_jobs == -1:
            self.n_jobs = os.cpu_count() or 1
        elif self.n_jobs < 1:
            self.n_jobs = 1
        elif self.n_jobs > (os.cpu_count() or 1):
            print(f"Warning: Requested {self.n_jobs} CPUs but only {os.cpu_count()} available")
            self.n_jobs = os.cpu_count() or 1
    
    @property
    def png_file(self) -> Path:
        """Path to output PNG file."""
        return self.output_dir / "Fig2_density_histogram.png"
    
    @property
    def data_file(self) -> Path:
        """Path to output data file."""
        return self.output_dir / "Fig2_histogram_data.dat"
    
    @property
    def clean_data_file(self) -> Path:
        """Path to clean histogram data file."""
        return self.output_dir / "Fig2_histogram_clean.dat"
    
    @property
    def curves_data_file(self) -> Path:
        """Path to density curves data file."""
        return self.output_dir / "Fig2_density_curves.dat"
    
    @property
    def summary_stats_file(self) -> Path:
        """Path to box plot summary statistics file."""
        return self.output_dir / "Fig2_summary_statistics.txt"


def read_stratigraphy(
    folder: str, 
    *, 
    storage_dir: str = ".", 
    mmap_mode: str = "r"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load stratigraphic data from binary .npy files.
    
    Uses memory mapping for efficient handling of large datasets.
    
    Parameters
    ----------
    folder : str
        Folder name containing the data files
    storage_dir : str
        Root directory path
    mmap_mode : str
        Memory mapping mode for numpy load
        
    Returns
    -------
    tuple of np.ndarray
        (strati_x, strati_y) elevation and category arrays
    """
    base = Path(storage_dir) / folder / "data"
    return (
        np.load(base / "strati_x.npy", mmap_mode=mmap_mode),
        np.load(base / "strati_y.npy", mmap_mode=mmap_mode),
    )


def load_timing(folder: str, *, storage_dir: str = ".") -> np.ndarray:
    """
    Load timing data from auxiliary.npz files.
    
    Parameters
    ----------
    folder : str
        Folder name containing the data
    storage_dir : str
        Root directory path
        
    Returns
    -------
    np.ndarray
        Timing array
    """
    with np.load(Path(storage_dir) / folder / "data" / "auxiliary.npz") as npz:
        return npz["timing"]


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """
    Find consecutive runs in a boolean mask.
    
    Parameters
    ----------
    mask : np.ndarray
        Boolean array
        
    Returns
    -------
    list of tuples
        [(start, end), ...] indices of consecutive True runs
    """
    if not mask.any():
        return []
    diff = np.diff(mask.astype(int), prepend=0, append=0)
    return list(zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)))


def process_folder(
    folder: str,
    *,
    storage_dir: str = ".",
    conditions: List[Tuple[float, float, int]],
    min_consec_rows: int,
    sx_is_elevation: bool,
) -> List[List[float]]:
    """
    Process one folder and return de-duplicated timing lists for each condition.
    
    This function:
    1. Loads stratigraphic data (elevations and categories) and timing data
    2. For each column, checks if ALL conditions are satisfied
    3. For each condition, counts consecutive runs of the target unit below threshold
    4. Maps the count to an event timing value
    5. Removes duplicate timing values to prevent double-counting
    
    Parameters
    ----------
    folder : str
        Folder name to process
    storage_dir : str
        Root directory containing data folders
    conditions : list of tuples
        [(z_min, z_max, unit_id), ...] geological conditions to check
    min_consec_rows : int
        Minimum length of consecutive rows to count as a valid run
    sx_is_elevation : bool
        True if strati_x contains elevation, False if depth
        
    Returns
    -------
    list of lists
        [list_cond1, list_cond2, ...] timing values for each condition
    """
    sx, sy = read_stratigraphy(folder, storage_dir=storage_dir)
    timing = load_timing(folder, storage_dir=storage_dir)
    n_rows, n_cols = sx.shape
    below_cmp = np.less if sx_is_elevation else np.greater

    buckets = [[] for _ in conditions]

    for col in range(n_cols):
        # AND test – column must meet every condition
        if not all(
            ((sy[:, col] == uid) & (sx[:, col] >= zmin) & (sx[:, col] <= zmax)).any()
            for zmin, zmax, uid in conditions
        ):
            continue

        # one timing value per condition
        for i, (zmin, _zmax, uid) in enumerate(conditions):
            cnt = 0
            below_mask = (sy[:, col] == uid) & below_cmp(sx[:, col], zmin)
            for s, e in _runs(below_mask):
                if e - s < min_consec_rows:
                    continue
                above_ok = (s == 0) or (sy[s - 1, col] != uid)
                below_ok = (e == n_rows) or (sy[e, col] != uid)
                if above_ok and below_ok:
                    cnt += 1
            t_val = timing[min(cnt, timing.shape[0] - 1), col]
            buckets[i].append(t_val)

    # Optimized sequential de-duplication
    deduped_buckets = []
    seen = set()
    
    for bucket in buckets:
        unique_vals = []
        for v in bucket:
            if v not in seen:
                unique_vals.append(v)
                seen.add(v)
        deduped_buckets.append(unique_vals)

    return deduped_buckets


def process_folder_wrapper(args: Tuple[str, str, List[Tuple[float, float, int]], int, bool]) -> Tuple[str, List[List[float]], int]:
    """
    Wrapper function for process_folder to work with multiprocessing.
    
    Parameters
    ----------
    args : tuple
        (folder_name, storage_dir, conditions, min_consec_rows, sx_is_elevation)
        
    Returns
    -------
    tuple
        (folder_name, timing_lists, total_hits)
    """
    folder, storage_dir, conditions, min_consec_rows, sx_is_elevation = args
    
    try:
        per_f = process_folder(
            folder,
            storage_dir=storage_dir,
            conditions=conditions,
            min_consec_rows=min_consec_rows,
            sx_is_elevation=sx_is_elevation,
        )
        hits = sum(len(vals) for vals in per_f)
        return folder, per_f, hits
    except Exception as e:
        print(f"Warning: Failed to process folder {folder}: {e}")
        return folder, [[] for _ in conditions], 0


def collect_times(
    config: Configuration
) -> List[List[float]]:
    """
    Collect timing data from all folders matching the glob pattern using parallel processing.
    
    Parameters
    ----------
    config : Configuration
        Configuration object with all settings
        
    Returns
    -------
    list of lists
        Timing values for each condition across all folders
    """
    storage_dir = Path(config.storage_dir)
    folders = sorted(p.name for p in storage_dir.glob(config.folder_glob) if p.is_dir())
    if not folders:
        raise RuntimeError(f"No folders match {config.folder_glob!r}")

    master = [[] for _ in config.conditions]
    total_hits = 0
    successful_folders = 0
    failed_folders = 0

    print(f"\nProcessing {len(folders)} folders matching '{config.folder_glob}' using {config.n_jobs} CPU(s):")
    
    if config.n_jobs == 1:
        # Single-threaded processing
        print("folder".ljust(15), "qualifying_cols".rjust(15))
        print("─" * 32)
        
        iterator = tqdm(folders, desc="Processing folders", disable=not config.show_progress)
        for folder in iterator:
            try:
                per_f = process_folder(
                    folder,
                    storage_dir=config.storage_dir,
                    conditions=config.conditions,
                    min_consec_rows=config.min_consec_rows,
                    sx_is_elevation=config.sx_is_elevation,
                )
                hits = sum(len(vals) for vals in per_f)
                for i, vals in enumerate(per_f):
                    master[i].extend(vals)
                total_hits += hits
                successful_folders += 1
                
                if config.show_progress:
                    iterator.set_postfix({'hits': hits, 'total_hits': total_hits})
                else:
                    print(folder.ljust(15), f"{hits:>15}")
                    
            except Exception as e:
                failed_folders += 1
                print(f"Warning: Failed to process folder {folder}: {e}")
    
    else:
        # Parallel processing
        folder_args = [
            (folder, config.storage_dir, config.conditions, 
             config.min_consec_rows, config.sx_is_elevation)
            for folder in folders
        ]
        
        with ProcessPoolExecutor(max_workers=config.n_jobs) as executor:
            future_to_folder = {
                executor.submit(process_folder_wrapper, args): args[0] 
                for args in folder_args
            }
            
            progress_bar = tqdm(
                as_completed(future_to_folder), 
                total=len(folders),
                desc="Processing folders",
                disable=not config.show_progress
            )
            
            results = []
            for future in progress_bar:
                folder_name = future_to_folder[future]
                try:
                    folder, per_f, hits = future.result()
                    results.append((folder, per_f, hits))
                    total_hits += hits
                    successful_folders += 1
                    
                    if config.show_progress:
                        progress_bar.set_postfix({
                            'current': folder, 
                            'hits': hits, 
                            'total_hits': total_hits,
                            'success': successful_folders,
                            'failed': failed_folders
                        })
                        
                except Exception as e:
                    failed_folders += 1
                    print(f"Warning: Failed to process folder {folder_name}: {e}")
            
            # Sort results by folder name to maintain consistent order
            results.sort(key=lambda x: x[0])
            
            # Aggregate results
            for folder, per_f, hits in results:
                for i, vals in enumerate(per_f):
                    master[i].extend(vals)

    # Print summary
    print(f"\nProcessing complete:")
    print(f"  • Successfully processed: {successful_folders}/{len(folders)} folders")
    if failed_folders > 0:
        print(f"  • Failed: {failed_folders} folders")
    print(f"  • Total qualifying columns: {total_hits}")
    
    return master


def create_test_data() -> List[List[float]]:
    """
    Create synthetic test data for demonstration purposes.
    
    Returns
    -------
    list of lists
        Synthetic timing data for two conditions
    """
    print("\nCreating synthetic test data for demonstration...")
    
    np.random.seed(42)
    
    # Condition 1: Earlier events (more frequent)
    cond1_data = np.random.gamma(2, 300, size=150)
    
    # Condition 2: Later events (less frequent) 
    cond2_data = np.random.gamma(3, 400, size=100) + 200
    
    # Clip to reasonable range
    cond1_data = np.clip(cond1_data, 0, 2000)
    cond2_data = np.clip(cond2_data, 0, 2000)
    
    return [cond1_data.tolist(), cond2_data.tolist()]


def determine_bin_edges(
    all_vals: np.ndarray,
    config: Configuration
) -> Tuple[np.ndarray, str]:
    """
    Determine histogram bin edges based on configuration.
    
    Parameters
    ----------
    all_vals : np.ndarray
        All data values combined
    config : Configuration
        Configuration with binning settings
        
    Returns
    -------
    tuple
        (bin_edges, description_string)
    """
    if config.bin_width is not None:
        # Fixed bin width
        data_min, data_max = all_vals.min(), all_vals.max()
        bin_edges = np.arange(data_min, data_max + config.bin_width, config.bin_width)
        bin_method = f"fixed width ({config.bin_width})"
    else:
        # Use the binning method (auto, or integer)
        if isinstance(config.binning_method, str) and config.binning_method == "auto":
            bin_edges = np.histogram_bin_edges(all_vals, bins="auto")
            bin_method = "auto (like Jupyter notebook)"
        else:
            bin_edges = np.histogram_bin_edges(all_vals, bins=config.n_bins)
            bin_method = f"fixed count ({config.n_bins})"
    
    return bin_edges, bin_method


def plot_and_save_data(
    timing_lists: List[List[float]], 
    config: Configuration,
    save_plot: bool = True
) -> Tuple[bool, List[dict], List[dict]]:
    """
    Create the overlaid density histogram and save both plot and data.
    
    Parameters
    ----------
    timing_lists : list of lists
        Timing data for each condition
    config : Configuration
        Configuration settings
    save_plot : bool
        Whether to save the matplotlib plot
        
    Returns
    -------
    tuple
        (success, histogram_peaks, kde_peaks) where success is bool,
        histogram_peaks and kde_peaks are lists of peak information dicts
    """
    # Remove empty lists, keep index for legend
    data_for_plot = [(i, lst) for i, lst in enumerate(timing_lists, 1) if lst]

    if not data_for_plot:
        print("\nNo qualifying data after de-duplication.")
        return False, [], []

    # Common bin edges from all data combined
    all_vals = np.concatenate([np.asarray(lst) for _, lst in data_for_plot])
    
    # Determine binning strategy
    bin_edges, bin_method = determine_bin_edges(all_vals, config)
    
    # Guard against edge case where only one bin edge exists
    if len(bin_edges) < 2:
        print(f"\nWarning: Insufficient data range for binning (only {len(bin_edges)} edge(s))")
        return False, [], []
    
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    
    print(f"\nBinning details:")
    print(f"  Data range: {all_vals.min():.1f} - {all_vals.max():.1f}")
    print(f"  Method: {bin_method}")
    print(f"  Number of bins: {len(bin_edges)-1}")
    if len(bin_edges) > 1:
        avg_width = (bin_edges[-1] - bin_edges[0]) / (len(bin_edges) - 1)
        print(f"  Average bin width: {avg_width:.1f}")

    if save_plot:
        # Create figure with publication-quality settings
        plt.figure(figsize=(8, 5))
        plt.rcParams.update({'font.size': 12})

    # Build density matrix and plot histograms
    density_cols, labels = [], []
    histogram_peaks = []  # Store peak information for histogram densities
    
    for idx, vals in data_for_plot:
        counts, _ = np.histogram(vals, bins=bin_edges, density=True)
        density_cols.append(counts)
        
        # Find peak location in histogram
        peak_idx = np.argmax(counts)
        peak_time = bin_centers[peak_idx]
        peak_density = counts[peak_idx]
        histogram_peaks.append({
            'condition': idx,
            'time': peak_time,
            'density': peak_density,
            'bin_index': peak_idx
        })
        
        labels.append(f"Condition {idx}")
        
        if save_plot:    
            plt.hist(
                vals,
                bins=bin_edges,
                density=True,
                alpha=0.5,
                label=labels[-1],
            )

    if save_plot:
        # Formatting
        plt.title("Density histogram (shared bins)")
        plt.xlabel("event age")
        plt.ylabel("density")
        plt.legend()
        plt.tight_layout()

        # Save plot
        plt.savefig(config.png_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved plot: {config.png_file}")
        plt.close()

    # Save histogram data
    if density_cols:
        ascii_mat = np.column_stack([bin_centers] + density_cols)
        header = "bin_center " + " ".join([f"density_cond{idx}" for idx, _ in data_for_plot])
        np.savetxt(config.data_file, ascii_mat, fmt="%.8f", header=header)
        # Save clean data with header compatible with pgfplots (no # comment)
        with open(config.clean_data_file, 'w') as f:
            f.write(header + '\n')
            np.savetxt(f, ascii_mat, fmt="%.8f")
        print(f"✓ Saved histogram data: {config.clean_data_file} ({ascii_mat.shape[0]} rows)")
        
        # Save bin edges data for const plot approach
        edges_file = config.output_dir / "Fig2_histogram_edges.dat"
        # For const plot, we need to replicate the last density value at the final edge
        extended_densities = []
        for density_col in density_cols:
            # Add the last density value to create final edge
            extended_col = np.append(density_col, density_col[-1])
            extended_densities.append(extended_col)
        
        edges_ascii_mat = np.column_stack([bin_edges] + extended_densities)
        edges_header = "x " + " ".join([f"y{idx}" for idx, _ in data_for_plot])
        with open(edges_file, 'w') as f:
            f.write(edges_header + '\n')
            np.savetxt(f, edges_ascii_mat, fmt="%.8f")
        print(f"✓ Saved edges data for const plot: {edges_file} ({edges_ascii_mat.shape[0]} rows)")
        
        # Generate and save KDE curves for smooth density lines
        kde_peaks = generate_kde_curves(data_for_plot, config, histogram_peaks)
        
        # Print density peak locations
        print_density_peaks(histogram_peaks, kde_peaks, config)
        
        # Save peak information to dedicated file
        save_density_peaks(histogram_peaks, kde_peaks, config, data_for_plot)

    return True, histogram_peaks if 'histogram_peaks' in locals() else [], kde_peaks if 'kde_peaks' in locals() else []


def calculate_and_save_box_plot_statistics(
    timing_lists: List[List[float]], 
    config: Configuration,
    histogram_peaks: Optional[List[dict]] = None,
    kde_peaks: Optional[List[dict]] = None
) -> None:
    """
    Calculate box plot statistics from timing data and save to file.
    
    Parameters
    ----------
    timing_lists : list of lists
        Timing data for each condition
    config : Configuration
        Configuration settings
    histogram_peaks : list of dict, optional
        Peak information from histogram analysis
    kde_peaks : list of dict, optional
        Peak information from KDE analysis
    """
    print("\nCalculating box plot statistics from real data...")
    
    stats_rows = []
    for i, timing_data in enumerate(timing_lists, 1):
        if timing_data:
            data_array = np.array(timing_data)
            
            # Calculate quartiles and extremes
            q25 = np.percentile(data_array, 25)
            median = np.percentile(data_array, 50)
            q75 = np.percentile(data_array, 75)
            min_val = np.min(data_array)
            max_val = np.max(data_array)
            mean_val = np.mean(data_array)
            std_val = np.std(data_array)
            
            # Calculate skewness using scipy
            from scipy.stats import skew
            skewness = skew(data_array)
            
            # Determine skewness type
            if abs(skewness) < 0.5:
                skew_type = "approximately symmetric"
            elif skewness > 0.5:
                skew_type = "positively skewed (right tail)"
            else:
                skew_type = "negatively skewed (left tail)"
            
            # Find corresponding peak information
            hist_peak_time = None
            hist_peak_density = None
            kde_peak_time = None
            kde_peak_density = None
            
            if histogram_peaks:
                for peak in histogram_peaks:
                    if peak['condition'] == i:
                        hist_peak_time = peak['time']
                        hist_peak_density = peak['density']
                        break
            
            if kde_peaks:
                for peak in kde_peaks:
                    if peak['condition'] == i:
                        kde_peak_time = peak['time']
                        kde_peak_density = peak['density']
                        break
            
            # Get condition range information
            cond_info = get_condition_info(i, config.conditions)
            
            stats_rows.append({
                'condition': i,
                'range_min': cond_info['z_min'],
                'range_max': cond_info['z_max'],
                'unit_type': cond_info['unit_id'],
                'condition_range': cond_info['range'],
                'q25': q25,
                'median': median,  
                'q75': q75,
                'min': min_val,
                'max': max_val,
                'mean': mean_val,
                'std': std_val,
                'skewness': skewness,
                'skew_type': skew_type,
                'count': len(timing_data),
                'hist_peak_time': hist_peak_time,
                'hist_peak_density': hist_peak_density,
                'kde_peak_time': kde_peak_time,
                'kde_peak_density': kde_peak_density
            })
            
            print(f"  • Condition {i} (Range: {cond_info['range']}, Unit: {cond_info['unit_id']}):")
            print(f"    • Q25: {q25:.1f}, Median: {median:.1f}, Q75: {q75:.1f}")
            print(f"    • Mean: {mean_val:.1f} ± {std_val:.1f}")
            print(f"    • Skewness: {skewness:.3f} ({skew_type})")
            print(f"    • Sample size: {len(timing_data)}")
            
            if hist_peak_time is not None:
                print(f"    • Peak (histogram): {hist_peak_time:.1f} years")
            if kde_peak_time is not None:
                print(f"    • Peak (KDE): {kde_peak_time:.1f} years")
    
    if stats_rows:
        # Save both table format (for generate_tikz_boxplots.py) and bullet point format
        import pandas as pd
        stats_df = pd.DataFrame(stats_rows)
        stats_df.to_csv(config.summary_stats_file, sep='\t', index=False, float_format='%.3f')
        
        # Also save a bullet-point formatted version
        bullet_file = config.output_dir / "Fig2_summary_statistics_bullets.txt"
        with open(bullet_file, 'w') as f:
            f.write("Box Plot Statistics Summary\n")
            f.write("=" * 40 + "\n\n")
            
            for stats in stats_rows:
                f.write(f"• Condition {stats['condition']} (Range: {stats['condition_range']}, Unit: {stats['unit_type']}):\n")
                f.write(f"  • Quartiles: Q25={stats['q25']:.1f}, Median={stats['median']:.1f}, Q75={stats['q75']:.1f}\n")
                f.write(f"  • Data range: Min={stats['min']:.1f}, Max={stats['max']:.1f}\n")
                f.write(f"  • Central tendency: Mean={stats['mean']:.1f} ± {stats['std']:.1f}\n")
                f.write(f"  • Distribution shape: Skewness={stats['skewness']:.3f} ({stats['skew_type']})\n")
                
                # Add peak information if available
                if stats['hist_peak_time'] is not None:
                    f.write(f"  • Peak density location (histogram): {stats['hist_peak_time']:.1f} years\n")
                if stats['kde_peak_time'] is not None:
                    f.write(f"  • Peak density location (KDE): {stats['kde_peak_time']:.1f} years\n")
                    
                f.write(f"  • Sample size: {stats['count']} observations\n\n")
        
        print(f"✓ Saved box plot statistics: {config.summary_stats_file}")
        print(f"✓ Saved bullet-point summary: {bullet_file}")
    else:
        print("⚠ No data available to calculate box plot statistics")


def generate_kde_curves(data_for_plot: List[Tuple[int, List[float]]], config: Configuration, histogram_peaks: List[dict]) -> List[dict]:
    """
    Generate kernel density estimate curves for smooth density visualization.
    
    Parameters
    ----------
    data_for_plot : list of tuples
        (condition_index, timing_data) pairs
    config : Configuration
        Configuration settings
    histogram_peaks : list of dict
        Peak information from histogram analysis
        
    Returns
    -------
    list of dict
        KDE peak information for each condition
    """
    print("\nGenerating KDE curves for smooth density visualization...")
    
    # Create x-values for smooth curves (higher resolution than histogram bins)
    all_vals = np.concatenate([np.asarray(lst) for _, lst in data_for_plot])
    x_min, x_max = all_vals.min(), min(all_vals.max(), 2000)  # Clip at 2000
    x_smooth = np.linspace(x_min, x_max, 500)  # High resolution for smooth curves
    
    kde_curves = []
    labels = []
    kde_peaks = []  # Store KDE peak information
    
    for idx, vals in data_for_plot:
        # Create KDE
        vals_array = np.array(vals)
        vals_clipped = vals_array[vals_array <= 2000]  # Only use data <= 2000
        
        if len(vals_clipped) > 1:
            # Use gaussian_kde for smooth density estimation
            kde = stats.gaussian_kde(vals_clipped)
            # Evaluate KDE on smooth x-values
            kde_values = kde(x_smooth)
            kde_curves.append(kde_values)
            
            # Find peak location in KDE
            kde_peak_idx = np.argmax(kde_values)
            kde_peak_time = x_smooth[kde_peak_idx]
            kde_peak_density = kde_values[kde_peak_idx]
            kde_peaks.append({
                'condition': idx,
                'time': kde_peak_time,
                'density': kde_peak_density,
                'smooth_index': kde_peak_idx
            })
            
            labels.append(f"kde_cond{idx}")
            print(f"  Generated KDE for Condition {idx}: {len(vals_clipped)} data points, peak at {kde_peak_time:.1f}")
        else:
            # Not enough data for KDE
            kde_curves.append(np.zeros_like(x_smooth))
            kde_peaks.append({
                'condition': idx,
                'time': None,
                'density': 0.0,
                'smooth_index': None
            })
            labels.append(f"kde_cond{idx}")
            print(f"  Warning: Insufficient data for KDE in Condition {idx}")
    
    # Save KDE curves data
    if kde_curves:
        kde_mat = np.column_stack([x_smooth] + kde_curves)
        header = "x_smooth " + " ".join(labels)
        # Save with header compatible with pgfplots (no # comment)
        with open(config.curves_data_file, 'w') as f:
            f.write(header + '\n')
            np.savetxt(f, kde_mat, fmt="%.8f")
        print(f"✓ Saved KDE curves: {config.curves_data_file} ({kde_mat.shape[0]} points)")
    
    return kde_peaks


def format_condition_range(condition_tuple: Tuple[float, float, int]) -> str:
    """
    Format condition tuple into a readable range string.
    
    Parameters
    ----------
    condition_tuple : tuple
        (z_min, z_max, unit_id) condition specification
        
    Returns
    -------
    str
        Formatted range string
    """
    z_min, z_max, unit_id = condition_tuple
    return f"{z_min:.2f} - {z_max:.2f}"


def get_condition_info(condition_idx: int, conditions: List[Tuple[float, float, int]]) -> dict:
    """
    Get detailed information about a specific condition.
    
    Parameters
    ----------
    condition_idx : int
        1-based condition index
    conditions : list of tuples
        List of (z_min, z_max, unit_id) condition specifications
        
    Returns
    -------
    dict
        Dictionary with condition details
    """
    if condition_idx <= 0 or condition_idx > len(conditions):
        return {'range': 'Unknown', 'z_min': None, 'z_max': None, 'unit_id': None}
    
    z_min, z_max, unit_id = conditions[condition_idx - 1]
    return {
        'range': f"{z_min:.2f} - {z_max:.2f}",
        'z_min': z_min,
        'z_max': z_max,
        'unit_id': unit_id
    }


def print_density_peaks(histogram_peaks: List[dict], kde_peaks: List[dict], config: Configuration) -> None:
    """
    Print density peak locations for both histogram and KDE analyses.
    
    Parameters
    ----------
    histogram_peaks : list of dict
        Peak information from histogram analysis
    kde_peaks : list of dict
        Peak information from KDE analysis
    config : Configuration
        Configuration settings with condition information
    """
    print("\nDensity Peak Locations:")
    print("=" * 50)
    
    for hist_peak, kde_peak in zip(histogram_peaks, kde_peaks):
        cond = hist_peak['condition']
        cond_info = get_condition_info(cond, config.conditions)
        
        print(f"  • Condition {cond} (Range: {cond_info['range']}, Unit: {cond_info['unit_id']}):")
        print(f"    • Histogram peak: {hist_peak['time']:.1f} years (density: {hist_peak['density']:.4f})")
        
        if kde_peak['time'] is not None:
            print(f"    • KDE peak: {kde_peak['time']:.1f} years (density: {kde_peak['density']:.4f})")
            peak_diff = abs(kde_peak['time'] - hist_peak['time'])
            print(f"    • Peak difference: {peak_diff:.1f} years")
        else:
            print(f"    • KDE peak: insufficient data")
        print()


def save_density_peaks(histogram_peaks: List[dict], kde_peaks: List[dict], config: Configuration, data_for_plot: List[Tuple[int, List[float]]]) -> None:
    """
    Save density peak information to a dedicated file.
    
    Parameters
    ----------
    histogram_peaks : list of dict
        Peak information from histogram analysis
    kde_peaks : list of dict
        Peak information from KDE analysis
    config : Configuration
        Configuration settings
    data_for_plot : list of tuples
        (condition_index, timing_data) pairs for reference
    """
    peaks_file = config.output_dir / "Fig2_density_peaks.txt"
    
    with open(peaks_file, 'w') as f:
        f.write("Density Peak Analysis Results\n")
        f.write("=" * 40 + "\n\n")
        
        # Add condition information header
        f.write("Geological Conditions:\n")
        for i, condition in enumerate(config.conditions, 1):
            z_min, z_max, unit_id = condition
            f.write(f"  Condition {i}: Elevation range {z_min:.2f} - {z_max:.2f} (unit type {unit_id})\n")
        f.write("\nUnit type 5 = Sand deposits (tsunami layers)\n\n")
        
        f.write("Peak locations where maximum densities occur for each geological condition:\n\n")
        
        # Write enhanced tabular header
        f.write("Condition\tRange\tHistogram_Peak_Time\tHistogram_Peak_Density\tKDE_Peak_Time\tKDE_Peak_Density\tPeak_Difference\n")
        
        for hist_peak, kde_peak in zip(histogram_peaks, kde_peaks):
            cond = hist_peak['condition']
            hist_time = hist_peak['time']
            hist_density = hist_peak['density']
            
            # Get condition range information
            cond_info = get_condition_info(cond, config.conditions)
            range_str = cond_info['range']
            
            if kde_peak['time'] is not None:
                kde_time = kde_peak['time']
                kde_density = kde_peak['density']
                peak_diff = abs(kde_time - hist_time)
                f.write(f"{cond}\t{range_str}\t{hist_time:.3f}\t{hist_density:.6f}\t{kde_time:.3f}\t{kde_density:.6f}\t{peak_diff:.3f}\n")
            else:
                f.write(f"{cond}\t{range_str}\t{hist_time:.3f}\t{hist_density:.6f}\tNA\tNA\tNA\n")
        
        f.write("\n\nDetailed Analysis:\n")
        f.write("-" * 20 + "\n\n")
        
        for hist_peak, kde_peak in zip(histogram_peaks, kde_peaks):
            cond = hist_peak['condition']
            cond_info = get_condition_info(cond, config.conditions)
            
            f.write(f"Condition {cond} (Range: {cond_info['range']}, Unit: {cond_info['unit_id']}):\n")
            f.write(f"  • Histogram approach:\n")
            f.write(f"    - Peak time: {hist_peak['time']:.1f} years\n")
            f.write(f"    - Peak density: {hist_peak['density']:.6f}\n")
            f.write(f"    - Bin index: {hist_peak['bin_index']}\n")
            
            if kde_peak['time'] is not None:
                f.write(f"  • KDE approach (smooth):\n")
                f.write(f"    - Peak time: {kde_peak['time']:.1f} years\n")
                f.write(f"    - Peak density: {kde_peak['density']:.6f}\n")
                f.write(f"    - Smooth index: {kde_peak['smooth_index']}\n")
                peak_diff = abs(kde_peak['time'] - hist_peak['time'])
                f.write(f"  • Peak difference: {peak_diff:.1f} years\n")
                
                if peak_diff < 10:
                    f.write("  • Agreement: Excellent (< 10 years difference)\n")
                elif peak_diff < 50:
                    f.write("  • Agreement: Good (< 50 years difference)\n")
                else:
                    f.write("  • Agreement: Poor (≥ 50 years difference)\n")
            else:
                f.write(f"  • KDE approach: Insufficient data for reliable peak detection\n")
            f.write("\n")
    
    print(f"✓ Saved density peaks analysis: {peaks_file}")


def print_data_summary(timing_lists: List[List[float]]) -> None:
    """
    Print summary statistics for the timing data.
    
    Parameters
    ----------
    timing_lists : list of lists
        Timing data for each condition
    """
    print(f"\nData Summary:")
    for i, data_list in enumerate(timing_lists, 1):
        if data_list:
            data_array = np.array(data_list)
            print(f"  Condition {i}: {len(data_list)} events, "
                  f"range: {data_array.min():.1f}-{data_array.max():.1f}, "
                  f"mean: {data_array.mean():.1f} ± {data_array.std():.1f}")
        else:
            print(f"  Condition {i}: no data")


def parse_arguments() -> argparse.Namespace:
    """
    Parse command line arguments for binning method selection.
    
    Returns
    -------
    argparse.Namespace
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(
        description="Generate overlaid density histograms for stochastic stratigraphy analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with auto binning
  python overlay_density_histogram.py --test-data
  
  # Use 4 CPU cores with custom binning
  python overlay_density_histogram.py --jobs 4 --bins 50
  
  # Batch processing (no progress bars)
  python overlay_density_histogram.py --no-progress --jobs -1
  
  # Custom bin width with single-threaded processing
  python overlay_density_histogram.py --jobs 1 --bins-width 25
        """
    )
    
    binning_group = parser.add_mutually_exclusive_group()
    binning_group.add_argument(
        '--bins', 
        default='auto',
        help='Number of bins (integer) or "auto" for automatic binning (default: auto)'
    )
    binning_group.add_argument(
        '--bins-width', 
        type=float,
        help='Fixed bin width in years (overrides --bins)'
    )
    
    parser.add_argument(
        '--test-data', 
        action='store_true',
        help='Use synthetic test data instead of real stratigraphic data'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='.',
        help='Output directory for plots and data files (default: current directory)'
    )
    
    parser.add_argument(
        '--jobs', '-j',
        type=int,
        default=-1,
        help='Number of CPU cores to use for parallel processing (default: -1 for all cores)'
    )
    
    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='Disable progress bars (useful for batch processing)'
    )
    
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip matplotlib plot generation, only generate data files'
    )
    
    return parser.parse_args()


def load_or_create_data(config: Configuration) -> List[List[float]]:
    """
    Load real data or create synthetic test data based on configuration.
    
    Parameters
    ----------
    config : Configuration
        Configuration settings
        
    Returns
    -------
    list of lists
        Timing data for analysis
    """
    if config.use_test_data:
        print("\n⚠ Using synthetic test data for demonstration...")
        return create_test_data()
    
    try:
        # Try to load real data
        timing_lists = collect_times(config)
        print(f"\n✓ Loaded real data from {config.storage_dir}")
        return timing_lists
        
    except (FileNotFoundError, RuntimeError) as e:
        print(f"\n⚠ Could not load real data: {e}")
        print("Using synthetic test data instead...")
        return create_test_data()


def main():
    """Main function to run the analysis."""
    args = parse_arguments()
    
    # Create configuration from arguments
    config = Configuration(
        use_test_data=args.test_data,
        output_dir=Path(args.output_dir),
        n_jobs=args.jobs,
        show_progress=not args.no_progress
    )
    
    # Update binning configuration based on arguments
    if args.bins_width is not None:
        config.bin_width = args.bins_width
        config.binning_method = None
    else:
        try:
            config.binning_method = int(args.bins)
            config.n_bins = config.binning_method
        except ValueError:
            config.binning_method = args.bins  # Keep as string (e.g., "auto")
    
    # Print header
    print("=" * 60)
    print("Overlaid Density Histogram Analysis")
    print("=" * 60)
    print(f"Binning: {f'width={config.bin_width}' if config.bin_width else f'method={config.binning_method}'}")
    print(f"Data source: {'synthetic test data' if config.use_test_data else 'real stratigraphic data'}")
    print(f"Output directory: {config.output_dir}")
    print(f"CPU cores: {config.n_jobs}")
    print(f"Progress bars: {'enabled' if config.show_progress else 'disabled'}")
    
    # Load or create data
    timing_lists = load_or_create_data(config)
    
    # Print summary statistics
    print_data_summary(timing_lists)
    
    # Create output directory
    config.output_dir.mkdir(exist_ok=True)
    
    # Generate plot and save data (this also generates peak information)
    success, histogram_peaks, kde_peaks = plot_and_save_data(timing_lists, config, save_plot=not args.no_plot)
    
    # Calculate and save box plot statistics with peak information
    calculate_and_save_box_plot_statistics(timing_lists, config, histogram_peaks, kde_peaks)
    
    if success:
        print(f"\n✓ Analysis complete! Check {config.output_dir} for outputs.")
    else:
        print(f"\n✗ No data to plot.")


if __name__ == "__main__":
    # Set multiprocessing start method for cross-platform compatibility
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        # Start method already set
        pass
    
    main()
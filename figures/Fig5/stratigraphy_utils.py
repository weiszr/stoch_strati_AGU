#!/usr/bin/env python3
"""
Shared Stratigraphy Utilities

Common functions for reading stratigraphy data, computing unit fractions,
and calculating Hill numbers. Used by multiple figure generation scripts.

Author: Claude Code
Date: 2025-01-24
"""

import glob
import logging
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

# =============================================================================
# CONSTANTS
# =============================================================================

# Regex pattern for parsing folder names like 'test_a001_1'
_RE_FOLDER = re.compile(r"test_([a-e])(\d{3})(?:_(\d+))?$")

# =============================================================================
# FOLDER PARSING
# =============================================================================

def parse_folder_name(folder_name: str) -> Tuple[str, int, str]:
    """
    Parse folder name to extract scenario, replicate index, and suffix.

    Parameters
    ----------
    folder_name : str
        Folder name like 'test_a001_1'

    Returns
    -------
    tuple
        (scenario, replicate_idx, suffix) e.g. ('a', 0, '_1')
    """
    match = _RE_FOLDER.fullmatch(folder_name)
    if not match:
        raise ValueError(f"Unrecognized folder name: {folder_name}")

    scenario, rep_str, suffix = match.groups()
    rep_idx = int(rep_str) - 1  # Convert to 0-indexed
    suffix_str = f"_{suffix}" if suffix else ""

    return scenario, rep_idx, suffix_str


def discover_folders(storage_dir: str, variant_suffixes: List[str],
                     run_folder: str = None) -> Dict[Tuple[str, str], List[str]]:
    """
    Discover available folders and organize by (scenario, suffix).

    Parameters
    ----------
    storage_dir : str
        Root storage directory
    variant_suffixes : list
        List of suffix patterns to look for
    run_folder : str, optional
        Run folder name (e.g., 'run_eq05_110'). If provided, searches
        {storage_dir}/{run_folder}/test_*. If None, searches {storage_dir}/test_*
        for backward compatibility.

    Returns
    -------
    dict
        Mapping from (scenario, suffix) to sorted list of folder names
    """
    # Construct search path based on run_folder
    if run_folder:
        base_path = os.path.join(storage_dir, run_folder)
    else:
        base_path = storage_dir

    folder_pattern = os.path.join(base_path, "test_*")
    all_paths = glob.glob(folder_pattern)

    # Filter for folders with the right suffixes
    folder_names = []
    for path in all_paths:
        folder_name = os.path.basename(path)
        if any(folder_name.endswith(suffix) for suffix in variant_suffixes):
            # Verify data directory exists
            data_dir = os.path.join(path, "data")
            if os.path.isdir(data_dir):
                folder_names.append(folder_name)

    # Organize by (scenario, suffix)
    folders_by_key = defaultdict(list)
    for folder_name in folder_names:
        try:
            scenario, rep_idx, suffix = parse_folder_name(folder_name)
            key = (scenario, suffix)
            folders_by_key[key].append((rep_idx, folder_name))
        except ValueError as e:
            logging.warning(f"Skipping folder {folder_name}: {e}")
            continue

    # Sort by replicate index and extract folder names
    result = {}
    for key, folder_list in folders_by_key.items():
        folder_list.sort()  # Sort by replicate index
        result[key] = [folder_name for _, folder_name in folder_list]

    return result


# =============================================================================
# DATA LOADING
# =============================================================================

def read_stratigraphy_optimized(folder_name: str,
                               storage_dir: str,
                               mc_n: int,
                               strati_n: int,
                               run_folder: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Optimized stratigraphic data loader using memory-mapped .npy files.

    Parameters
    ----------
    folder_name : str
        Folder name containing the data (e.g., 'test_a001_2')
    storage_dir : str
        Root storage directory
    mc_n : int
        Number of Monte Carlo realizations
    strati_n : int
        Number of stratigraphic cells
    run_folder : str, optional
        Run folder name (e.g., 'run_eq05_110'). If provided, path is
        {storage_dir}/{run_folder}/{folder_name}/data.

    Returns
    -------
    tuple
        (strati_x, strati_y) as memory-mapped arrays
    """
    # Construct path with optional run_folder
    if run_folder:
        data_dir = os.path.join(storage_dir, run_folder, folder_name, "data")
    else:
        data_dir = os.path.join(storage_dir, folder_name, "data")
    sx_path = os.path.join(data_dir, "strati_x.npy")
    sy_path = os.path.join(data_dir, "strati_y.npy")

    if not (os.path.exists(sx_path) and os.path.exists(sy_path)):
        raise FileNotFoundError(f"Missing data files in {data_dir}")

    # Load with memory mapping for efficiency
    sx = np.load(sx_path, mmap_mode='r')
    sy = np.load(sy_path, mmap_mode='r')

    # Validate shapes
    expected_shape = (strati_n, mc_n)
    if sx.shape != expected_shape or sy.shape != expected_shape:
        logging.warning(f"Shape mismatch in {folder_name}: "
                       f"expected {expected_shape}, got sx={sx.shape}, sy={sy.shape}")

    return sx, sy


# =============================================================================
# UNIT FRACTIONS
# =============================================================================

def compute_unit_fractions_by_elevation(
    elevations: np.ndarray,
    categories: np.ndarray,
    dz: float,
    include_tsunami: bool,
    elevation_range: Tuple[float, float]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute fraction of each unit type at each elevation.

    Parameters
    ----------
    elevations : np.ndarray
        Elevation array from strati_x (shape: (strati_n, mc_n))
    categories : np.ndarray
        Category array from strati_y (shape: (strati_n, mc_n))
    dz : float
        Elevation bin size in meters
    include_tsunami : bool
        Whether to include category 5 (tsunami sand)
    elevation_range : tuple
        (min_elevation, max_elevation) in meters

    Returns
    -------
    elevations_grid : np.ndarray
        Center elevations for each bin
    fractions : np.ndarray
        Shape (n_bins, n_categories) with fractions summing to 1.0 per row
    """
    # 1. Flatten arrays
    z_flat = elevations.ravel()
    c_flat = categories.ravel().astype(np.int32)

    # 2. Filter valid data
    valid_mask = ~np.isnan(z_flat) & ~np.isnan(c_flat) & (c_flat > 0)
    if not include_tsunami:
        valid_mask &= (c_flat != 5)  # Exclude tsunami sand

    z_valid = z_flat[valid_mask]
    c_valid = c_flat[valid_mask]

    # 3. Create elevation bins
    z_min, z_max = elevation_range
    slice_indices = np.floor((z_valid - z_min) / dz).astype(np.int32)

    # Clip to valid range
    n_slices = int(np.ceil((z_max - z_min) / dz))
    slice_indices = np.clip(slice_indices, 0, n_slices - 1)

    # 4. Build contingency table
    n_categories = 5 if include_tsunami else 4

    # Create counts array
    counts = np.zeros((n_slices, n_categories), dtype=np.float64)

    for slice_idx in range(n_slices):
        mask = slice_indices == slice_idx
        if np.any(mask):
            cats_in_slice = c_valid[mask]
            for cat_idx in range(1, n_categories + 1):
                counts[slice_idx, cat_idx - 1] = np.sum(cats_in_slice == cat_idx)

    # 5. Normalize to fractions
    slice_totals = counts.sum(axis=1, keepdims=True)
    fractions = np.zeros_like(counts, dtype=np.float64)
    nonzero_mask = slice_totals[:, 0] > 0
    fractions[nonzero_mask] = counts[nonzero_mask] / slice_totals[nonzero_mask]

    # 6. Elevation centers
    elevations_grid = z_min + (np.arange(n_slices) + 0.5) * dz

    return elevations_grid, fractions


# =============================================================================
# HILL NUMBERS
# =============================================================================

def hill_numbers_profile_vectorized(elevations: np.ndarray,
                                  categories: np.ndarray,
                                  dz: float = 0.1,
                                  min_cells: int = 100,
                                  include_tsunami: bool = False,
                                  tsunami_code: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized Hill number profile computation.

    Categories: 1=Soil, 2=Upper Marsh, 3=Marsh, 4=Mud, 5=Sand/Tsunami

    When include_tsunami=False: Only categories 1-4 are analyzed (N0 max = 4)
    When include_tsunami=True: Categories 1-5 are analyzed (N0 max = 5)

    Parameters
    ----------
    elevations : np.ndarray
        Elevation data (n_rows, n_cols)
    categories : np.ndarray
        Category data (n_rows, n_cols)
    dz : float
        Vertical slice thickness
    min_cells : int
        Minimum cells per slice to continue processing
    include_tsunami : bool
        Whether to include tsunami deposits
    tsunami_code : int
        Category code for tsunami deposits

    Returns
    -------
    tuple
        (N0, N1, N2, center_elevations)
    """
    # Flatten and filter data
    z_flat = elevations.ravel()
    c_flat = categories.ravel().astype(np.int32)

    # Create mask for valid data
    valid_mask = ~np.isnan(z_flat) & ~np.isnan(c_flat)

    # Handle tsunami deposits based on include_tsunami parameter
    if not include_tsunami:
        # Exclude sand/tsunami deposits (Category 5)
        valid_mask &= (c_flat != tsunami_code)
    # If include_tsunami=True, category 5 is included in the analysis

    z_valid = z_flat[valid_mask]
    c_valid = c_flat[valid_mask]

    if len(z_valid) == 0:
        # Return empty arrays if no valid data
        empty = np.array([], dtype=np.float32)
        return empty, empty, empty, empty

    # Normalize elevations to start from 0
    z_min = z_valid.min()
    z_norm = z_valid - z_min

    # Compute slice indices
    slice_indices = np.floor_divide(z_norm, dz).astype(np.int32)
    n_slices = slice_indices.max() + 1
    center_elevations = (np.arange(n_slices) + 0.5) * dz

    # Build contingency table: slice × category
    # Determine number of categories: 1-4 (no tsunami) or 1-5 (with tsunami)
    n_categories = 5 if include_tsunami else 4
    # Shift categories to 0-indexed
    flat_indices = slice_indices * n_categories + (c_valid - 1)
    counts = np.bincount(flat_indices, minlength=n_slices * n_categories).reshape(n_slices, n_categories)

    # Calculate total cells per slice
    slice_totals = counts.sum(axis=1)

    # Find first slice with insufficient cells
    sparse_slices = np.where(slice_totals < min_cells)[0]
    if len(sparse_slices) > 0:
        stop_idx = sparse_slices[0]
        counts = counts[:stop_idx]
        slice_totals = slice_totals[:stop_idx]
        center_elevations = center_elevations[:stop_idx]
        n_slices = stop_idx

    if n_slices == 0:
        empty = np.array([], dtype=np.float32)
        return empty, empty, empty, empty

    # Convert to float for calculations
    counts = counts.astype(np.float32)
    slice_totals = slice_totals.astype(np.float32)

    # Calculate Hill numbers

    # N0: Richness (number of non-zero categories per slice)
    N0 = (counts > 0).sum(axis=1).astype(np.float32)

    # Calculate probabilities for N1 and N2
    probabilities = np.zeros_like(counts)
    valid_slices = slice_totals > 0
    probabilities[valid_slices] = (counts[valid_slices].T / slice_totals[valid_slices]).T

    # N1: Exponential Shannon diversity
    shannon_entropy = np.zeros(n_slices, dtype=np.float32)
    for i in range(n_slices):
        p_i = probabilities[i]
        positive_probs = p_i[p_i > 1e-15]  # Avoid log(0)
        if len(positive_probs) > 0:
            shannon_entropy[i] = -(positive_probs * np.log(positive_probs)).sum()

    N1 = np.exp(shannon_entropy)

    # N2: Inverse Simpson diversity
    simpson_sum = (probabilities ** 2).sum(axis=1)
    N2 = np.zeros(n_slices, dtype=np.float32)
    valid_simpson = simpson_sum > 0
    N2[valid_simpson] = 1.0 / simpson_sum[valid_simpson]

    return N0, N1, N2, center_elevations


def aggregate_hill_numbers_to_envelope(
    N0_list: List[np.ndarray],
    N1_list: List[np.ndarray],
    N2_list: List[np.ndarray],
    z_list: List[np.ndarray],
    elevation_range: Tuple[float, float] = (0.0, 7.7),
    dz: float = 0.05,
    n_reps: Optional[int] = None
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Aggregate Hill numbers data for envelope plotting.

    Interpolates all realizations to a common elevation grid, then computes
    mean and standard deviation for each metric.

    Parameters
    ----------
    N0_list : list of np.ndarray
        List of N0 arrays (one per realization)
    N1_list : list of np.ndarray
        List of N1 arrays (one per realization)
    N2_list : list of np.ndarray
        List of N2 arrays (one per realization)
    z_list : list of np.ndarray
        List of elevation arrays (one per realization)
    elevation_range : tuple
        (min_elevation, max_elevation) in meters
    dz : float
        Elevation bin size for common grid
    n_reps : int, optional
        Maximum number of realizations to use (None = use all)

    Returns
    -------
    common_z : np.ndarray
        Common elevation grid
    stats : dict
        Dictionary containing 'mean_N0', 'std_N0', 'mean_N1', 'std_N1', 'mean_N2', 'std_N2'
    """
    # Create common elevation grid
    z_min, z_max = elevation_range
    common_z = np.arange(z_min, z_max, dz)
    n_bins = len(common_z)

    # Determine actual number of realizations to process
    actual_reps = len(N0_list)
    if n_reps is not None:
        actual_reps = min(n_reps, actual_reps)

    # Storage for interpolated data
    all_N0 = []
    all_N1 = []
    all_N2 = []

    # Interpolate each realization to common grid
    for i in range(actual_reps):
        if (N0_list[i] is not None and N1_list[i] is not None and
            N2_list[i] is not None and z_list[i] is not None):

            # Check for valid data
            if len(N0_list[i]) == 0 or len(z_list[i]) == 0:
                continue

            # Interpolate each metric to common grid
            N0_interp = np.interp(common_z, z_list[i], N0_list[i], left=np.nan, right=np.nan)
            N1_interp = np.interp(common_z, z_list[i], N1_list[i], left=np.nan, right=np.nan)
            N2_interp = np.interp(common_z, z_list[i], N2_list[i], left=np.nan, right=np.nan)

            all_N0.append(N0_interp)
            all_N1.append(N1_interp)
            all_N2.append(N2_interp)

    if len(all_N0) == 0:
        # No valid data - return empty stats
        logging.warning("No valid data for envelope aggregation")
        empty_array = np.full(n_bins, np.nan)
        return common_z, {
            'mean_N0': empty_array,
            'std_N0': empty_array,
            'mean_N1': empty_array,
            'std_N1': empty_array,
            'mean_N2': empty_array,
            'std_N2': empty_array,
            'n_realizations': 0
        }

    # Convert to arrays: shape (n_realizations, n_bins)
    all_N0 = np.array(all_N0)
    all_N1 = np.array(all_N1)
    all_N2 = np.array(all_N2)

    # Compute statistics along realization axis (axis=0)
    # Use nanmean, nanstd, nanmin, nanmax to handle NaN values
    # Suppress warnings for all-NaN slices (expected at elevations with no data)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stats = {
            'mean_N0': np.nanmean(all_N0, axis=0),
            'std_N0': np.nanstd(all_N0, axis=0),
            'min_N0': np.nanmin(all_N0, axis=0),
            'max_N0': np.nanmax(all_N0, axis=0),
            'mean_N1': np.nanmean(all_N1, axis=0),
            'std_N1': np.nanstd(all_N1, axis=0),
            'min_N1': np.nanmin(all_N1, axis=0),
            'max_N1': np.nanmax(all_N1, axis=0),
            'mean_N2': np.nanmean(all_N2, axis=0),
            'std_N2': np.nanstd(all_N2, axis=0),
            'min_N2': np.nanmin(all_N2, axis=0),
            'max_N2': np.nanmax(all_N2, axis=0),
            'n_realizations': len(all_N0)
        }

    logging.info(f"Aggregated {len(all_N0)} realizations to envelope (elevation range: {z_min:.1f}-{z_max:.1f}m, dz={dz}m)")

    return common_z, stats

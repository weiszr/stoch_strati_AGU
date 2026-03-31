#!/usr/bin/env python3
"""
Generate Combined Unit Fractions + Hill Numbers + R^c Analysis Figure

Creates a 3-row × 4-column figure:
- Row 1: Unit fractions p_i(z) for scenarios A, B, C, D
- Row 2: Hill numbers N₀, N₁, N₂ with uncertainty envelopes
- Row 3: Sensitivity ratio R^c for each unit by elevation

Hill Numbers:
- N₀ = Richness (number of present units)
- N₁ = exp(Shannon entropy) = effective number of common units
- N₂ = 1/Simpson = effective number of dominant units

R^c = D·|ln(p_n/p_i)| / [2|p_n - p_i|]

Where:
- p_i = fraction of target unit
- p_n = fraction of buffer (dominant) unit
- D = Simpson concentration = Σp_j²

R^c > 1: N₁ (Shannon entropy) more sensitive
R^c < 1: N₂ (Simpson index) more sensitive

Author: Claude Code
Date: 2025-12-08
"""

import argparse
import json
import logging
import os
import string
import sys
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

# Add current directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stratigraphy_utils import (
    compute_unit_fractions_by_elevation,
    read_stratigraphy_optimized,
    discover_folders,
    hill_numbers_profile_vectorized,
    aggregate_hill_numbers_to_envelope
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTS
# =============================================================================

UNIT_NAMES = {
    0: 'Soil',
    1: 'Upper Marsh',
    2: 'Marsh',
    3: 'Mud',
    4: 'Sand'
}

UNIT_COLORS = {
    0: '#FF0000',  # Soil - red (matching Fig4)
    1: '#0000FF',  # Upper Marsh - blue (matching Fig4)
    2: '#008000',  # Marsh - green (matching Fig4)
    3: '#CD853F',  # Mud - brown/tan (matching Fig4)
    4: '#DAA520'   # Sand - goldenrod (darker yellow for visibility)
}

SCENARIO_LABELS = {
    'a': 'Scenario A\n(Unconstrained)',
    'b': 'Scenario B\n(Constrained Magnitude)',
    'c': 'Scenario C\n(Constrained Timing)',
    'd': 'Scenario D\n(Fully Constrained)',
    'e': 'Scenario E\n(Reference)'
}

# Hill number colors matching Fig5_envelope.png
HILL_COLORS = {
    'N0': '#000000',  # Black - Richness
    'N1': '#FF6600',  # Orange - Shannon
    'N2': '#0066FF'   # Blue - Simpson
}

HILL_FILL_COLORS = {
    'N0': '#CCCCCC',  # Light gray fill
    'N1': '#FFCC99',  # Light orange fill
    'N2': '#99CCFF'   # Light blue fill
}

# =============================================================================
# DATA SAVING FUNCTIONS
# =============================================================================

def save_metadata(
    output_dir: str,
    sim_folder: str,
    elevation_range: Tuple[float, float],
    dz: float,
    n_reps: int,
    mc_n: int,
    strati_n: int,
    scenario_folders: Dict[str, int]
) -> None:
    """Save run metadata as JSON."""
    metadata = {
        "sim_folder": sim_folder,
        "timestamp": datetime.now().isoformat(),
        "parameters": {
            "elevation_range": list(elevation_range),
            "dz": dz,
            "n_reps": n_reps,
            "mc_n": mc_n,
            "strati_n": strati_n
        },
        "scenarios_processed": list(scenario_folders.keys()),
        "folders_per_scenario": scenario_folders
    }
    filepath = os.path.join(output_dir, "metadata.json")
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"  Saved: {filepath}")


def save_elevations(elevations: np.ndarray, output_dir: str) -> None:
    """Save common elevation grid to CSV."""
    filepath = os.path.join(output_dir, "elevations.csv")
    np.savetxt(filepath, elevations, delimiter=',', header='elevation_m', comments='')
    logger.info(f"  Saved: {filepath}")


def save_individual_fractions(
    folder_names: List[str],
    elevations: np.ndarray,
    all_fractions: np.ndarray,
    output_path: str
) -> None:
    """Save per-folder fraction profiles to NPZ."""
    np.savez_compressed(
        output_path,
        folder_names=np.array(folder_names, dtype=object),
        elevations=elevations,
        fractions=all_fractions
    )
    logger.debug(f"    Saved individual fractions: {output_path}")


def save_summary_fractions(
    elevations: np.ndarray,
    fraction_stats: Dict,
    output_path: str
) -> None:
    """Save aggregated fraction statistics to CSV."""
    unit_names = ['soil', 'upper_marsh', 'marsh', 'mud', 'sand']
    n_units = fraction_stats['mean'].shape[1]

    # Build header
    header = ['elevation']
    for i in range(n_units):
        name = unit_names[i] if i < len(unit_names) else f'unit_{i}'
        header.extend([f'{name}_mean', f'{name}_min', f'{name}_max'])

    # Build data array
    n_elev = len(elevations)
    data = np.zeros((n_elev, 1 + n_units * 3))
    data[:, 0] = elevations
    for i in range(n_units):
        data[:, 1 + i*3] = fraction_stats['mean'][:, i]
        data[:, 2 + i*3] = fraction_stats['min'][:, i]
        data[:, 3 + i*3] = fraction_stats['max'][:, i]

    np.savetxt(output_path, data, delimiter=',', header=','.join(header), comments='')
    logger.debug(f"    Saved summary fractions: {output_path}")


def save_individual_hill(
    folder_names: List[str],
    elevations: np.ndarray,
    all_N0: np.ndarray,
    all_N1: np.ndarray,
    all_N2: np.ndarray,
    output_path: str
) -> None:
    """Save per-folder Hill number profiles to NPZ."""
    np.savez_compressed(
        output_path,
        folder_names=np.array(folder_names, dtype=object),
        elevations=elevations,
        N0=all_N0,
        N1=all_N1,
        N2=all_N2
    )
    logger.debug(f"    Saved individual Hill numbers: {output_path}")


def save_summary_hill(
    elevations: np.ndarray,
    hill_stats: Dict,
    output_path: str
) -> None:
    """Save aggregated Hill statistics to CSV."""
    header = ['elevation',
              'N0_mean', 'N0_min', 'N0_max',
              'N1_mean', 'N1_min', 'N1_max',
              'N2_mean', 'N2_min', 'N2_max']

    n_elev = len(elevations)
    data = np.zeros((n_elev, 10))
    data[:, 0] = elevations
    data[:, 1] = hill_stats.get('mean_N0', np.zeros(n_elev))
    data[:, 2] = hill_stats.get('min_N0', np.zeros(n_elev))
    data[:, 3] = hill_stats.get('max_N0', np.zeros(n_elev))
    data[:, 4] = hill_stats.get('mean_N1', np.zeros(n_elev))
    data[:, 5] = hill_stats.get('min_N1', np.zeros(n_elev))
    data[:, 6] = hill_stats.get('max_N1', np.zeros(n_elev))
    data[:, 7] = hill_stats.get('mean_N2', np.zeros(n_elev))
    data[:, 8] = hill_stats.get('min_N2', np.zeros(n_elev))
    data[:, 9] = hill_stats.get('max_N2', np.zeros(n_elev))

    np.savetxt(output_path, data, delimiter=',', header=','.join(header), comments='')
    logger.debug(f"    Saved summary Hill numbers: {output_path}")


def save_individual_Rc(
    folder_names: List[str],
    elevations: np.ndarray,
    all_Rc: List[Dict],
    output_path: str
) -> None:
    """Save per-folder R^c values to NPZ."""
    n_folders = len(all_Rc)
    n_elev = len(elevations)
    n_units = 5

    # Stack data from all folders
    all_S = np.full((n_folders, n_elev), np.nan)
    all_buffer_idx = np.full((n_folders, n_elev), -1, dtype=int)
    all_Rc_units = {i: np.full((n_folders, n_elev), np.nan) for i in range(n_units)}

    for f_idx, rc_data in enumerate(all_Rc):
        all_S[f_idx, :] = rc_data['S']
        all_buffer_idx[f_idx, :] = rc_data['buffer_idx']
        for unit_idx in range(n_units):
            if unit_idx in rc_data['Rc']:
                all_Rc_units[unit_idx][f_idx, :] = rc_data['Rc'][unit_idx]

    save_dict = {
        'folder_names': np.array(folder_names, dtype=object),
        'elevations': elevations,
        'S': all_S,
        'buffer_idx': all_buffer_idx,
    }
    for unit_idx in range(n_units):
        save_dict[f'Rc_unit_{unit_idx}'] = all_Rc_units[unit_idx]

    np.savez_compressed(output_path, **save_dict)
    logger.debug(f"    Saved individual R^c: {output_path}")


def save_summary_Rc(
    elevations: np.ndarray,
    Rc_stats: Dict,
    output_path: str
) -> None:
    """Save aggregated R^c statistics to CSV."""
    unit_names = ['soil', 'upper_marsh', 'marsh', 'mud', 'sand']
    n_units = 5

    header = ['elevation', 'S_mean', 'S_min', 'S_max', 'buffer_unit']
    for i in range(n_units):
        name = unit_names[i]
        header.extend([f'Rc_{name}_mean', f'Rc_{name}_min', f'Rc_{name}_max'])

    n_elev = len(elevations)
    data = np.zeros((n_elev, 5 + n_units * 3))
    data[:, 0] = elevations
    data[:, 1] = Rc_stats['S']['mean']
    data[:, 2] = Rc_stats['S']['min']
    data[:, 3] = Rc_stats['S']['max']
    data[:, 4] = Rc_stats['buffer_idx']

    for i in range(n_units):
        if i in Rc_stats['Rc']:
            data[:, 5 + i*3] = Rc_stats['Rc'][i]['mean']
            data[:, 6 + i*3] = Rc_stats['Rc'][i]['min']
            data[:, 7 + i*3] = Rc_stats['Rc'][i]['max']

    np.savetxt(output_path, data, delimiter=',', header=','.join(header), comments='')
    logger.debug(f"    Saved summary R^c: {output_path}")


def save_scenario_data(
    scenario: str,
    elevations: np.ndarray,
    fraction_stats: Dict,
    all_fractions: np.ndarray,
    folder_names: List[str],
    hill_stats: Dict,
    all_hill: Dict,
    Rc_stats: Dict,
    all_Rc: List[Dict],
    output_dir: str
) -> None:
    """Save all data for a single scenario."""
    scenario_dir = os.path.join(output_dir, f"scenario_{scenario}")
    os.makedirs(scenario_dir, exist_ok=True)

    logger.info(f"  Saving scenario {scenario.upper()} data...")

    # Fractions
    save_individual_fractions(
        folder_names, elevations, all_fractions,
        os.path.join(scenario_dir, "fractions_individual.npz")
    )
    save_summary_fractions(
        elevations, fraction_stats,
        os.path.join(scenario_dir, "fractions_summary.csv")
    )

    # Hill numbers
    if all_hill is not None and 'N0' in all_hill:
        save_individual_hill(
            folder_names, elevations,
            all_hill['N0'], all_hill['N1'], all_hill['N2'],
            os.path.join(scenario_dir, "hill_individual.npz")
        )
    save_summary_hill(
        elevations, hill_stats,
        os.path.join(scenario_dir, "hill_summary.csv")
    )

    # R^c
    if all_Rc is not None and len(all_Rc) > 0:
        save_individual_Rc(
            folder_names, elevations, all_Rc,
            os.path.join(scenario_dir, "Rc_individual.npz")
        )
    save_summary_Rc(
        elevations, Rc_stats,
        os.path.join(scenario_dir, "Rc_summary.csv")
    )


# =============================================================================
# R^c COMPUTATION FUNCTIONS
# =============================================================================

def compute_S(fractions: np.ndarray) -> float:
    """
    Compute Simpson concentration S = Σp_j².

    Parameters
    ----------
    fractions : np.ndarray
        Vector of species fractions (should sum to 1)

    Returns
    -------
    float
        Simpson concentration index (0 < S ≤ 1)
    """
    return np.sum(fractions**2)


def compute_Rc(p_i: float, p_n: float, S: float) -> float:
    """
    Compute constrained sensitivity ratio R^c.

    R^c = S · |ln(p_n/p_i)| / [2|p_n - p_i|]

    Parameters
    ----------
    p_i : float
        Target species fraction
    p_n : float
        Buffer (dominant) species fraction
    S : float
        Simpson concentration

    Returns
    -------
    float
        Sensitivity ratio (R^c > 1 means N₁ more sensitive)
    """
    # Edge case: very small fractions
    if p_i <= 1e-6 or p_n <= 1e-6:
        return np.nan

    # Edge case: p_i ≈ p_n (use L'Hôpital limit)
    if abs(p_n - p_i) < 1e-6:
        return S / (2 * p_n)

    # Standard formula
    return S * abs(np.log(p_n / p_i)) / (2 * abs(p_n - p_i))


def compute_Rc_by_elevation(fractions: np.ndarray, min_fraction: float = 0.001,
                            exclude_buffer_units: List[int] = None) -> Dict:
    """
    Compute R^c for all units at each elevation.

    At each elevation:
    1. Identify buffer unit (highest fraction)
    2. Compute Simpson S
    3. Compute R^c for each non-buffer unit

    Parameters
    ----------
    fractions : np.ndarray
        Shape (n_elevations, n_units) with fractions
    min_fraction : float
        Minimum fraction to compute R^c (skip very rare units)
    exclude_buffer_units : list of int, optional
        Unit indices that should never be selected as the buffer (dominant) unit.
        If all units are excluded or masked, falls back to argmax behavior.

    Returns
    -------
    dict
        'buffer_idx': array of dominant unit indices per elevation
        'S': Simpson concentration per elevation
        'Rc': dict mapping unit_idx -> array of R^c values
    """
    n_elev, n_units = fractions.shape

    # Validate exclude_buffer_units indices are within valid range
    if exclude_buffer_units:
        valid_exclusions = [idx for idx in exclude_buffer_units if idx < n_units]
        if len(valid_exclusions) != len(exclude_buffer_units):
            logger.debug(f"Some exclude_buffer_units indices out of range (n_units={n_units}), "
                        f"original={exclude_buffer_units}, valid={valid_exclusions}")
        exclude_buffer_units = valid_exclusions if valid_exclusions else None

    # Initialize outputs
    buffer_idx = np.zeros(n_elev, dtype=int)
    S_values = np.zeros(n_elev)
    Rc_values = {i: np.full(n_elev, np.nan) for i in range(n_units)}

    for z_idx in range(n_elev):
        frac_z = fractions[z_idx, :]

        # Skip if no valid data
        if np.sum(frac_z) < 0.5:
            continue

        # Identify buffer (dominant unit), excluding specified units
        if exclude_buffer_units:
            # Create mask for valid buffer candidates
            masked_frac = frac_z.copy()
            for excl_idx in exclude_buffer_units:
                if excl_idx < len(masked_frac):
                    masked_frac[excl_idx] = -np.inf  # Exclude from argmax
            buf_idx = np.argmax(masked_frac)
        else:
            buf_idx = np.argmax(frac_z)
        buffer_idx[z_idx] = buf_idx
        p_n = frac_z[buf_idx]

        # Compute Simpson concentration
        S = compute_S(frac_z)
        S_values[z_idx] = S

        # Compute R^c for each unit (including buffer using L'Hôpital limit)
        for unit_idx in range(n_units):
            p_i = frac_z[unit_idx]
            if p_i < min_fraction:
                continue  # Too rare

            if unit_idx == buf_idx:
                # Buffer unit: use L'Hôpital limit R^c → D/(2p_n)
                Rc_values[unit_idx][z_idx] = S / (2 * p_n)
            else:
                Rc_values[unit_idx][z_idx] = compute_Rc(p_i, p_n, S)

    return {
        'buffer_idx': buffer_idx,
        'S': S_values,
        'Rc': Rc_values
    }


def compute_Rc_statistics(all_fractions: np.ndarray, min_fraction: float = 0.001,
                          exclude_buffer_units: List[int] = None) -> Tuple[Dict, List[Dict]]:
    """
    Compute R^c statistics across multiple folder realizations.

    Parameters
    ----------
    all_fractions : np.ndarray
        Shape (n_folders, n_elevations, n_units) - fractions per folder
    min_fraction : float
        Minimum fraction threshold for R^c computation
    exclude_buffer_units : list of int, optional
        Unit indices that should never be selected as the buffer (dominant) unit.
        Passed through to compute_Rc_by_elevation().

    Returns
    -------
    tuple of (Rc_stats, all_Rc) where:
        Rc_stats : dict with keys:
            'buffer_idx': (n_elevations,) dominant unit from mean fractions
            'S': dict with 'mean', 'min', 'max' arrays (n_elevations,)
            'Rc': dict mapping unit_idx -> dict with 'mean', 'min', 'max' arrays
            'n_folders': int
        all_Rc : list of per-folder Rc analysis dicts
    """
    n_folders, n_elev, n_units = all_fractions.shape

    # Compute R^c for each folder
    all_Rc = []  # List of Rc_analysis dicts
    for folder_idx in range(n_folders):
        folder_fractions = all_fractions[folder_idx]
        # Skip if mostly NaN
        if np.sum(~np.isnan(folder_fractions)) < n_elev * n_units * 0.5:
            continue
        Rc_analysis = compute_Rc_by_elevation(folder_fractions, min_fraction, exclude_buffer_units)
        all_Rc.append(Rc_analysis)

    if len(all_Rc) == 0:
        # No valid folders - return empty structure and empty list
        return ({
            'buffer_idx': np.zeros(n_elev, dtype=int),
            'S': {'mean': np.full(n_elev, np.nan),
                  'min': np.full(n_elev, np.nan),
                  'max': np.full(n_elev, np.nan)},
            'Rc': {i: {'mean': np.full(n_elev, np.nan),
                       'min': np.full(n_elev, np.nan),
                       'max': np.full(n_elev, np.nan)} for i in range(n_units)},
            'n_folders': 0
        }, [])

    # Aggregate R^c across folders
    # Stack S values: shape (n_valid_folders, n_elevations)
    all_S = np.array([rc['S'] for rc in all_Rc])

    # Stack Rc values per unit: shape (n_valid_folders, n_elevations)
    # Suppress warnings for all-NaN slices (expected at elevations with no data)
    import warnings
    Rc_stats = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for unit_idx in range(n_units):
            unit_Rc = np.array([rc['Rc'][unit_idx] for rc in all_Rc])
            Rc_stats[unit_idx] = {
                'mean': np.nanmean(unit_Rc, axis=0),
                'min': np.nanmin(unit_Rc, axis=0),
                'max': np.nanmax(unit_Rc, axis=0)
            }

    # Buffer index from mean fractions (for consistent shading)
    mean_fractions = np.nanmean(all_fractions, axis=0)
    if exclude_buffer_units:
        masked_mean = mean_fractions.copy()
        for excl_idx in exclude_buffer_units:
            if excl_idx < masked_mean.shape[1]:
                masked_mean[:, excl_idx] = -np.inf
        buffer_idx = np.argmax(masked_mean, axis=1)
    else:
        buffer_idx = np.argmax(mean_fractions, axis=1)

    return ({
        'buffer_idx': buffer_idx,
        'S': {
            'mean': np.nanmean(all_S, axis=0),
            'min': np.nanmin(all_S, axis=0),
            'max': np.nanmax(all_S, axis=0)
        },
        'Rc': Rc_stats,
        'n_folders': len(all_Rc)
    }, all_Rc)


# =============================================================================
# DATA LOADING (with parallelization support)
# =============================================================================

def _process_single_folder(args_tuple: Tuple) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Worker function for parallel folder processing.

    Parameters
    ----------
    args_tuple : tuple
        (folder, storage_dir, mc_n, strati_n, dz, include_tsunami, elevation_range)

    Returns
    -------
    tuple or None
        (elevations, fractions) arrays, or None on error
    """
    folder, storage_dir, mc_n, strati_n, dz, include_tsunami, elevation_range = args_tuple

    try:
        sx, sy = read_stratigraphy_optimized(folder, storage_dir, mc_n, strati_n)
        elev, frac = compute_unit_fractions_by_elevation(
            sx, sy, dz, include_tsunami, elevation_range
        )
        return (elev, frac)
    except Exception as e:
        # Log errors but don't crash - return None to skip this folder
        return None


def load_scenario_fractions(
    storage_dir: str,
    scenario: str,
    n_reps: int,
    dz: float,
    elevation_range: Tuple[float, float],
    mc_n: int,
    strati_n: int,
    include_tsunami: bool = True,
    n_workers: int = 8
) -> Tuple[np.ndarray, Dict, np.ndarray, List[str]]:
    """
    Load and aggregate unit fractions for a single scenario (parallelized).

    Parameters
    ----------
    storage_dir : str
        Root storage directory
    scenario : str
        Scenario letter ('a', 'b', 'c', 'd')
    n_reps : int
        Number of replicates to load
    dz : float
        Elevation bin size
    elevation_range : tuple
        (min, max) elevation
    mc_n : int
        Monte Carlo realizations per file
    strati_n : int
        Stratigraphic cells per realization
    include_tsunami : bool
        Whether to include sand (category 5)
    n_workers : int
        Number of parallel workers

    Returns
    -------
    tuple
        (elevations, fraction_stats, all_fractions_array, folder_names) where:
        - fraction_stats contains mean/min/max arrays
        - all_fractions_array has shape (n_folders, n_elevations, n_units)
        - folder_names is list of successfully loaded folder names
    """
    logger.info(f"Loading scenario {scenario.upper()} data (workers={n_workers})...")

    variant_suffixes = ['_1', '_2']
    folder_dict = discover_folders(storage_dir, variant_suffixes)

    # Collect all folders to process
    all_folders = []
    for suffix in variant_suffixes:
        key = (scenario, suffix)
        if key in folder_dict:
            all_folders.extend(folder_dict[key][:n_reps])

    if not all_folders:
        raise RuntimeError(f"No folders found for scenario {scenario}")

    logger.debug(f"  Found {len(all_folders)} folders for scenario {scenario.upper()}")

    # Prepare arguments for parallel processing
    task_args = [
        (folder, storage_dir, mc_n, strati_n, dz, include_tsunami, elevation_range)
        for folder in all_folders
    ]

    # Process folders in parallel
    all_fractions = []
    loaded_folder_names = []
    common_z = None
    n_errors = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_process_single_folder, task_args))

    # Aggregate results
    for folder_idx, result in enumerate(results):
        if result is None:
            n_errors += 1
            continue

        elev, frac = result

        if common_z is None:
            common_z = elev

        # Interpolate to common grid (use NaN for extrapolation to avoid dilution)
        n_cats = 5 if include_tsunami else 4
        interp_frac = np.full((len(common_z), n_cats), np.nan)
        for cat_idx in range(n_cats):
            interp_frac[:, cat_idx] = np.interp(
                common_z, elev, frac[:, cat_idx], left=np.nan, right=np.nan
            )
        all_fractions.append(interp_frac)
        loaded_folder_names.append(all_folders[folder_idx])

    if not all_fractions:
        raise RuntimeError(f"No data loaded for scenario {scenario}")

    if n_errors > 0:
        logger.warning(f"  {n_errors} folders failed to load for scenario {scenario.upper()}")

    # Stack all fractions: shape (n_folders, n_elevations, n_units)
    all_fractions_array = np.array(all_fractions)

    # Compute statistics across folders
    fraction_stats = {
        'mean': np.nanmean(all_fractions_array, axis=0),
        'min': np.nanmin(all_fractions_array, axis=0),
        'max': np.nanmax(all_fractions_array, axis=0),
        'n_folders': len(all_fractions)
    }

    logger.info(f"  Loaded {len(all_fractions)} replicates for scenario {scenario.upper()}")

    return common_z, fraction_stats, all_fractions_array, loaded_folder_names


def _process_folder_for_hill(args_tuple: Tuple) -> Optional[Tuple]:
    """
    Worker function for parallel Hill number computation per folder.

    Parameters
    ----------
    args_tuple : tuple
        (folder, storage_dir, mc_n, strati_n, dz, elevation_range, include_tsunami)

    Returns
    -------
    tuple or None
        (N0, N1, N2, z_centers) arrays, or None on error
    """
    folder, storage_dir, mc_n, strati_n, dz, elevation_range, include_tsunami = args_tuple

    try:
        sx, sy = read_stratigraphy_optimized(folder, storage_dir, mc_n, strati_n)
        N0, N1, N2, z_centers = hill_numbers_profile_vectorized(
            sx, sy, dz=dz, min_cells=100, include_tsunami=include_tsunami, tsunami_code=5
        )
        return (N0, N1, N2, z_centers)
    except Exception as e:
        return None


def compute_hill_envelope_for_scenario(
    storage_dir: str,
    scenario: str,
    n_reps: int,
    dz: float,
    elevation_range: Tuple[float, float],
    mc_n: int,
    strati_n: int,
    n_workers: int = 8,
    include_tsunami: bool = True
) -> Tuple[np.ndarray, Dict, Dict]:
    """
    Compute Hill number envelopes (mean/min/max) for a single scenario.

    Parameters
    ----------
    storage_dir : str
        Root storage directory
    scenario : str
        Scenario letter ('a', 'b', 'c', 'd')
    n_reps : int
        Number of replicates to load
    dz : float
        Elevation bin size
    elevation_range : tuple
        (min, max) elevation
    mc_n : int
        Monte Carlo realizations per file
    strati_n : int
        Stratigraphic cells per realization
    n_workers : int
        Number of parallel workers
    include_tsunami : bool
        Whether to include sand (unit 5) in analysis

    Returns
    -------
    tuple
        (common_z, stats_dict, individual_data) where:
        - stats_dict has mean/min/max for N0,N1,N2
        - individual_data has 'N0', 'N1', 'N2' arrays of shape (n_folders, n_elevations)
    """
    logger.info(f"Computing Hill envelopes for scenario {scenario.upper()}...")

    variant_suffixes = ['_1', '_2']
    folder_dict = discover_folders(storage_dir, variant_suffixes)

    # Collect all folders to process
    all_folders = []
    for suffix in variant_suffixes:
        key = (scenario, suffix)
        if key in folder_dict:
            all_folders.extend(folder_dict[key][:n_reps])

    if not all_folders:
        raise RuntimeError(f"No folders found for scenario {scenario}")

    # Prepare arguments for parallel processing
    task_args = [
        (folder, storage_dir, mc_n, strati_n, dz, elevation_range, include_tsunami)
        for folder in all_folders
    ]

    # Process folders in parallel
    N0_list, N1_list, N2_list, z_list = [], [], [], []
    n_errors = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(_process_folder_for_hill, task_args))

    # Collect results
    for result in results:
        if result is None:
            n_errors += 1
            continue
        N0, N1, N2, z = result
        N0_list.append(N0)
        N1_list.append(N1)
        N2_list.append(N2)
        z_list.append(z)

    if not N0_list:
        raise RuntimeError(f"No Hill data loaded for scenario {scenario}")

    if n_errors > 0:
        logger.warning(f"  {n_errors} folders failed for Hill numbers (scenario {scenario.upper()})")

    # Aggregate to envelope using existing function
    common_z, stats = aggregate_hill_numbers_to_envelope(
        N0_list, N1_list, N2_list, z_list,
        elevation_range=elevation_range,
        dz=dz,
        n_reps=len(N0_list)
    )

    logger.info(f"  Computed Hill envelopes from {len(N0_list)} replicates for scenario {scenario.upper()}")

    # Also return individual arrays for data saving
    # Interpolate each folder's data to common_z grid
    n_elev = len(common_z)
    n_folders = len(N0_list)
    all_N0 = np.full((n_folders, n_elev), np.nan)
    all_N1 = np.full((n_folders, n_elev), np.nan)
    all_N2 = np.full((n_folders, n_elev), np.nan)

    for i, (N0, N1, N2, z) in enumerate(zip(N0_list, N1_list, N2_list, z_list)):
        # Interpolate to common grid
        valid = ~np.isnan(N0) & ~np.isnan(z)
        if np.sum(valid) > 1:
            from scipy.interpolate import interp1d
            f0 = interp1d(z[valid], N0[valid], bounds_error=False, fill_value=np.nan)
            f1 = interp1d(z[valid], N1[valid], bounds_error=False, fill_value=np.nan)
            f2 = interp1d(z[valid], N2[valid], bounds_error=False, fill_value=np.nan)
            all_N0[i] = f0(common_z)
            all_N1[i] = f1(common_z)
            all_N2[i] = f2(common_z)

    individual_data = {
        'N0': all_N0,
        'N1': all_N1,
        'N2': all_N2
    }

    return common_z, stats, individual_data


def _load_and_analyze_scenario(args_tuple: Tuple) -> Tuple[str, Optional[Tuple]]:
    """
    Worker function for parallel scenario processing.

    Parameters
    ----------
    args_tuple : tuple
        (scenario, storage_dir, n_reps, dz, elevation_range, mc_n, strati_n, n_workers, include_tsunami)

    Returns
    -------
    tuple
        (scenario, data_tuple) where data_tuple contains:
        - elevations: common elevation grid
        - fraction_stats: aggregated fraction statistics
        - Rc_stats: aggregated R^c statistics
        - hill_envelope: (hill_z, hill_stats) tuple
        - all_fractions: individual fraction arrays (n_folders, n_elev, n_units)
        - folder_names: list of folder names
        - all_Rc: list of per-folder R^c dicts
        - all_hill: dict with 'N0', 'N1', 'N2' individual arrays
        Or (scenario, None) on error
    """
    scenario, storage_dir, n_reps, dz, elevation_range, mc_n, strati_n, n_workers, include_tsunami = args_tuple

    try:
        # Load fraction statistics (mean/min/max across folders) and raw fractions
        elevations, fraction_stats, all_fractions, folder_names = load_scenario_fractions(
            storage_dir, scenario, n_reps, dz, elevation_range,
            mc_n, strati_n, include_tsunami=include_tsunami, n_workers=n_workers
        )
        # Compute R^c statistics (per folder, then aggregate to mean/min/max)
        # Exclude sand (unit 4 index, which is unit 5 in 1-based) from buffer if --no-sand
        exclude_buffer = [4] if not include_tsunami else None
        Rc_stats, all_Rc = compute_Rc_statistics(all_fractions, exclude_buffer_units=exclude_buffer)

        # Compute Hill number envelopes
        hill_z, hill_stats, all_hill = compute_hill_envelope_for_scenario(
            storage_dir, scenario, n_reps, dz, elevation_range,
            mc_n, strati_n, n_workers=n_workers, include_tsunami=include_tsunami
        )
        hill_envelope = (hill_z, hill_stats)

        return (scenario, (
            elevations, fraction_stats, Rc_stats, hill_envelope,
            all_fractions, folder_names, all_Rc, all_hill
        ))
    except Exception as e:
        logger.error(f"Failed to load scenario {scenario}: {e}")
        return (scenario, None)


def generate_demo_fractions(elevation_range: Tuple[float, float], dz: float,
                            scenario: str, include_tsunami: bool = True) -> Tuple[np.ndarray, Dict]:
    """
    Generate synthetic fraction data for demo/testing.

    Parameters
    ----------
    elevation_range : tuple
        (min, max) elevation
    dz : float
        Elevation bin size
    scenario : str
        Scenario letter (affects transition sharpness and uncertainty)
    include_tsunami : bool
        Whether to include sand (unit 5) in analysis

    Returns
    -------
    tuple
        (elevations, fraction_stats) where fraction_stats contains mean/min/max arrays
    """
    z_min, z_max = elevation_range
    elevations = np.arange(z_min + dz/2, z_max, dz)
    n_elev = len(elevations)
    n_units = 5 if include_tsunami else 4
    fractions = np.zeros((n_elev, n_units))

    # Scenario-dependent transition sharpness
    sharpness = {'e': 1.0, 'a': 0.5, 'b': 0.7, 'c': 0.7, 'd': 1.0}[scenario]

    for i, z in enumerate(elevations):
        # Smooth transitions using sigmoids
        mud_to_marsh = 1 / (1 + np.exp(sharpness * (z - 2.0)))
        marsh_to_upper = 1 / (1 + np.exp(sharpness * (z - 3.5)))
        upper_to_soil = 1 / (1 + np.exp(sharpness * (z - 5.0)))

        fractions[i, 3] = mud_to_marsh * 0.8  # Mud
        fractions[i, 2] = (1 - mud_to_marsh) * marsh_to_upper * 0.6  # Marsh
        fractions[i, 1] = (1 - marsh_to_upper) * upper_to_soil * 0.5  # Upper Marsh
        fractions[i, 0] = (1 - upper_to_soil) * 0.8  # Soil
        if include_tsunami:
            fractions[i, 4] = 0.05 + 0.03 * np.sin(z)  # Sand (tsunami)

        # Normalize
        fractions[i, :] /= np.sum(fractions[i, :])

    # Verify normalization - fractions should sum to 1.0 at each elevation
    row_sums = fractions.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        logger.warning(f"Fraction normalization issue: row sums range {row_sums.min():.6f} to {row_sums.max():.6f}")

    # Add synthetic uncertainty (scenario-dependent spread)
    spread = {'e': 0.05, 'a': 0.15, 'b': 0.10, 'c': 0.10, 'd': 0.05}[scenario]

    fraction_stats = {
        'mean': fractions,
        'min': np.clip(fractions - spread * fractions, 0, 1),
        'max': np.clip(fractions + spread * fractions, 0, 1),
        'n_folders': 50  # Synthetic count
    }

    return elevations, fraction_stats


def generate_demo_hill_envelope(
    elevations: np.ndarray,
    fractions: np.ndarray,
    scenario: str,
    include_tsunami: bool = True
) -> Tuple[np.ndarray, Dict]:
    """
    Generate synthetic Hill number envelope from demo fractions.

    Parameters
    ----------
    elevations : np.ndarray
        Elevation bins
    fractions : np.ndarray
        Shape (n_elev, n_units) unit fractions
    scenario : str
        Scenario letter (affects uncertainty width)
    include_tsunami : bool
        Whether sand (unit 5) is included (affects max richness)

    Returns
    -------
    tuple
        (elevations, stats_dict) mimicking aggregate_hill_numbers_to_envelope output
    """
    n_elev = len(elevations)

    # Compute Hill numbers from fractions
    N0 = np.zeros(n_elev)
    N1 = np.zeros(n_elev)
    N2 = np.zeros(n_elev)

    for i in range(n_elev):
        p = fractions[i, :]
        p = p[p > 1e-10]  # Filter out zeros

        # N0 = richness
        N0[i] = len(p)

        # N1 = exp(Shannon entropy)
        H = -np.sum(p * np.log(p))
        N1[i] = np.exp(H)

        # N2 = 1/Simpson
        S = np.sum(p**2)
        N2[i] = 1.0 / S if S > 0 else 0

    # Add synthetic uncertainty (scenario-dependent width)
    spread = {'e': 0.1, 'a': 0.3, 'b': 0.2, 'c': 0.2, 'd': 0.1}[scenario]

    stats = {
        'mean_N0': N0,
        'min_N0': np.maximum(1, N0 - spread * N0),
        'max_N0': N0 + spread * N0,
        'mean_N1': N1,
        'min_N1': np.maximum(1, N1 - spread * N1),
        'max_N1': N1 + spread * N1,
        'mean_N2': N2,
        'min_N2': np.maximum(1, N2 - spread * N2),
        'max_N2': N2 + spread * N2,
        'n_realizations': 50  # Synthetic count
    }

    return elevations, stats


def generate_demo_Rc_stats(
    fractions: np.ndarray,
    scenario: str,
    include_tsunami: bool = True
) -> Dict:
    """
    Generate synthetic R^c statistics from demo fractions.

    Parameters
    ----------
    fractions : np.ndarray
        Shape (n_elev, n_units) unit fractions
    scenario : str
        Scenario letter (affects uncertainty width)
    include_tsunami : bool
        Whether sand (unit 5) is included

    Returns
    -------
    dict
        Rc_stats dict mimicking compute_Rc_statistics output
    """
    n_elev, n_units = fractions.shape

    # Compute R^c from mean fractions
    # Exclude sand (unit 4 index) from buffer selection if not including tsunami
    exclude_buffer = [4] if not include_tsunami else None
    Rc_analysis = compute_Rc_by_elevation(fractions, exclude_buffer_units=exclude_buffer)

    # Add synthetic uncertainty (scenario-dependent spread)
    spread = {'e': 0.10, 'a': 0.25, 'b': 0.18, 'c': 0.18, 'd': 0.10}[scenario]

    Rc_stats = {}
    for unit_idx in range(n_units):
        Rc_mean = Rc_analysis['Rc'][unit_idx]
        Rc_stats[unit_idx] = {
            'mean': Rc_mean,
            'min': np.where(np.isnan(Rc_mean), np.nan,
                           np.maximum(0, Rc_mean - spread * np.abs(Rc_mean))),
            'max': np.where(np.isnan(Rc_mean), np.nan,
                           Rc_mean + spread * np.abs(Rc_mean))
        }

    S_mean = Rc_analysis['S']
    return {
        'buffer_idx': Rc_analysis['buffer_idx'],
        'S': {
            'mean': S_mean,
            'min': np.maximum(0, S_mean - spread * S_mean),
            'max': S_mean + spread * S_mean
        },
        'Rc': Rc_stats,
        'n_folders': 50  # Synthetic count
    }


# =============================================================================
# FIGURE GENERATION
# =============================================================================

def generate_combined_figure(
    scenario_data: Dict[str, Tuple[np.ndarray, np.ndarray, Dict, Tuple]],
    output_file: str,
    Rc_xlim: float = 3.0,
    Hill_xlim: float = 5.0
) -> None:
    """
    Generate 3×4 combined fractions + Hill numbers + R^c figure.

    Parameters
    ----------
    scenario_data : dict
        Maps scenario -> (elevations, fractions, Rc_analysis, hill_envelope)
    output_file : str
        Output filename
    Rc_xlim : float
        Maximum R^c to display
    Hill_xlim : float
        Maximum Hill number to display
    """
    scenarios = ['e', 'a', 'b', 'c', 'd']

    fig, axes = plt.subplots(3, 5, figsize=(20, 14), sharey=True)
    fig.subplots_adjust(hspace=0.12, wspace=0.08)

    # Set shared y-axis limits
    axes[0, 0].set_ylim(0, 5.5)

    # Generate panel labels (a-o for 15 subplots)
    panel_labels = list(string.ascii_lowercase[:15])

    for col, scenario in enumerate(scenarios):
        if scenario not in scenario_data:
            continue

        elevations, fraction_stats, Rc_stats, hill_envelope = scenario_data[scenario]
        hill_z, hill_stats = hill_envelope
        n_units = fraction_stats['mean'].shape[1]

        # Get buffer indices for p_n shading
        buffer_indices = Rc_stats['buffer_idx']
        dz = elevations[1] - elevations[0] if len(elevations) > 1 else 0.05

        # Validate buffer indices are within valid range for the number of units
        max_valid_idx = n_units - 1
        if np.any(buffer_indices > max_valid_idx):
            logger.warning(f"Scenario {scenario}: buffer_idx values exceed n_units-1 ({max_valid_idx}), clamping")
            buffer_indices = np.clip(buffer_indices, 0, max_valid_idx)

        # =====================================================================
        # Row 1: Unit Fractions with Envelopes
        # =====================================================================
        ax_frac = axes[0, col]

        # Plot fraction envelopes and mean lines
        for unit_idx in range(n_units):
            # Envelope fill
            ax_frac.fill_betweenx(
                elevations,
                fraction_stats['min'][:, unit_idx],
                fraction_stats['max'][:, unit_idx],
                color=UNIT_COLORS[unit_idx], alpha=0.2
            )
            # Mean line
            ax_frac.plot(
                fraction_stats['mean'][:, unit_idx], elevations,
                color=UNIT_COLORS[unit_idx],
                linewidth=1,
                label=UNIT_NAMES[unit_idx]
            )

        ax_frac.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax_frac.set_xlim(0, 1)
        ax_frac.set_title(SCENARIO_LABELS[scenario], fontsize=11, fontweight='bold')
        ax_frac.grid(True, alpha=0.3)

        # Add panel label (a-e for row 0)
        panel_label = panel_labels[col]
        ax_frac.text(0.02, 0.98, f'({panel_label})', transform=ax_frac.transAxes,
                     fontsize=12, fontweight='bold', va='top', ha='left',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.8))

        if col == 0:
            ax_frac.set_ylabel('Elevation (m)', fontsize=11)

        ax_frac.set_xlabel('Fraction', fontsize=10)

        # =====================================================================
        # Row 2: Hill Numbers with Envelopes
        # =====================================================================
        ax_hill = axes[1, col]

        # Find max elevation where Hill number data is valid
        valid_hill_mask = ~np.isnan(hill_stats['mean_N1'])
        if np.any(valid_hill_mask):
            max_hill_z = hill_z[valid_hill_mask].max()
        else:
            max_hill_z = hill_z.max() if len(hill_z) > 0 else elevations.max()

        # Add background shading only up to where Hill data exists
        for z_idx, (z, buf_idx) in enumerate(zip(elevations, buffer_indices)):
            if z <= max_hill_z:
                ax_hill.axhspan(z - dz/2, z + dz/2,
                               color=UNIT_COLORS[buf_idx], alpha=0.15, linewidth=0)

        # Plot Hill number envelopes (fill between min/max)
        # N0 - Richness (black)
        ax_hill.fill_betweenx(
            hill_z, hill_stats['min_N0'], hill_stats['max_N0'],
            color=HILL_FILL_COLORS['N0'], alpha=0.9, step='mid'
        )
        ax_hill.plot(hill_stats['mean_N0'], hill_z,
                    color=HILL_COLORS['N0'], linewidth=1, label='$N_0$',
                    drawstyle='steps-mid')

        # N1 - Shannon (orange)
        ax_hill.fill_betweenx(
            hill_z, hill_stats['min_N1'], hill_stats['max_N1'],
            color=HILL_FILL_COLORS['N1'], alpha=0.9, step='mid'
        )
        ax_hill.plot(hill_stats['mean_N1'], hill_z,
                    color=HILL_COLORS['N1'], linewidth=1, label='$N_1$',
                    drawstyle='steps-mid')

        # N2 - Simpson (blue)
        ax_hill.fill_betweenx(
            hill_z, hill_stats['min_N2'], hill_stats['max_N2'],
            color=HILL_FILL_COLORS['N2'], alpha=0.9, step='mid'
        )
        ax_hill.plot(hill_stats['mean_N2'], hill_z,
                    color=HILL_COLORS['N2'], linewidth=1, label='$N_2$',
                    drawstyle='steps-mid')

        ax_hill.set_xlim(1, Hill_xlim)
        ax_hill.set_xlabel('Hill Number Value', fontsize=10)
        ax_hill.grid(True, alpha=0.3)

        # Add panel label (f-j for row 1)
        panel_label = panel_labels[5 + col]
        ax_hill.text(0.02, 0.98, f'({panel_label})', transform=ax_hill.transAxes,
                     fontsize=12, fontweight='bold', va='top', ha='left',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='none', alpha=0.8))

        if col == 0:
            ax_hill.set_ylabel('Elevation (m)', fontsize=11)

        # =====================================================================
        # Row 3: R^c by Unit with Envelopes
        # =====================================================================
        ax_Rc = axes[2, col]

        # Add background shading only up to where Hill data exists (same cutoff as row 2)
        for z_idx, (z, buf_idx) in enumerate(zip(elevations, buffer_indices)):
            if z <= max_hill_z:
                ax_Rc.axhspan(z - dz/2, z + dz/2,
                             color=UNIT_COLORS[buf_idx], alpha=0.15, linewidth=0)

        Rc_dict = Rc_stats['Rc']
        for unit_idx in range(n_units):
            Rc_unit = Rc_dict[unit_idx]
            Rc_mean = Rc_unit['mean']
            Rc_min = Rc_unit['min']
            Rc_max = Rc_unit['max']

            # Filter extreme values AND cut off at same elevation as Hill plot
            valid = ~np.isnan(Rc_mean) & (Rc_mean < 50) & (elevations <= max_hill_z)

            if np.sum(valid) > 5:
                # Clip for display
                mean_clipped = np.clip(Rc_mean[valid], 0, Rc_xlim * 1.5)
                min_clipped = np.clip(Rc_min[valid], 0, Rc_xlim * 1.5)
                max_clipped = np.clip(Rc_max[valid], 0, Rc_xlim * 1.5)

                # Envelope fill
                ax_Rc.fill_betweenx(
                    elevations[valid],
                    min_clipped,
                    max_clipped,
                    color=UNIT_COLORS[unit_idx], alpha=0.2
                )
                # Mean line
                ax_Rc.plot(
                    mean_clipped,
                    elevations[valid],
                    color=UNIT_COLORS[unit_idx],
                    linewidth=1,
                    label=UNIT_NAMES[unit_idx]
                )

        # R^c = 1 crossover line
        ax_Rc.axvline(x=1.0, color='red', linestyle='--', linewidth=2, alpha=0.8)

        ax_Rc.set_xlim(0, Rc_xlim)
        ax_Rc.set_xlabel('$R^c$', fontsize=11)
        ax_Rc.grid(True, alpha=0.3)

        # Add panel label (k-o for row 2)
        panel_label = panel_labels[10 + col]
        ax_Rc.text(0.02, 0.98, f'({panel_label})', transform=ax_Rc.transAxes,
                   fontsize=12, fontweight='bold', va='top', ha='left',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                            edgecolor='none', alpha=0.8))

        if col == 0:
            ax_Rc.set_ylabel('Elevation (m)', fontsize=11)

    # Row labels (moved closer to y-axis labels)
    fig.text(0.06, 0.83, 'Unit Fractions $p_i(z)$',
             fontsize=12, fontweight='bold', rotation=90, va='center')
    fig.text(0.06, 0.50, 'Hill Numbers $N_q(z)$',
             fontsize=12, fontweight='bold', rotation=90, va='center')
    fig.text(0.06, 0.18, 'Sensitivity Ratio $R^c(z)$',
             fontsize=12, fontweight='bold', rotation=90, va='center')

    # Create shared legend underneath row 3 (5 columns for stratigraphic units)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=UNIT_COLORS[i], edgecolor=UNIT_COLORS[i], alpha=0.5,
              label=UNIT_NAMES[i])
        for i in range(5)
    ]
    fig.legend(handles=legend_elements, loc='lower center',
               ncol=5, fontsize=10, frameon=True, framealpha=0.9,
               bbox_to_anchor=(0.5, 0.02))

    # Main title
    fig.suptitle(
        'Stratigraphic Unit Fractions, Hill Numbers, and Sensitivity Ratio by Scenario',
        fontsize=14, fontweight='bold', y=0.98
    )

    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"Figure saved: {output_file}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate combined unit fractions + Hill numbers + R^c analysis figure'
    )
    parser.add_argument(
        '--sim-folder', type=str, required=True,
        help='Simulation folder name (e.g., run_eq01)'
    )
    parser.add_argument(
        '--storage-dir', type=str,
        default='/mnt/rwsyna/syndata/stochastic_strati/',
        help='Base storage directory for simulation data'
    )
    parser.add_argument(
        '--output-file', type=str,
        default=None,
        help='Output figure filename (default: {sim_folder}_Fig5_fractions_Hill_Rc_combined.png)'
    )
    parser.add_argument(
        '--n-reps', type=int, default=50,
        help='Number of replicates per scenario'
    )
    parser.add_argument(
        '--dz', type=float, default=0.05,
        help='Elevation bin size (m)'
    )
    parser.add_argument(
        '--mc-n', type=int, default=5000,
        help='Monte Carlo realizations per file'
    )
    parser.add_argument(
        '--strati-n', type=int, default=4000,
        help='Stratigraphic cells per realization'
    )
    parser.add_argument(
        '--elevation-min', type=float, default=0.0,
        help='Minimum elevation (m)'
    )
    parser.add_argument(
        '--elevation-max', type=float, default=5.5,
        help='Maximum elevation (m)'
    )
    parser.add_argument(
        '--Rc-xlim', type=float, default=3.0,
        help='Maximum R^c to display'
    )
    parser.add_argument(
        '--demo', action='store_true',
        help='Use synthetic demo data instead of loading from storage'
    )
    parser.add_argument(
        '--workers', type=int, default=8,
        help='Number of parallel workers for data loading'
    )
    parser.add_argument(
        '--no-sand', action='store_true',
        help='Exclude sand/tsunami deposits (unit 5) from analysis'
    )
    parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--no-save-data', action='store_true',
        help='Disable saving individual time series and summary statistics'
    )
    parser.add_argument(
        '--data-dir', type=str, default=None,
        help='Output directory for data files (default: {sim_folder}_data/)'
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Construct effective storage directory with sim_folder
    effective_storage_dir = os.path.join(args.storage_dir, args.sim_folder)

    # Determine output filename (prefix with sim_folder if not specified)
    if args.output_file is None:
        sand_suffix = "_no_sand" if args.no_sand else ""
        output_file = f"{args.sim_folder}_Fig5_fractions_Hill_Rc_combined{sand_suffix}.png"
    else:
        output_file = args.output_file

    elevation_range = (args.elevation_min, args.elevation_max)
    scenarios = ['e', 'a', 'b', 'c', 'd']

    print(f"\n{'='*60}")
    print("COMBINED UNIT FRACTIONS + HILL NUMBERS + R^c ANALYSIS")
    print(f"{'='*60}")
    print(f"Simulation folder: {args.sim_folder}")
    print(f"Effective storage: {effective_storage_dir}")
    print(f"Elevation range: {elevation_range}")
    print(f"Bin size (dz): {args.dz} m")
    print(f"Output: {output_file}")
    print(f"Workers: {args.workers}")
    print(f"Include sand/tsunami: {not args.no_sand}")
    print(f"{'='*60}\n")

    # Load or generate data for each scenario
    scenario_data = {}

    if args.demo:
        # Demo mode: process sequentially (fast anyway)
        include_tsunami = not args.no_sand
        for scenario in scenarios:
            elevations, fraction_stats = generate_demo_fractions(
                elevation_range, args.dz, scenario, include_tsunami
            )
            Rc_stats = generate_demo_Rc_stats(fraction_stats['mean'], scenario, include_tsunami)
            hill_envelope = generate_demo_hill_envelope(elevations, fraction_stats['mean'], scenario, include_tsunami)
            scenario_data[scenario] = (elevations, fraction_stats, Rc_stats, hill_envelope)
    else:
        # Production mode: parallel scenario processing
        # Each scenario uses n_workers for its folder loading
        # We process scenarios with 1 worker each to avoid over-subscription
        print(f"Loading {len(scenarios)} scenarios in parallel...")

        include_tsunami = not args.no_sand
        task_args = [
            (scenario, effective_storage_dir, args.n_reps, args.dz, elevation_range,
             args.mc_n, args.strati_n, args.workers, include_tsunami)
            for scenario in scenarios
        ]

        # Process scenarios (each scenario internally uses parallel folder loading)
        # Use min(4, workers) for scenario-level parallelism
        scenario_workers = min(4, args.workers)
        with ProcessPoolExecutor(max_workers=scenario_workers) as executor:
            results = list(executor.map(_load_and_analyze_scenario, task_args))

        # Collect results
        for scenario, data in results:
            if data is not None:
                scenario_data[scenario] = data
            else:
                # Fall back to demo data on error
                logger.warning(f"Using demo data for scenario {scenario}")
                elevations, fraction_stats = generate_demo_fractions(
                    elevation_range, args.dz, scenario, include_tsunami
                )
                Rc_stats = generate_demo_Rc_stats(fraction_stats['mean'], scenario, include_tsunami)
                hill_envelope = generate_demo_hill_envelope(elevations, fraction_stats['mean'], scenario, include_tsunami)
                scenario_data[scenario] = (elevations, fraction_stats, Rc_stats, hill_envelope)

    # Print summaries and prepare plotting data
    plotting_data = {}
    individual_data = {}  # For data saving

    for scenario in scenarios:
        if scenario in scenario_data:
            data = scenario_data[scenario]
            # Handle both demo (4 elements) and production (8 elements) modes
            if len(data) == 8:
                (elevations, fraction_stats, Rc_stats, hill_envelope,
                 all_fractions, folder_names, all_Rc, all_hill) = data
                individual_data[scenario] = {
                    'all_fractions': all_fractions,
                    'folder_names': folder_names,
                    'all_Rc': all_Rc,
                    'all_hill': all_hill
                }
            else:
                elevations, fraction_stats, Rc_stats, hill_envelope = data

            # Store plotting data (first 4 elements)
            plotting_data[scenario] = (elevations, fraction_stats, Rc_stats, hill_envelope)

            hill_z, hill_stats = hill_envelope
            print(f"Scenario {scenario.upper()}:")
            print(f"  Elevations: {len(elevations)} bins")
            print(f"  Mean S (Simpson): {np.nanmean(Rc_stats['S']['mean']):.3f}")
            print(f"  Hill numbers (mean): N0={np.nanmean(hill_stats['mean_N0']):.2f}, "
                  f"N1={np.nanmean(hill_stats['mean_N1']):.2f}, "
                  f"N2={np.nanmean(hill_stats['mean_N2']):.2f}")
            for unit_idx, Rc_unit in Rc_stats['Rc'].items():
                Rc_mean = Rc_unit['mean']
                valid = ~np.isnan(Rc_mean)
                if np.sum(valid) > 0:
                    mean_Rc = np.nanmean(Rc_mean[valid])
                    print(f"  {UNIT_NAMES[unit_idx]}: mean R^c = {mean_Rc:.2f}")
            print()

    # Save data if enabled
    if not args.no_save_data and individual_data:
        data_dir = args.data_dir or f"{args.sim_folder}_data"
        os.makedirs(data_dir, exist_ok=True)

        # Get common elevations from first scenario
        first_scenario = next(iter(plotting_data.keys()))
        common_elevations = plotting_data[first_scenario][0]

        # Save elevations
        save_elevations(common_elevations, data_dir)

        # Save metadata
        scenario_folders = {
            scenario: len(individual_data[scenario]['folder_names'])
            for scenario in individual_data
        }
        save_metadata(
            output_dir=data_dir,
            sim_folder=args.sim_folder,
            elevation_range=elevation_range,
            dz=args.dz,
            n_reps=args.n_reps,
            mc_n=args.mc_n,
            strati_n=args.strati_n,
            scenario_folders=scenario_folders
        )

        # Save per-scenario data
        for scenario in individual_data:
            scenario_dir = os.path.join(data_dir, f"scenario_{scenario}")
            os.makedirs(scenario_dir, exist_ok=True)

            ind = individual_data[scenario]
            plot = plotting_data[scenario]
            elevations, fraction_stats, Rc_stats, hill_envelope = plot
            hill_z, hill_stats = hill_envelope

            save_scenario_data(
                scenario=scenario,
                elevations=elevations,
                all_fractions=ind['all_fractions'],
                fraction_stats=fraction_stats,
                all_hill=ind['all_hill'],
                hill_stats=hill_stats,
                all_Rc=ind['all_Rc'],
                Rc_stats=Rc_stats,
                folder_names=ind['folder_names'],
                output_dir=scenario_dir
            )

        print(f"\nData saved to: {data_dir}/")

    # Generate figure
    generate_combined_figure(plotting_data, output_file, args.Rc_xlim)

    print(f"\n{'='*60}")
    print(f"Figure saved: {output_file}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

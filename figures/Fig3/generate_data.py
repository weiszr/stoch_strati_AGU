#!/usr/bin/env python3
"""
Stratigraphic Front Data Generation Script

Extracts and processes stratigraphic front time-series data from Monte Carlo 
simulations, exporting it in ASCII format suitable for TikZ/LaTeX publication 
figures.

This script loads binary .npy files containing stratigraphic front evolution 
data, samples representative curves, and exports them as space-delimited ASCII 
files for each scenario.

Author: Generated for stochastic stratigraphy research
Date: 2025-08-21
"""

import numpy as np
from pathlib import Path
import logging
import datetime
import json
from typing import Tuple, List, Dict, Optional, Any
from dataclasses import dataclass
from enum import Enum, auto
import sys
import matplotlib.pyplot as plt
import matplotlib as mpl
import argparse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)


###############################################################################
# Validation Data Structures
###############################################################################

class ValidationSeverity(Enum):
    """Severity levels for validation issues."""
    FATAL = auto()      # Stops processing (structural issues)
    WARNING = auto()    # Logs warning but continues (physics range)
    INFO = auto()       # Informational only


@dataclass
class ValidationResult:
    """Result of a single validation check."""
    check_name: str
    passed: bool
    severity: ValidationSeverity
    message: str
    actual_value: Optional[Any] = None
    expected_range: Optional[Tuple[float, float]] = None


@dataclass
class SimulationMetadata:
    """
    Metadata extracted from run_metadata.json or inferred from data.

    Used to derive physics-based validation bounds instead of hardcoded values.
    """
    time_start: float
    time_end: float
    time_steps: int
    slr_reference: float
    alpha_linear_growth: float
    slip_budget_constrained: Optional[float]
    scenario: str
    n_mc_realizations: int
    source: str  # "metadata_file", "inferred", "defaults"

    def expected_y_range(self, margin_factor: float = 1.5) -> Tuple[float, float]:
        """
        Calculate expected elevation range based on physics parameters.

        Physics: elevation centered around slr_reference (~40m)
        - Lower bound: slr_reference - cumulative_slip - tidal_amplitude
        - Upper bound: slr_reference + alpha*time_end + sediment_accumulation

        Parameters
        ----------
        margin_factor : float
            Safety margin multiplier for bounds (default 1.5)

        Returns
        -------
        Tuple[float, float]
            (y_min, y_max) expected elevation range
        """
        # Conservative estimates with configurable margin
        # Simulations can have 2-8 earthquakes; use slip_budget if available
        if self.slip_budget_constrained is not None:
            # Use documented slip budget for constrained scenarios
            max_cumulative_slip = self.slip_budget_constrained * margin_factor
        else:
            # Unconstrained scenarios: assume worst case of ~8 events × ~2.5m each
            max_cumulative_slip = 20.0  # meters (conservative for unconstrained)

        tidal_amp = 1.0  # meters (standard tidal amplitude)
        max_accumulation = 5.0  # meters of sediment above reference

        y_min = self.slr_reference - max_cumulative_slip - tidal_amp * margin_factor
        y_max = (self.slr_reference +
                 self.alpha_linear_growth * self.time_end +
                 max_accumulation * margin_factor)

        return (y_min, y_max)

    def expected_x_range(self) -> Tuple[float, float]:
        """Return expected time range from metadata."""
        return (self.time_start, self.time_end)


###############################################################################
# Metadata Loading Functions
###############################################################################

def load_simulation_metadata(folder_path: Path) -> SimulationMetadata:
    """
    Load simulation metadata from run_metadata.json or infer from data.

    Parameters
    ----------
    folder_path : Path
        Path to the scenario folder (e.g., storage_dir / "run_01/test_a001_2")

    Returns
    -------
    SimulationMetadata
        Metadata object with physics parameters

    Notes
    -----
    Attempts loading in this order:
    1. run_metadata.json in folder root
    2. Infer from data statistics
    3. Use conservative defaults
    """
    metadata_path = folder_path / "run_metadata.json"

    # Tier 1: Load from metadata file (preferred)
    if metadata_path.exists():
        try:
            with open(metadata_path, 'r') as f:
                data = json.load(f)

            return SimulationMetadata(
                time_start=data.get("time_start", 0.0),
                time_end=data.get("time_end", 2000.0),
                time_steps=data.get("time_steps", 2001),
                slr_reference=data.get("slr_reference", 40.0),
                alpha_linear_growth=data.get("alpha_linear_growth", 0.0),
                slip_budget_constrained=data.get("slip_budget_constrained"),
                scenario=data.get("scenario", "unknown"),
                n_mc_realizations=data.get("n_mc_realizations", 0),
                source="metadata_file"
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse metadata file: {e}")

    # Tier 2: Infer from data (fallback for old directories)
    return _infer_metadata_from_data(folder_path)


def _infer_metadata_from_data(folder_path: Path) -> SimulationMetadata:
    """
    Infer metadata from data file statistics when no metadata.json exists.

    Uses statistical analysis of actual data to determine reasonable ranges.

    Parameters
    ----------
    folder_path : Path
        Path to the scenario folder

    Returns
    -------
    SimulationMetadata
        Inferred metadata with source="inferred" or "defaults"
    """
    data_dir = folder_path / "data"

    # Try to load x and y data for inference
    inferred_params = {}

    for data_type in ["nland", "land"]:
        x_path = data_dir / f"{data_type}_x.npy"
        y_path = data_dir / f"{data_type}_y.npy"

        if x_path.exists() and y_path.exists():
            try:
                x_data = np.load(x_path, mmap_mode='r')
                y_data = np.load(y_path, mmap_mode='r')

                # Infer time parameters from x data
                inferred_params['time_start'] = float(x_data.min())
                inferred_params['time_end'] = float(x_data.max())
                inferred_params['time_steps'] = x_data.shape[0]
                inferred_params['n_mc_realizations'] = x_data.shape[1]

                # Infer slr_reference from y data statistics
                # Elevation typically oscillates around slr_reference
                y_median = float(np.median(y_data))

                # Use median as estimate (more robust to outliers from earthquakes)
                inferred_params['slr_reference'] = round(y_median, 0)

                # Cannot reliably infer alpha from single snapshot
                inferred_params['alpha_linear_growth'] = 0.0  # Conservative default

                logger.debug(f"Inferred metadata from {data_type} data: "
                           f"time=[{inferred_params['time_start']}, {inferred_params['time_end']}], "
                           f"slr_ref={inferred_params['slr_reference']}")
                break
            except Exception as e:
                logger.debug(f"Could not load {data_type} data for inference: {e}")

    # Return inferred or defaults
    return SimulationMetadata(
        time_start=inferred_params.get('time_start', 0.0),
        time_end=inferred_params.get('time_end', 2000.0),
        time_steps=inferred_params.get('time_steps', 2001),
        slr_reference=inferred_params.get('slr_reference', 40.0),
        alpha_linear_growth=inferred_params.get('alpha_linear_growth', 0.0),
        slip_budget_constrained=None,
        scenario="unknown",
        n_mc_realizations=inferred_params.get('n_mc_realizations', 0),
        source="inferred" if inferred_params else "defaults"
    )


###############################################################################
# Helper Functions for Folder Specification Parsing
###############################################################################

def parse_folder_spec(folder_spec: str, parent_folder: Optional[str] = None) -> Tuple[str, str, str]:
    """
    Parse a folder specification into (scenario_id, replicate, folder_path).

    Supports formats:
    - "scenario_id:replicate:folder_path" (explicit)
    - "folder_name" (auto-parse from folder name pattern test_X###_N)

    Parameters
    ----------
    folder_spec : str
        Folder specification string
    parent_folder : str, optional
        Parent folder prefix for nested structures

    Returns
    -------
    tuple
        (scenario_id, replicate, folder_path)

    Raises
    ------
    ValueError
        If folder specification cannot be parsed
    """
    import re

    # Check for explicit format: "scenario_id:replicate:folder_path"
    if folder_spec.count(':') >= 2:
        parts = folder_spec.split(':', 2)
        scenario_id = parts[0].lower()
        replicate = parts[1]
        folder_path = parts[2]
        return (scenario_id, replicate, folder_path)

    # Auto-parse from folder name pattern: test_X###_N
    folder_name = folder_spec

    # Construct full path if parent folder specified
    if parent_folder:
        folder_path = f"{parent_folder}/{folder_name}"
    else:
        folder_path = folder_name

    # Extract scenario_id and replicate from folder name
    # Pattern: test_{scenario}{number}_{replicate}
    pattern = r'^test_([a-eA-E])(\d+)_(\d+)$'
    match = re.match(pattern, folder_name)

    if match:
        scenario_id = match.group(1).lower()
        replicate = match.group(3)
        return (scenario_id, replicate, folder_path)

    raise ValueError(
        f"Cannot parse folder specification '{folder_spec}'. "
        f"Use format 'scenario_id:replicate:folder_path' or "
        f"folder names matching 'test_X###_N' pattern (e.g., test_a001_2)."
    )


def validate_folder_exists(storage_dir: Path, folder_path: str, data_type: str = "nland") -> bool:
    """
    Check if a scenario folder exists and contains required data files.

    Parameters
    ----------
    storage_dir : Path
        Root storage directory
    folder_path : str
        Relative folder path (may include parent folder)
    data_type : str
        Type of data to check for ('nland' or 'land')

    Returns
    -------
    bool
        True if folder exists and has required files
    """
    full_path = storage_dir / folder_path / "data"
    required_files = [f"{data_type}_x.npy", f"{data_type}_y.npy"]

    if not full_path.exists():
        return False

    for filename in required_files:
        if not (full_path / filename).exists():
            return False

    return True


def list_available_folders(storage_dir: str) -> None:
    """
    List available scenario folders in storage directory.

    Parameters
    ----------
    storage_dir : str
        Root storage directory path
    """
    storage_path = Path(storage_dir)

    if not storage_path.exists():
        print(f"Error: Storage directory not found: {storage_dir}")
        return

    print(f"\nAvailable folders in {storage_dir}:\n")

    # List direct test folders
    direct_folders = sorted([
        f.name for f in storage_path.iterdir()
        if f.is_dir() and f.name.startswith("test_")
    ])

    if direct_folders:
        print("Direct scenario folders:")
        for folder in direct_folders[:20]:  # Show first 20
            print(f"  {folder}")
        if len(direct_folders) > 20:
            print(f"  ... and {len(direct_folders) - 20} more")
        print()

    # List parent run folders
    run_folders = sorted([
        f.name for f in storage_path.iterdir()
        if f.is_dir() and f.name.startswith("run_")
    ])

    if run_folders:
        print("Parent run folders (containing nested scenarios):")
        for run_folder in run_folders:
            run_path = storage_path / run_folder
            nested = [f.name for f in run_path.iterdir()
                     if f.is_dir() and f.name.startswith("test_")]
            print(f"  {run_folder}/ ({len(nested)} scenarios)")
        print()

    print("Usage examples:")
    print("  # Add direct folder")
    print("  python working_generate_data.py --include-folders test_a006_2")
    print()
    print("  # Add nested folders from parent run")
    print("  python working_generate_data.py --parent-folder run_eq03_110 --include-folders test_a001_2 test_b001_2")
    print()
    print("  # Explicit format (scenario:replicate:path)")
    print('  python working_generate_data.py --include-folders "a:2:run_eq03_110/test_a001_2"')


class StratigraphicFrontProcessor:
    """
    Main class for processing stratigraphic front time-series data.
    
    Handles data loading, sampling, validation, and export for multiple 
    Monte Carlo simulation scenarios.
    """
    
    def __init__(self,
                 storage_dir: str = "/mnt/rwsyna/syndata/stochastic_strati",
                 output_dir: str = "data",
                 n_curves: int = 100,
                 random_seed: int = 42,
                 precision: int = 8,
                 data_type: str = "nland",
                 additional_scenarios: Optional[List[Tuple[str, str, str]]] = None,
                 replace_defaults: bool = False):
        """
        Initialize the processor with configuration parameters.

        Parameters
        ----------
        storage_dir : str
            Root directory containing simulation output folders
        output_dir : str
            Output directory name (relative to script location)
        n_curves : int
            Number of curves to sample per scenario
        random_seed : int
            Random seed for reproducible sampling
        precision : int
            Number of decimal places in output files
        data_type : str
            Type of data to process: 'nland', 'land', or 'both'
        additional_scenarios : list, optional
            Additional (scenario_id, replicate, folder_path) tuples to process
        replace_defaults : bool
            If True, use only additional_scenarios; if False, append to defaults
        """
        self.storage_dir = Path(storage_dir)
        self.output_dir = Path(__file__).parent / output_dir
        self.n_curves = n_curves
        self.random_seed = random_seed
        self.precision = precision
        self.data_type = data_type

        # Default scenarios
        default_scenarios = [
            ("a", "2", "test_a006_2"),
            ("b", "2", "test_b016_2"),
            ("c", "2", "test_c069_2"),
            ("d", "2", "test_d098_2")
        ]

        # Configure scenarios based on parameters
        if replace_defaults and additional_scenarios:
            self.scenarios = additional_scenarios
            logger.info(f"Replaced defaults with {len(additional_scenarios)} custom scenarios")
        elif additional_scenarios:
            self.scenarios = default_scenarios + additional_scenarios
            logger.info(f"Appended {len(additional_scenarios)} scenarios to {len(default_scenarios)} defaults")
        else:
            self.scenarios = default_scenarios

        # Initialize random number generator
        self.rng = np.random.default_rng(self.random_seed)

        # Create output directory
        self.output_dir.mkdir(exist_ok=True)

        logger.info(f"Initialized processor with {len(self.scenarios)} total scenarios")
        logger.info(f"Storage directory: {self.storage_dir}")
        logger.info(f"Output directory: {self.output_dir}")
    
    def load_scenario_data(self, folder_name: str, data_type: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load x and y arrays for a given scenario based on data type.

        Parameters
        ----------
        folder_name : str
            Name of the simulation folder
        data_type : str, optional
            Type of data to load ('nland' or 'land'). If None, uses self.data_type

        Returns
        -------
        x_data : np.ndarray
            Time/x coordinates (time_points, n_realizations)
        y_data : np.ndarray
            Elevation/y coordinates (time_points, n_realizations)
            
        Raises
        ------
        FileNotFoundError
            If required data files are not found
        ValueError
            If data arrays have inconsistent shapes
        """
        # Use provided data_type or default to instance data_type
        if data_type is None:
            data_type = self.data_type

        folder_path = self.storage_dir / folder_name

        # Check if folder exists
        if not folder_path.exists():
            raise FileNotFoundError(f"Scenario folder not found: {folder_path}")

        # Load data files with memory mapping for efficiency (files are in data/ subdirectory)
        x_path = folder_path / "data" / f"{data_type}_x.npy"
        y_path = folder_path / "data" / f"{data_type}_y.npy"

        if not x_path.exists():
            raise FileNotFoundError(f"Missing {data_type}_x.npy in {folder_name}")
        if not y_path.exists():
            raise FileNotFoundError(f"Missing {data_type}_y.npy in {folder_name}")

        logger.debug(f"Loading {data_type} data from {folder_name}")

        x_data = np.load(x_path, mmap_mode="r")
        y_data = np.load(y_path, mmap_mode="r")
        
        # Validate shapes match
        if x_data.shape != y_data.shape:
            raise ValueError(
                f"Shape mismatch in {folder_name}: "
                f"{data_type}_x {x_data.shape} vs {data_type}_y {y_data.shape}"
            )

        logger.debug(
            f"Loaded {data_type} arrays shape {x_data.shape} from {folder_name}"
        )

        return x_data, y_data
    
    def validate_data(self, x_data: np.ndarray, y_data: np.ndarray,
                     folder_name: str, data_type: str = None) -> List[ValidationResult]:
        """
        Validate loaded data using multi-tier validation strategy.

        Tier 1 (Fatal): Structural issues that prevent processing
            - NaN/Inf values
            - Shape mismatches
            - Non-monotonic time vectors
            - Empty arrays

        Tier 2 (Warning): Physics-based range checks
            - X/Y ranges derived from metadata or statistics
            - Only warns, does not stop processing

        Parameters
        ----------
        x_data : np.ndarray
            Time/x coordinate array
        y_data : np.ndarray
            Elevation/y coordinate array
        folder_name : str
            Scenario folder name for error reporting
        data_type : str, optional
            Type of data being validated

        Returns
        -------
        List[ValidationResult]
            List of all validation results

        Raises
        ------
        ValueError
            Only for Tier 1 (fatal) validation failures
        """
        if data_type is None:
            data_type = self.data_type

        results = []

        # ========== TIER 1: STRUCTURAL VALIDATION (FATAL) ==========

        # Check 1.1: Empty arrays
        if x_data.size == 0 or y_data.size == 0:
            result = ValidationResult(
                check_name="non_empty_arrays",
                passed=False,
                severity=ValidationSeverity.FATAL,
                message=f"Empty array detected in {folder_name}"
            )
            results.append(result)
            raise ValueError(result.message)

        # Check 1.2: NaN values in x_data
        nan_count_x = np.sum(np.isnan(x_data))
        if nan_count_x > 0:
            result = ValidationResult(
                check_name="no_nan_x",
                passed=False,
                severity=ValidationSeverity.FATAL,
                message=f"NaN values found in {data_type}_x for {folder_name} ({nan_count_x} values)",
                actual_value=nan_count_x
            )
            results.append(result)
            raise ValueError(result.message)

        # Check 1.3: NaN values in y_data
        nan_count_y = np.sum(np.isnan(y_data))
        if nan_count_y > 0:
            result = ValidationResult(
                check_name="no_nan_y",
                passed=False,
                severity=ValidationSeverity.FATAL,
                message=f"NaN values found in {data_type}_y for {folder_name} ({nan_count_y} values)",
                actual_value=nan_count_y
            )
            results.append(result)
            raise ValueError(result.message)

        # Check 1.4: Inf values
        inf_count_x = np.sum(np.isinf(x_data))
        inf_count_y = np.sum(np.isinf(y_data))
        if inf_count_x > 0 or inf_count_y > 0:
            result = ValidationResult(
                check_name="no_inf_values",
                passed=False,
                severity=ValidationSeverity.FATAL,
                message=f"Inf values found in {folder_name}: x={inf_count_x}, y={inf_count_y}"
            )
            results.append(result)
            raise ValueError(result.message)

        # Check 1.5: Non-monotonic time (first column should be monotonically increasing)
        x_first_col = x_data[:, 0]
        if not np.all(np.diff(x_first_col) >= 0):
            result = ValidationResult(
                check_name="monotonic_time",
                passed=False,
                severity=ValidationSeverity.FATAL,
                message=f"Non-monotonic time vector in {folder_name}"
            )
            results.append(result)
            raise ValueError(result.message)

        results.append(ValidationResult(
            check_name="structural_integrity",
            passed=True,
            severity=ValidationSeverity.INFO,
            message="Tier 1 structural validation passed"
        ))

        # ========== TIER 2: PHYSICS-BASED VALIDATION (WARNING) ==========

        # Load metadata for physics-based validation
        folder_path = self.storage_dir / folder_name
        metadata = load_simulation_metadata(folder_path)

        logger.debug(f"Using metadata (source={metadata.source}) for {folder_name}")

        # Get actual ranges from data
        x_min, x_max = float(x_data.min()), float(x_data.max())
        y_min, y_max = float(y_data.min()), float(y_data.max())

        # Expected ranges from metadata/physics
        expected_x = metadata.expected_x_range()
        expected_y = metadata.expected_y_range()

        # Tolerance factors for range validation
        x_tolerance = 0.05  # 5% tolerance for time
        y_tolerance = 0.20  # 20% tolerance for elevation (more variable)

        # Check 2.1: X range validation
        x_expected_span = expected_x[1] - expected_x[0]
        x_min_ok = x_min >= expected_x[0] - x_tolerance * x_expected_span
        x_max_ok = x_max <= expected_x[1] + x_tolerance * x_expected_span

        if not x_min_ok:
            results.append(ValidationResult(
                check_name="x_range_min",
                passed=False,
                severity=ValidationSeverity.WARNING,
                message=f"Unexpected {data_type}_x minimum {x_min:.2f} in {folder_name}",
                actual_value=x_min,
                expected_range=expected_x
            ))
            logger.warning(f"Unexpected {data_type}_x minimum {x_min:.2f} in {folder_name} "
                          f"(expected >= {expected_x[0]:.2f})")

        if not x_max_ok:
            results.append(ValidationResult(
                check_name="x_range_max",
                passed=False,
                severity=ValidationSeverity.WARNING,
                message=f"Unexpected {data_type}_x maximum {x_max:.2f} in {folder_name}",
                actual_value=x_max,
                expected_range=expected_x
            ))
            logger.warning(f"Unexpected {data_type}_x maximum {x_max:.2f} in {folder_name} "
                          f"(expected <= {expected_x[1]:.2f})")

        # Check 2.2: Y range validation
        y_expected_span = expected_y[1] - expected_y[0]
        y_min_ok = y_min >= expected_y[0] - y_tolerance * y_expected_span
        y_max_ok = y_max <= expected_y[1] + y_tolerance * y_expected_span

        if not y_min_ok:
            results.append(ValidationResult(
                check_name="y_range_min",
                passed=False,
                severity=ValidationSeverity.WARNING,
                message=f"Unexpected {data_type}_y minimum {y_min:.2f} in {folder_name}",
                actual_value=y_min,
                expected_range=expected_y
            ))
            logger.warning(f"Unexpected {data_type}_y minimum {y_min:.2f} in {folder_name} "
                          f"(expected >= {expected_y[0]:.2f}, metadata source={metadata.source})")

        if not y_max_ok:
            results.append(ValidationResult(
                check_name="y_range_max",
                passed=False,
                severity=ValidationSeverity.WARNING,
                message=f"Unexpected {data_type}_y maximum {y_max:.2f} in {folder_name}",
                actual_value=y_max,
                expected_range=expected_y
            ))
            logger.warning(f"Unexpected {data_type}_y maximum {y_max:.2f} in {folder_name} "
                          f"(expected <= {expected_y[1]:.2f}, metadata source={metadata.source})")

        # Log summary
        logger.debug(
            f"Data ranges for {folder_name} ({data_type}): "
            f"x [{x_min:.1f}, {x_max:.1f}] (expected: {expected_x}), "
            f"y [{y_min:.1f}, {y_max:.1f}] (expected: {expected_y})"
        )

        return results
    
    def validate_time_consistency(self, x_data: np.ndarray,
                                folder_name: str,
                                selected_indices: np.ndarray,
                                data_type: str = None) -> None:
        """
        Validate that x vectors are consistent across selected realizations.

        Parameters
        ----------
        x_data : np.ndarray
            X coordinate array
        folder_name : str
            Scenario folder name for error reporting
        selected_indices : np.ndarray
            Indices of selected Monte Carlo realizations
        data_type : str, optional
            Type of data being validated
            
        Raises
        ------
        ValueError
            If time vectors are not consistent
        """
        # Use provided data_type or default to instance data_type
        if data_type is None:
            data_type = self.data_type

        if len(selected_indices) <= 1:
            return

        # Check if all selected x vectors are identical
        reference_x = x_data[:, selected_indices[0]]

        for i, idx in enumerate(selected_indices[1:], 1):
            if not np.allclose(reference_x, x_data[:, idx], rtol=1e-10):
                raise ValueError(
                    f"{data_type}_x vector inconsistency in {folder_name}: "
                    f"realization {selected_indices[0]} vs {idx}"
                )

        logger.debug(f"{data_type}_x consistency validated for {folder_name}")
    
    def sample_realizations(self, n_realizations: int, 
                          folder_name: str) -> np.ndarray:
        """
        Sample realization indices for processing.
        
        Parameters
        ----------
        n_realizations : int
            Total number of available realizations
        folder_name : str
            Scenario folder name for logging
            
        Returns
        -------
        selected_indices : np.ndarray
            Indices of selected realizations
        """
        n_to_sample = min(self.n_curves, n_realizations)
        
        selected_indices = self.rng.choice(
            n_realizations, 
            size=n_to_sample, 
            replace=False
        )
        
        logger.debug(
            f"Sampled {n_to_sample}/{n_realizations} realizations for {folder_name}"
        )
        
        return np.sort(selected_indices)
    
    def export_scenario_data(self, scenario_id: str, replicate: str,
                           x_vector: np.ndarray,
                           y_curves: np.ndarray,
                           data_type: str = None) -> str:
        """
        Export processed data for one scenario to ASCII file.

        Parameters
        ----------
        scenario_id : str
            Scenario identifier (a, b, c, d)
        replicate : str
            Replicate number (1, 2, 3)
        x_vector : np.ndarray
            X coordinates (1D array)
        y_curves : np.ndarray
            Y data (time_points, n_curves)
        data_type : str, optional
            Type of data being exported
            
        Returns
        -------
        output_filename : str
            Name of created output file
        """
        # Use provided data_type or default to instance data_type
        if data_type is None:
            data_type = self.data_type

        # Create output filename
        output_filename = f"scenario_{scenario_id}_{replicate}_{data_type}_timeseries.dat"
        output_path = self.output_dir / output_filename

        # Combine x vector with y curves
        # Shape: (time_points, 1 + n_curves)
        output_data = np.column_stack([x_vector, y_curves])

        # Create header with column names
        n_curves = y_curves.shape[1]
        curve_names = [f"curve_{i+1}" for i in range(n_curves)]
        x_label = "time" if data_type == "nland" else "x"
        header = f"{x_label} " + " ".join(curve_names)
        
        # Export to file
        np.savetxt(
            output_path,
            output_data,
            fmt=f"%.{self.precision}f",
            header=header,
            comments=""  # Disable comment character for header
        )
        
        logger.info(
            f"Exported {output_filename}: "
            f"{output_data.shape[0]} time points, {n_curves} curves"
        )
        
        return output_filename
    
    def generate_combined_timeseries_plot(self, results: List[Dict]) -> str:
        """
        Generate a single PNG plot showing all scenarios in subplots.
        
        Parameters
        ----------
        results : List[Dict]
            List of processing results containing scenario data
            
        Returns
        -------
        str
            Name of the generated PNG file
        """
        # Configure matplotlib for clean output
        plt.style.use('default')
        mpl.rcParams['figure.facecolor'] = 'white'
        mpl.rcParams['axes.facecolor'] = 'white'
        
        # Create figure with subplots (1 row, 4 columns for a, b, c, d scenarios with replicate 2)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.patch.set_facecolor('white')
        # No title (removed per user request)
        
        # Organize results by scenario and replicate
        scenario_data = {}
        for result in results:
            if result.get("success", False):
                key = (result["scenario_id"], result["replicate"])
                scenario_data[key] = result

        # Plot each scenario (single row, 4 columns)
        scenario_names = ['a', 'b', 'c', 'd']
        for col, scenario_id in enumerate(scenario_names):
            ax = axes[col]
            ax.set_facecolor('white')

            key = (scenario_id, '2')  # Only replicate 2
            if key in scenario_data:
                # Load the data file to get the actual time series
                data_file = self.output_dir / scenario_data[key]["output_filename"]
                if data_file.exists():
                    # Load the ASCII data
                    data = np.loadtxt(data_file, skiprows=1)  # Skip header
                    time_vector = data[:, 0]
                    elevation_data = data[:, 1:]

                    # Plot time series with black color
                    n_curves = elevation_data.shape[1]

                    for i in range(n_curves):
                        ax.plot(time_vector, elevation_data[:, i],
                               color='black', alpha=0.6, linewidth=0.8)

                    # Set label for subplot (just lowercase letter)
                    ax.text(0.02, 0.98, scenario_id, transform=ax.transAxes,
                           fontsize=14, fontweight='bold', va='top', ha='left')
            else:
                # No data for this scenario
                ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes,
                       ha='center', va='center', fontsize=14, color='red')
                ax.text(0.02, 0.98, scenario_id, transform=ax.transAxes,
                       fontsize=14, fontweight='bold', va='top', ha='left')

            # Styling for each subplot
            ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.0)
            ax.spines['bottom'].set_linewidth(1.0)

            # Set y-axis range
            ax.set_ylim(20, 45)

            # Labels for all bottom plots and left plot only
            ax.set_xlabel('Time (years)', fontsize=10, fontweight='bold')
            if col == 0:  # Left column only
                ax.set_ylabel('Elevation (m)', fontsize=10, fontweight='bold')
        
        # Adjust layout (no title, so full height available)
        plt.tight_layout()
        plt.subplots_adjust(wspace=0.15)
        
        # Save PNG with data_type in filename
        png_filename = f"plot_{self.data_type}_timeseries.png"
        png_path = self.output_dir / png_filename
        
        plt.savefig(png_path, dpi=300, bbox_inches='tight',
                   facecolor='white', edgecolor='none', transparent=False)
        plt.close()  # Close figure to free memory
        
        logger.info(f"Generated combined plot: {png_filename}")
        return png_filename
    
    def process_scenario(self, scenario_id: str, replicate: str,
                        folder_name: str, data_type: str = None) -> Dict:
        """
        Process a single scenario completely.

        Parameters
        ----------
        scenario_id : str
            Scenario identifier (a, b, c, d)
        replicate : str
            Replicate number (1, 2, 3)
        folder_name : str
            Name of the simulation folder
        data_type : str, optional
            Type of data to process
            
        Returns
        -------
        result_info : dict
            Processing results and statistics
        """
        # Use provided data_type or default to instance data_type
        if data_type is None:
            data_type = self.data_type

        logger.info(f"Processing scenario {scenario_id}-{replicate} ({folder_name}) with {data_type} data")

        try:
            # Load data
            x_data, y_data = self.load_scenario_data(folder_name, data_type)

            # Validate data
            self.validate_data(x_data, y_data, folder_name, data_type)

            # Sample realizations
            time_points, n_realizations = x_data.shape
            selected_indices = self.sample_realizations(n_realizations, folder_name)

            # Validate time consistency
            self.validate_time_consistency(x_data, folder_name, selected_indices, data_type)

            # Extract x vector (use first selected realization)
            x_vector = x_data[:, selected_indices[0]].copy()

            # Extract y curves for selected realizations
            y_curves = y_data[:, selected_indices].copy()

            # Export data
            output_filename = self.export_scenario_data(
                scenario_id, replicate, x_vector, y_curves, data_type
            )
            
            # Store data for combined plotting later
            
            # Collect statistics
            result_info = {
                "scenario_id": scenario_id,
                "replicate": replicate,
                "folder_name": folder_name,
                "data_type": data_type,
                "output_filename": output_filename,
                "time_points": time_points,
                "total_realizations": n_realizations,
                "sampled_realizations": len(selected_indices),
                "x_range": (float(x_vector.min()), float(x_vector.max())),
                "y_range": (float(y_curves.min()), float(y_curves.max())),
                "success": True,
                "error": None
            }
            
            logger.info(f"Successfully processed {scenario_id}-{replicate}")
            
        except Exception as e:
            logger.error(f"Error processing {scenario_id}-{replicate} ({data_type}): {str(e)}")
            result_info = {
                "scenario_id": scenario_id,
                "replicate": replicate,
                "folder_name": folder_name,
                "data_type": data_type,
                "success": False,
                "error": str(e)
            }
        
        return result_info
    
    def generate_metadata(self, results: List[Dict]) -> None:
        """
        Generate metadata file documenting the export process.
        
        Parameters
        ----------
        results : List[Dict]
            Processing results for all scenarios
        """
        metadata_path = self.output_dir / "metadata.txt"
        
        with open(metadata_path, 'w') as f:
            f.write("Stratigraphic Front Data Export Metadata\n")
            f.write("=" * 45 + "\n\n")
            
            # Export parameters
            f.write("Export Parameters:\n")
            f.write(f"  Export timestamp: {datetime.datetime.now()}\n")
            f.write(f"  Storage directory: {self.storage_dir}\n")
            f.write(f"  Data type: {self.data_type}\n")
            f.write(f"  Curves per scenario: {self.n_curves}\n")
            f.write(f"  Random seed: {self.random_seed}\n")
            f.write(f"  Output precision: {self.precision} decimal places\n")
            f.write(f"  Total scenarios: {len(self.scenarios)}\n\n")
            
            # Processing results
            successful = [r for r in results if r.get("success", False)]
            failed = [r for r in results if not r.get("success", False)]
            
            f.write(f"Processing Summary:\n")
            f.write(f"  Successful: {len(successful)}/{len(results)} scenarios\n")
            f.write(f"  Failed: {len(failed)}/{len(results)} scenarios\n\n")
            
            if failed:
                f.write("Failed Scenarios:\n")
                for result in failed:
                    f.write(f"  {result['scenario_id']}-{result['replicate']} "
                           f"({result['folder_name']}): {result['error']}\n")
                f.write("\n")
            
            # Successful scenarios details
            if successful:
                f.write("Successful Scenarios:\n")
                for result in successful:
                    f.write(f"  {result['scenario_id']}-{result['replicate']} "
                           f"({result['folder_name']}) - {result['data_type']} data:\n")
                    f.write(f"    Output file: {result['output_filename']}\n")
                    f.write(f"    Time points: {result['time_points']}\n")
                    f.write(f"    Realizations: {result['sampled_realizations']}"
                           f"/{result['total_realizations']}\n")
                    x_min, x_max = result['x_range']
                    y_min, y_max = result['y_range']
                    f.write(f"    X range: [{x_min:.1f}, {x_max:.1f}]\n")
                    f.write(f"    Y range: [{y_min:.1f}, {y_max:.1f}]\n")
                    f.write("\n")
        
        logger.info(f"Generated metadata file: {metadata_path.name}")
    
    def process_all_scenarios(self) -> List[Dict]:
        """
        Process all scenarios and export data.

        Returns
        -------
        results : List[Dict]
            Processing results for all scenarios
        """
        logger.info(f"Starting processing of all scenarios with data_type: {self.data_type}")

        results = []

        # Determine which data types to process
        if self.data_type == "both":
            data_types_to_process = ["nland", "land"]
        else:
            data_types_to_process = [self.data_type]

        for scenario_id, replicate, folder_name in self.scenarios:
            for data_type in data_types_to_process:
                result = self.process_scenario(scenario_id, replicate, folder_name, data_type)
                results.append(result)
        
        # Generate metadata
        self.generate_metadata(results)
        
        # Generate combined timeseries plot(s)
        if self.data_type == "both":
            # Generate separate plots for each data type
            for data_type in ["nland", "land"]:
                data_type_results = [r for r in results if r.get("data_type") == data_type and r.get("success", False)]
                if data_type_results:
                    # Temporarily change data_type for plot filename
                    original_data_type = self.data_type
                    self.data_type = data_type
                    self.generate_combined_timeseries_plot(data_type_results)
                    self.data_type = original_data_type
        else:
            self.generate_combined_timeseries_plot(results)
        
        # Summary logging
        successful = sum(1 for r in results if r.get("success", False))
        logger.info(f"Processing complete: {successful}/{len(results)} scenarios successful")
        
        return results


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Process stratigraphic front data from Monte Carlo simulations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process with default scenarios
  %(prog)s --data-type nland

  # Add nested folders from a parent run directory
  %(prog)s --parent-folder run_eq03_110 --include-folders test_a001_2 test_b001_2

  # Add folders with explicit metadata (scenario:replicate:path)
  %(prog)s --include-folders "a:2:run_eq03_110/test_a001_2" "b:2:run_eq03_110/test_b001_2"

  # Replace defaults with new folders only
  %(prog)s --replace-defaults --parent-folder run_eq03_110 --include-folders test_a001_2

  # List available folders
  %(prog)s --list-available

Folder Specification Formats:
  - Auto-parse: "test_a001_2" (extracts scenario=a, replicate=2)
  - Explicit:   "a:2:run_eq03_110/test_a001_2"
  - Nested:     --parent-folder run_eq03_110 --include-folders test_a001_2
        """.strip()
    )

    # Data processing options
    parser.add_argument(
        "--data-type",
        choices=["nland", "land", "both"],
        default="nland",
        help="Type of data to process (default: %(default)s)"
    )

    parser.add_argument(
        "--storage-dir",
        default="/mnt/rwsyna/syndata/stochastic_strati",
        help="Root directory containing simulation outputs (default: %(default)s)"
    )

    parser.add_argument(
        "--output-dir",
        default="data",
        help="Output directory name (default: %(default)s)"
    )

    parser.add_argument(
        "--n-curves",
        type=int,
        default=100,
        help="Number of curves to sample per scenario (default: %(default)s)"
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling (default: %(default)s)"
    )

    parser.add_argument(
        "--precision",
        type=int,
        default=8,
        help="Number of decimal places in output files (default: %(default)s)"
    )

    # Folder configuration options (NEW)
    parser.add_argument(
        "--include-folders",
        nargs="+",
        metavar="FOLDER",
        help="Additional folders to process. Can be folder names (auto-parsed) "
             "or explicit 'scenario:replicate:path' format"
    )

    parser.add_argument(
        "--parent-folder",
        metavar="PARENT",
        help="Parent folder prefix for nested scenarios (e.g., 'run_eq03_110')"
    )

    parser.add_argument(
        "--replace-defaults",
        action="store_true",
        help="Replace default scenarios instead of appending"
    )

    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip validation of folder existence and data files"
    )

    parser.add_argument(
        "--list-available",
        action="store_true",
        help="List available folders in storage directory and exit"
    )

    return parser.parse_args()


def main():
    """Main function to run the data processing."""
    try:
        # Parse command line arguments
        args = parse_arguments()

        # Handle --list-available option
        if args.list_available:
            list_available_folders(args.storage_dir)
            return

        # Build additional scenarios list from --include-folders
        additional_scenarios = []

        if args.include_folders:
            for folder_spec in args.include_folders:
                try:
                    scenario_tuple = parse_folder_spec(folder_spec, args.parent_folder)
                    additional_scenarios.append(scenario_tuple)
                    logger.debug(f"Parsed folder spec: {folder_spec} -> {scenario_tuple}")
                except ValueError as e:
                    logger.error(f"Invalid folder specification: {e}")
                    sys.exit(1)

        # Validate folders if requested (default behavior)
        if additional_scenarios and not args.no_validate:
            storage_path = Path(args.storage_dir)
            data_type_to_check = "nland" if args.data_type != "land" else "land"
            for scenario_id, replicate, folder_path in additional_scenarios:
                if not validate_folder_exists(storage_path, folder_path, data_type_to_check):
                    logger.error(f"Folder validation failed: {folder_path}")
                    logger.error(f"  Expected: {storage_path / folder_path / 'data' / f'{data_type_to_check}_x.npy'}")
                    logger.error("Use --no-validate to skip this check")
                    sys.exit(1)
                logger.debug(f"Validated folder: {folder_path}")

        # Initialize processor with arguments
        processor = StratigraphicFrontProcessor(
            storage_dir=args.storage_dir,
            output_dir=args.output_dir,
            n_curves=args.n_curves,
            random_seed=args.random_seed,
            precision=args.precision,
            data_type=args.data_type,
            additional_scenarios=additional_scenarios if additional_scenarios else None,
            replace_defaults=args.replace_defaults
        )

        # Process all scenarios
        results = processor.process_all_scenarios()

        # Check if any processing failed
        failed_count = sum(1 for r in results if not r.get("success", False))
        if failed_count > 0:
            logger.warning(f"{failed_count} scenarios failed processing")
            sys.exit(1)
        else:
            logger.info("All scenarios processed successfully")

    except Exception as e:
        logger.error(f"Fatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
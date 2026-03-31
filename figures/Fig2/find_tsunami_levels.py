#!/usr/bin/env python3
"""
Plot 100 random stratigraphic columns from a given data folder, focusing on the 0-2m elevation range.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import os
import argparse
import random
from pathlib import Path

# Configuration for plotting
COL_DICT = {1: "red", 2: "blue", 3: "green", 4: "chocolate", 5: "yellow"}
LABELS = np.array(["Soil", "Upper Marsh", "Marsh", "Mud", "Sand"])
CMAP = ListedColormap([COL_DICT[k] for k in sorted(COL_DICT)])
NORM = BoundaryNorm(np.arange(0.5, 6.5, 1), CMAP.N)

def load_strati_data(data_dir):
    """Load stratigraphic data from .npy files in the specified directory."""
    sx_file = os.path.join(data_dir, 'strati_x.npy')
    sy_file = os.path.join(data_dir, 'strati_y.npy')
    
    if not (os.path.exists(sx_file) and os.path.exists(sy_file)):
        print(f"Error: strati_x.npy or strati_y.npy not found in {data_dir}")
        return None, None
    
    try:
        strati_x = np.load(sx_file, mmap_mode='r')
        strati_y = np.load(sy_file, mmap_mode='r')
        return strati_x, strati_y
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None

def plot_random_columns(strati_x, strati_y, title, output_file, num_columns=200):
    """
    Plot a specified number of random stratigraphic columns, focusing on the 0-2m elevation range.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))  # Adjusted for multiple columns

    # Ensure we don't try to select more columns than available
    available_columns = strati_y.shape[1]
    if num_columns > available_columns:
        num_columns = available_columns

    # Randomly select column indices
    column_indices = random.sample(range(available_columns), num_columns)
    
    # Parameters for column visualization
    bar_width = 0.01
    gap = 0.0
    
    edge_pos = np.arange(num_columns + 1) * (bar_width + gap)

    for i, col_index in enumerate(column_indices):
        sx_col = strati_x[:, col_index]
        sy_col = strati_y[:, col_index]

        x_left, x_right = edge_pos[i], edge_pos[i+1]
        X_edges = np.tile([x_left, x_right], (len(sx_col) + 1, 1))
        
        centres = sx_col
        if len(centres) > 1:
            dz = np.diff(centres)
            dz_first = dz[0]
            dz_last = dz[-1]
        else:
            dz_first = dz_last = 0.1
            dz = np.array([])
        
        y_vec = np.concatenate(([centres[0] - dz_first/2],
                                centres[:-1] + dz/2 if len(dz) > 0 else [],
                                [centres[-1] + dz_last/2]))
        Y_edges = np.tile(y_vec[:, None], (1, 2))
        
        Z_col = sy_col[:, None]
        
        ax.pcolormesh(X_edges, Y_edges, Z_col, cmap=CMAP, norm=NORM, shading='flat')

    # Set plot properties
    ax.set_xlabel('Column Index')
    ax.set_ylabel('Elevation (m)')
    ax.set_title(title, fontsize=12)
    ax.set_xlim(edge_pos[0], edge_pos[-1])
    ax.set_ylim(0, 2)  # Focus on the 0-2m range
    ax.set_xticks([])

    # Add horizontal lines and shaded region
    ax.axhspan(0.15, 0.35, facecolor='black', alpha=0.4)
    ax.axhspan(0.60, 0.80, facecolor='black', alpha=0.4)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to: {output_file}")
    return True

def main():
    """Main function to plot 100 random columns from a specified directory."""
    parser = argparse.ArgumentParser(description="Plot 100 random stratigraphic columns from a data folder.")
    parser.add_argument("input_dir", help="Input folder containing strati_x.npy and strati_y.npy (e.g., test_d002_1)")
    args = parser.parse_args()
    
    data_dir = os.path.join(args.input_dir, "data")

    if not os.path.isdir(data_dir):
        if os.path.basename(args.input_dir) == "data" and os.path.isdir(args.input_dir):
            data_dir = args.input_dir
        else:
            print(f"Error: 'data' subdirectory not found in {args.input_dir}")
            return

    strati_x, strati_y = load_strati_data(data_dir)
    
    if strati_x is None or strati_y is None:
        return
    
    dir_name = os.path.basename(os.path.abspath(args.input_dir))
    output_dir = "column_plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_file = os.path.join(output_dir, f"{dir_name}_100_random_columns_0_2m.png")
    
    plot_random_columns(strati_x, strati_y, f"100 Random Columns from {dir_name}", output_file)

if __name__ == "__main__":
    main()
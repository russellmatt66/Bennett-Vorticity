import sys
import pathlib
# ensure project root is on sys.path so the sibling `modules` package is importable
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np

from modules import constants as cnst
from modules import cubic_pureflow_module as cpfm

import matplotlib.pyplot as plt

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "experimental_data" / "general_fusion_2025"
COLUMN_NAMES = ["LCFS / a", "J_phi (MA / m^2)"]

general_fusion_2025_data = {
    csv_path.stem: pd.read_csv(csv_path, header=None, names=COLUMN_NAMES)
    for csv_path in sorted(DATA_DIR.glob("*.csv"))
}


def extract_toroidal_current_points(data_dict):
    """
    Extract base and edge points of toroidal current density for each shot.
    
    For each shot, captures:
    - edge_point: row with maximum J_phi (current density)
    - front_base: row with furthest LCFS (maximum LCFS / a)
    - wake_base: row with closest LCFS (minimum LCFS / a)
    
    Parameters
    ----------
    data_dict : dict
        Dictionary of shot names to DataFrames with LCFS/a and J_phi columns
    
    Returns
    -------
    dict of dicts
        Structure: {shot_name: {'edge_point': row, 'front_base': row, 'wake_base': row}}
    """
    current_points = {}
    
    for shot_name, df in data_dict.items():
        # Edge point: maximum current density
        edge_idx = df["J_phi (MA / m^2)"].idxmax()
        edge_point = df.loc[edge_idx]
        
        # Front base: furthest LCFS (maximum LCFS / a)
        front_idx = df["LCFS / a"].idxmax()
        front_base = df.loc[front_idx]
        
        # Wake base: closest LCFS (minimum LCFS / a)
        wake_idx = df["LCFS / a"].idxmin()
        wake_base = df.loc[wake_idx]
        
        current_points[shot_name] = {
            'edge_point': edge_point.to_dict(),
            'front_base': front_base.to_dict(),
            'wake_base': wake_base.to_dict(),
        }
    
    return current_points


# Extract current density points for all shots
toroidal_current_points = extract_toroidal_current_points(general_fusion_2025_data)

# Minor radius, a, is given as a range
a_min = 0.3
a_max = 0.4
num_a = 10
a_vec = np.linspace(a_min, a_max, num_a)

n0_min = 2e19
n0_max = 6e19
num_n0 = 10
n0_vec = np.linspace(n0_min, n0_max, num_n0)

Tp_min = 100 * cnst.eV_to_K
Tp_max = 500 * cnst.eV_to_K
num_Tp = 10
Tp_vec = np.linspace(Tp_min, Tp_max, num_Tp)


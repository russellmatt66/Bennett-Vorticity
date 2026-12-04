'''
Modelling of Figure 10 data with Bennett-Shumlak-Hartman vortices
'''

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
COLUMN_NAMES = ["r / a", "J_phi (MA / m^2)"]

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
        front_idx = df["r / a"].idxmax()
        front_base = df.loc[front_idx]
        
        # Wake base: closest LCFS (minimum LCFS / a)
        wake_idx = df["r / a"].idxmin()
        wake_base = df.loc[wake_idx]
        
        current_points[shot_name] = {
            'edge_point': edge_point.to_dict(),
            'front_base': front_base.to_dict(),
            'wake_base': wake_base.to_dict(),
        }
    
    return current_points


# Extract current density points for all shots
toroidal_current_points = extract_toroidal_current_points(general_fusion_2025_data)

print(toroidal_current_points)

# Minor radius, a, is given as a range
a_min = 0.3
a_max = 0.4
num_a = 10
a_vec = np.linspace(a_min, a_max, num_a)

n0_min = 2e19
n0_max = 6e19
num_n0 = 10
n0_vec = np.linspace(n0_min, n0_max, num_n0)

# Te ~ Ti = 100 - 500 eV Tancetti 2025 Table 1.
Tp_min = 200 * cnst.eV_to_K
Tp_max = 1000 * cnst.eV_to_K
num_Tp = 10
Tp_vec = np.linspace(Tp_min, Tp_max, num_Tp)

num_r = 1000
radial_col, current_col = COLUMN_NAMES

lowest_front_rrmse_dict = {}
num_accepted_front_roots_dict = {}

lowest_wake_rrmse_dict = {}
num_accepted_wake_roots_dict = {}

front_threshold_Tp_dict = {}
wake_threshold_Tp_dict = {}

front_best_soln_dict = {}
front_all_soln_dict = {}

wake_best_soln_dict = {}
wake_all_soln_dict = {}

for shot_name, points in toroidal_current_points.items():
    accepted_front_roots = 0
    accepted_wake_roots = 0

    edge_point = points["edge_point"]
    front_base = points["front_base"]
    wake_base = points["wake_base"]

    data = general_fusion_2025_data[shot_name].sort_values('r / a')

    x_front_base = front_base[radial_col]
    x_edge = edge_point[radial_col]
    x_wake_base = wake_base[radial_col]

    front_data = data.loc[data[radial_col].between(x_edge, x_front_base)] 
    x_front_data = front_data[radial_col].to_numpy()
    j_front_data = front_data[current_col].to_numpy()
    
    wake_data = data.loc[data[radial_col].between(x_wake_base, x_edge)]
    x_wake_data = wake_data[radial_col].to_numpy()
    j_wake_data = wake_data[current_col].to_numpy()

    j_edge = 1e6 * edge_point[current_col] # MA / m^2 -> A / m^2
    j_core_front = 1e6 * front_base[current_col] # " "
    j_core_wake = 1e6 * wake_base[current_col] # " "

    lowest_front_rrmse = np.inf
    lowest_wake_rrmse = np.inf

    # The minimum edge temperature needed for this to admit a valid positive bulk root (real + non-negative)
    rp_front_min = a_min * (x_front_base - x_edge)
    Tp_threshold_front = 16 * cnst.mu0 * rp_front_min**2 * (j_edge - j_core_front)**2 / (27 * cnst.kB * n0_max)         
    front_threshold_Tp_dict[shot_name] = Tp_threshold_front 

    rp_wake_min = a_min * (x_edge - x_wake_base)
    Tp_threshold_wake = 16 * cnst.mu0 * rp_wake_min**2 * (j_edge - j_core_wake)**2 / (27 * cnst.kB * n0_max)         
    wake_threshold_Tp_dict[shot_name] = Tp_threshold_wake 
    
    for minor_radius in a_vec:
        rp_front = minor_radius * (x_front_base - x_edge)
        rp_wake = minor_radius * (edge_point[radial_col] - wake_base[radial_col])

        r_front = np.linspace(0, rp_front, num_r)
        r_front_data = minor_radius * (x_front_base - x_front_data)

        r_wake = np.linspace(0, rp_wake, num_r)
        r_wake_data = minor_radius * (x_wake_data - x_wake_base)

        for n0 in n0_vec:

            u0_front = j_core_front / (cnst.q_e * n0)
            u0_wake = j_core_wake / (cnst.q_e * n0)  
            uedge = j_edge / (cnst.q_e * n0)

            for Tp in Tp_vec: 
                uz0_front_roots = cpfm.root_solve_chi2_posbulk(
                    uedge, u0_front, n0, rp_front, Tp
                )
                for root in uz0_front_roots:
                    if not np.isfinite(root) or abs(root.imag) > 1e-6:
                        continue
                    uz0 = root.real
                    if uz0 <= 0:
                        continue
                    C_front = cpfm.cbt(n0, uz0, rp_front, Tp)
                    u_front_soln = cpfm.uz_chi2cubic_posbulk(C_front, uz0, u0_front, r_front)
                    j_front_soln = cnst.q_e * n0 * u_front_soln / 1e6 # -> MA / m^2
                    j_front_interp = np.interp(r_front_data, r_front, j_front_soln)
                    rmse_front = np.sqrt(np.mean((j_front_interp - j_front_data) ** 2))
                    rrmse_front_pct = 100 * rmse_front / np.ptp(j_front_data)
                    accepted_front_roots += 1
                    front_solution = {                            
                            "minor_radius_m": minor_radius,
                            "rp_m": rp_front,
                            "num_r": num_r,
                            "n0_m3": n0,
                            "Tp_K": Tp,
                            "u0_m_s": u0_front,
                            "uz0_m_s": uz0,
                            "C_m": C_front,
                            "x_base": x_front_base,  # r / a at the front base
                            "rrmse_pct": rrmse_front_pct,
                            }
                    front_all_soln_dict.setdefault(shot_name, []).append(front_solution)
                    if rrmse_front_pct < lowest_front_rrmse:
                        lowest_front_rrmse = rrmse_front_pct
                        front_best_soln_dict.setdefault(shot_name, []).append(front_solution)

                uz0_wake_roots = cpfm.root_solve_chi2_posbulk(
                    uedge, u0_wake, n0, rp_wake, Tp
                )
                for root in uz0_wake_roots:
                    if not np.isfinite(root) or abs(root.imag) > 1e-6:
                        continue
                    uz0 = root.real
                    if uz0 <= 0:
                        continue
                    C_wake = cpfm.cbt(n0, uz0, rp_wake, Tp)
                    u_wake_soln = cpfm.uz_chi2cubic_posbulk(C_wake, uz0, u0_wake, r_wake)
                    j_wake_soln = cnst.q_e * n0 * u_wake_soln / 1e6
                    j_wake_interp = np.interp(r_wake_data, r_wake, j_wake_soln)
                    rmse_wake = np.sqrt(np.mean((j_wake_interp - j_wake_data)**2))
                    rrmse_wake_pct = 100 * rmse_wake / np.ptp(j_wake_data)
                    accepted_wake_roots += 1
                    wake_solution = {                            
                            "minor_radius_m": minor_radius,
                            "rp_m": rp_wake,
                            "num_r": num_r,
                            "n0_m3": n0,
                            "Tp_K": Tp,
                            "u0_m_s": u0_wake,
                            "uz0_m_s": uz0,
                            "C_m": C_wake,
                            "x_base": x_wake_base,  # r / a at the front base
                            "rrmse_pct": rrmse_wake_pct,
                            }
                    wake_all_soln_dict.setdefault(shot_name, []).append(wake_solution)
                    if rrmse_wake_pct < lowest_wake_rrmse:
                        lowest_wake_rrmse = rrmse_wake_pct
                        wake_best_soln_dict.setdefault(shot_name, []).append(wake_solution)

    lowest_front_rrmse_dict[shot_name] = lowest_front_rrmse
    num_accepted_front_roots_dict[shot_name] = accepted_front_roots
    lowest_wake_rrmse_dict[shot_name] = lowest_wake_rrmse
    num_accepted_wake_roots_dict[shot_name] = accepted_wake_roots

for shot_name, lowest_rrmse in lowest_front_rrmse_dict.items():
    print(f"Lowest rrmse for front sweep to shot {shot_name} is {lowest_rrmse}")

for shot_name, accepted_front_roots in num_accepted_front_roots_dict.items():
    print(f"Number of front roots that were real and positive for shot: {shot_name} is {accepted_front_roots}")

for shot_name, Tp_threshold_front in front_threshold_Tp_dict.items():
    print(f"Threshold front Tp for shot: {shot_name} is {Tp_threshold_front * cnst.K_to_eV} [eV]")

for shot_name, lowest_rrmse in lowest_wake_rrmse_dict.items():
    print(f"Lowest rrmse for wake sweep to shot {shot_name} is {lowest_rrmse}")

for shot_name, accepted_wake_roots in num_accepted_wake_roots_dict.items():
    print(f"Number of wake roots that were real and positive for shot: {shot_name} is {accepted_front_roots}")

for shot_name, Tp_threshold_wake in wake_threshold_Tp_dict.items():
    print(f"Threshold wake Tp for  shot: {shot_name} is {Tp_threshold_front * cnst.K_to_eV} [eV]")

SOLN_DIR = pathlib.Path(__file__).resolve().parents[2] / "analytic_fits" / "general_fusion_2025"
SOLN_DIR.mkdir(parents=True, exist_ok=True)

front_best_path = SOLN_DIR / "front_best_solns.csv"
front_all_path = SOLN_DIR / "front_all_solns.csv"
wake_best_path = SOLN_DIR / "wake_best_solns.csv"
wake_all_path = SOLN_DIR / "wake_all_solns.csv"

print(f"Saving best front solutions...")
front_best_soln_df = pd.DataFrame([
    {"shot_name": shot_name, **solution}
    for shot_name, solutions in front_best_soln_dict.items()
    for solution in solutions
])
front_best_soln_df.to_csv(front_best_path, mode="w", index=False)
print(f"Best front solutions saved to: {front_best_path}")

print(f"Saving all front solutions...")
front_all_soln_df = pd.DataFrame([
    {"shot_name": shot_name, **solution}
    for shot_name, solutions in front_all_soln_dict.items()
    for solution in solutions
])
front_all_soln_df.to_csv(front_all_path, mode="w", index=False)
print(f"Best front solutions saved to: {front_all_path}")

print(f"Saving best wake solutions...")
wake_best_soln_df = pd.DataFrame([
    {"shot_name": shot_name, **solution}
    for shot_name, solutions in wake_best_soln_dict.items()
    for solution in solutions
])
wake_best_soln_df.to_csv(wake_best_path, mode="w", index=False)
print(f"Wake solutions saved to: {wake_best_path}")

print(f"Saving all wake solutions...")
wake_all_soln_df = pd.DataFrame([
    {"shot_name": shot_name, **solution}
    for shot_name, solutions in wake_all_soln_dict.items()
    for solution in solutions
])
wake_all_soln_df.to_csv(wake_all_path, mode="w", index=False)
print(f"Wake solutions saved to: {wake_all_path}")

print(f"Saving sweep metadata")
num_grid_points = len(a_vec) * len(n0_vec) * len(Tp_vec)

sweep_metadata = {
    "sweep_dimensions": 3,
    "grid_shape": f"{len(a_vec)}x{len(n0_vec)}x{len(Tp_vec)}",
    "grid_points_per_shot_per_region": num_grid_points,
    "num_shots": len(toroidal_current_points),
    "regions": "front,wake",
    "num_r": num_r,
    "a_min_m": np.min(a_vec),
    "a_max_m": np.max(a_vec),
    "num_a": len(a_vec),
    "n0_min_m3": np.min(n0_vec),
    "n0_max_m3": np.max(n0_vec),
    "num_n0": len(n0_vec),
    "Tp_min_eV": np.min(Tp_vec) / cnst.eV_to_K,
    "Tp_max_eV": np.max(Tp_vec) / cnst.eV_to_K,
    "num_Tp": len(Tp_vec),
    "Tp_definition": "total edge temperature (Te + Ti)",
    "root_filter": "finite, abs(imag) <= 1e-6, real > 0",
    "fit_metric": "100 * RMSE / regional experimental current range",
}

metadata_path = SOLN_DIR / "sweep_metadata.csv"
pd.DataFrame([sweep_metadata]).to_csv(metadata_path, mode="w", index=False)
print(f"Sweep metadata saved to: {metadata_path}")
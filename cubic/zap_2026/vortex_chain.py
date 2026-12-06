"""
Construct a chain of vortices using the experimental data from Kube et. al (2026)
https://www.researchgate.net/publication/416699323_Measurement_of_sheared_flow_coincident_with_a_stable_long-lived_plasma_in_the_FuZE-Q_Z-pinch_device/link/6adbef04ed328b4b481fac68/download
"""

from contextlib import redirect_stdout
from io import StringIO
from math import isfinite
from pathlib import Path
import re
import sys

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from modules import constants as cnst
from modules import cubic_pureflow_module as cpfm


DATA_DIR = REPO_ROOT / "experimental_data" / "zap_2026"
N0_M3 = 8e22
TP_EV = 40
TP_SWEEP_EV = range(40, 101)
CHAIN_DIR = REPO_ROOT / "analytic_fits" / "zap_2026" / "vortex_chain_fits"


def load_axial_velocity_profiles(data_dir: Path = DATA_DIR) -> dict[int, pd.DataFrame]:
    """Read Kube et al. Fig. 5 profiles keyed by diagnostic time in microseconds.

    Each DataFrame has columns x_m and uz_m_s in source row order.
    Input CSVs are headerless and use mm and km/s.
    """
    profiles = {}
    for path in sorted(data_dir.glob("uz_*us.csv")):
        match = re.fullmatch(r"uz_([0-9]+)us\.csv", path.name)
        if match is None:
            raise ValueError(f"Unexpected axial-velocity filename: {path.name}")
        time_us = int(match[1])
        if time_us in profiles:
            raise ValueError(f"Duplicate axial-velocity profile at {time_us} µs: {path}")

        samples = pd.read_csv(path, header=None, dtype=float)
        if (
            samples.empty
            or samples.shape[1] != 2
            or samples.isna().any().any()
            or samples.isin([float("inf"), float("-inf")]).any().any()
        ):
            raise ValueError(f"Expected two finite numeric columns in {path}")

        samples.columns = ["x_m", "uz_m_s"]
        samples["x_m"] *= 1e-3
        samples["uz_m_s"] *= 1e3
        profiles[time_us] = samples

    if not profiles:
        raise FileNotFoundError(f"No uz_*us.csv profiles found in {data_dir}")
    return dict(sorted(profiles.items()))


def create_vortex_chains(
    profiles: dict[int, pd.DataFrame], tp_ev: float = TP_EV
) -> dict[int, list[dict]]:
    """Return left-to-right cells and their real, positive cubic vortex roots.

    Flat cells have a constant velocity. Nonflat cells with no physical root
    remain in the chain with an empty solutions list.
    """
    chain_dict = {}
    tp_K = tp_ev * cnst.eV_to_K

    for time_us, profile in profiles.items():
        samples = profile.sort_values("x_m")[["x_m", "uz_m_s"]]
        if samples["x_m"].duplicated().any():
            raise ValueError(f"Duplicate transverse positions in the {time_us} µs profile")

        cells = []
        points = list(samples.itertuples(index=False, name=None))
        for cell_index, (left, right) in enumerate(zip(points, points[1:])):
            x_left, u0 = left
            x_right, uedge = right
            rp = x_right - x_left
            solutions = []

            if uedge == u0:
                bulkflow = "flat"
            else:
                if uedge > u0:
                    bulkflow = "positive"
                    solve_roots = cpfm.root_solve_chi2_posbulk
                else:
                    bulkflow = "negative"
                    solve_roots = cpfm.root_solve_chi2_negbulk

                roots = solve_roots(uedge, u0, N0_M3, rp, tp_K)
                for root in sorted(roots, key=lambda root: root.real):
                    if abs(root.imag) <= 1e-6 and isfinite(root.real) and root.real > 0:
                        uz0 = float(root.real)
                        solutions.append({
                            "uz0_m_s": uz0,
                            "C_m": float(cpfm.cbt(N0_M3, uz0, rp, tp_K)),
                        })

            cells.append({
                "cell_index": cell_index,
                "x_left_m": x_left,
                "x_right_m": x_right,
                "rp_m": rp,
                "u0_m_s": u0,
                "uedge_m_s": uedge,
                "bulkflow": bulkflow,
                "solutions": solutions,
            })

        chain_dict[time_us] = cells

    return chain_dict


def save_chains(chain_dict: dict[int, dict[int, list[dict]]], path: Path = CHAIN_DIR) -> None:
    """Save one CSV per diagnostic time, with one row per root or unsolved cell."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    columns = [
        "time_us", "Tp_eV", "n0_m3", "cell_index", "x_left_m", "x_right_m",
        "rp_m", "u0_m_s", "uedge_m_s", "bulkflow", "status", "root_index",
        "uz0_m_s", "C_m",
    ]
    for time_us, temperature_chains in chain_dict.items():
        rows = []
        for tp_ev, cells in temperature_chains.items():
            for cell in cells:
                cell_fields = {key: value for key, value in cell.items() if key != "solutions"}
                row = dict(time_us=time_us, Tp_eV=tp_ev, n0_m3=N0_M3, **cell_fields)
                if cell["solutions"]:
                    for root_index, solution in enumerate(cell["solutions"]):
                        rows.append(dict(row, status="solved", root_index=root_index, **solution))
                else:
                    status = "flat" if cell["bulkflow"] == "flat" else "no_real_root"
                    rows.append(dict(row, status=status))

        pd.DataFrame(rows, columns=columns).to_csv(
            path / f"uz_{time_us}us.csv", index=False
        )


if __name__ == "__main__":
    profiles = load_axial_velocity_profiles()
    sweep = {time_us: {} for time_us in profiles}
    for tp_ev in TP_SWEEP_EV:
        # cpfm prints raw quartic roots for every cell.
        with redirect_stdout(StringIO()):
            chains = create_vortex_chains(profiles, tp_ev)
        for time_us, cells in chains.items():
            sweep[time_us][tp_ev] = cells

    save_chains(sweep)
    for time_us, temperature_chains in sweep.items():
        solved_counts = [
            sum(bool(cell["solutions"]) for cell in temperature_chains[tp_ev])
            for tp_ev in (TP_SWEEP_EV[0], TP_SWEEP_EV[-1])
        ]
        print(f"{time_us:3d} µs  {solved_counts[0]} → {solved_counts[1]} solved cells")
    print(f"Saved {len(sweep)} profiles across {len(TP_SWEEP_EV)} temperatures to {CHAIN_DIR}")
"""
Plot the FuZE-Q axial-velocity sweeps by cell-local root index.
"""
import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

if __package__:
    from .vortex_chain import CHAIN_DIR, REPO_ROOT, cpfm, load_axial_velocity_profiles
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from cubic.zap_2026.vortex_chain import (
        CHAIN_DIR,
        REPO_ROOT,
        cpfm,
        load_axial_velocity_profiles,
    )


FIGURE_DIR = REPO_ROOT / "figures" / "zap_2026"


def plot_profile(time_us: int, measured: pd.DataFrame, sweep: pd.DataFrame):
    """Draw each solved cell and temperature in the panel for its root."""
    solved = sweep.loc[sweep["status"].eq("solved")]
    groups = list(solved.groupby("root_index", sort=True))
    panel_count = max(1, len(groups))

    fig, axes = plt.subplots(
        1,
        panel_count,
        figsize=(5.3 * panel_count, 4.1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    panels = axes[0]
    norm = Normalize(sweep["Tp_eV"].min(), sweep["Tp_eV"].max())
    models = {
        "positive": cpfm.uz_chi2cubic_posbulk,
        "negative": cpfm.uz_chi2cubic_negbulk,
    }

    for axis, (root_index, rows) in zip(panels, groups):
        segments = []
        for row in rows.itertuples(index=False):
            r = np.linspace(0, row.rp_m, 100)
            velocity = models[row.bulkflow](
                row.C_m, row.uz0_m_s, row.u0_m_s, r
            )
            x_mm = (row.x_left_m + r) * 1e3
            uz_km_s = velocity * 1e-3
            segments.append(np.column_stack((x_mm, uz_km_s)))

        curves = LineCollection(
            segments, cmap="viridis", norm=norm, linewidths=0.8
        )
        curves.set_array(rows["Tp_eV"].to_numpy())
        axis.add_collection(curves)
        axis.autoscale_view()
        axis.set_title(f"Root {int(root_index) + 1}")

    if groups:
        fig.colorbar(
            curves,
            ax=panels.tolist(),
            label=r"Total edge temperature $T_p$ (eV)",
        )
    else:
        panels[0].set_title("No real positive roots in sweep")

    for axis in panels:
        axis.scatter(
            measured["x_m"] * 1e3,
            measured["uz_m_s"] * 1e-3,
            s=19,
            color="black",
            label="Measured",
            zorder=3,
        )
        axis.set_xlabel("Transverse position (mm)")
        axis.grid(alpha=0.2)

    panels[0].set_ylabel("Axial velocity (km/s)")
    panels[0].legend(loc="best")
    fig.suptitle(f"FuZE-Q axial velocity at {time_us} µs")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("times_us", nargs="*", type=int, help="Diagnostic times to plot")
    parser.add_argument("--output-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args()

    profiles = load_axial_velocity_profiles()
    times = args.times_us or list(profiles)
    for time_us in times:
        if time_us not in profiles:
            parser.error(
                f"No measured profile at {time_us} µs. Available: {list(profiles)}"
            )
        sweep_path = CHAIN_DIR / f"uz_{time_us}us.csv"
        if not sweep_path.is_file():
            parser.error(f"Missing {sweep_path}. Run vortex_chain.py first.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for time_us in times:
        sweep = pd.read_csv(CHAIN_DIR / f"uz_{time_us}us.csv")
        fig = plot_profile(time_us, profiles[time_us], sweep)
        path = args.output_dir / f"uz_{time_us}us_sweep.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
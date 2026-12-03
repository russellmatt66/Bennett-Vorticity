'''
Plot the results obtained in the General Fusion sweep implemented by tancetti_2025.py
'''
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from modules import constants as cnst
from modules import cubic_pureflow_module as cpfm

FITS = ROOT / "analytic_fits" / "general_fusion_2025"
DATA = ROOT / "experimental_data" / "general_fusion_2025"


def plot_shot(shot, panel):
    measured = pd.read_csv(
        DATA / f"{shot}.csv", header=None, names=["x", "j"]
    ).sort_values("x")
    x = measured["x"].to_numpy()
    j = measured["j"].to_numpy()
    x_edge = measured.loc[measured["j"].idxmax(), "x"]

    style = {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#24292f",
        "xtick.color": "#444c56",
        "ytick.color": "#444c56",
        "pdf.fonttype": 42,
    }

    with plt.rc_context(style):
        profile, residual = panel.subplots(
            2, 1, sharex=True, height_ratios=[3,1]
        )
        profile.scatter(
            x, j, s=17, color="#30363d", linewidths=0,
            label="Experiment", zorder=3,
        )
        residual.axhline(0, color="#a2a9b0", linewidth=0.8)
        for ax in (profile, residual):
            ax.axvline(x_edge, color="#c1c7cd", linestyle=":", linewidth=1)

        for region, sign, color, linestyle in (
            ("front", -1, "#b44b2a", "-"),
            ("wake", +1, "#2166a5", "--"),
        ):
            fits = pd.read_csv(FITS / f"{region}_best_solns.csv")
            candidates = fits.loc[fits["shot_name"].eq(shot)].dropna(
                subset=["rrmse_pct"]
            )
            if candidates.empty:
                continue

            fit = candidates.loc[candidates["rrmse_pct"].idxmin()]
            r = np.linspace(0, fit.rp_m, int(fit.num_r))
            velocity = cpfm.uz_chi2cubic_posbulk(
                fit.C_m, fit.uz0_m_s, fit.u0_m_s, r
            )
            j_model = cnst.q_e * fit.n0_m3 * velocity / 1e6
            x_model = fit.x_base + sign * r / fit.minor_radius_m

            profile.plot(
                x_model, j_model, color=color, linestyle=linestyle,
                linewidth=2,
                label=f"{region.title()} ({fit.rrmse_pct:.2f}% RRMSE)",
            )

            # Map the measured points back to the sweep's local radius.
            mask = x >= x_edge if region == "front" else x <= x_edge
            r_data = sign * (x[mask] - fit.x_base) * fit.minor_radius_m
            delta_j = j[mask] - np.interp(r_data, r, j_model)
            residual.scatter(
                x[mask], delta_j, s=15, color=color,
                marker="o" if region == "front" else "s", linewidths=0,
            )

        profile.set_title(f"General Fusion · {shot}", loc="left")
        profile.set_ylabel(r"$J_\phi$ (MA/m$^2$)")
        profile.legend(frameon=False, fontsize=9)
        residual.set_xlabel(r"$r/a$")
        residual.set_ylabel(r"$\Delta J_\phi$" "\n" r"(MA/m$^2$)")

        # fig.savefig(f"{shot}_current_fit.pdf", bbox_inches="tight")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", nargs="*", help="Shot names. Default: all ms_* shots.")
    parser.add_argument("--show", action="store_true", help="Display the plots after saving.")
    args = parser.parse_args()

    shots = args.shots or [
        path.stem
        for path in sorted(
            DATA.glob("ms_*.csv"),
            key=lambda path: int(path.stem.removeprefix("ms_")),
        )
    ]
    if not shots:
        parser.error(f"No ms_*.csv datasets found in {DATA}")

    ncols = min(3, len(shots))
    nrows = (len(shots) + ncols - 1) // ncols

    fig = plt.figure(
        figsize=(4.4 * ncols, 3.4 * nrows),
        layout="constrained",
    )
    panels = fig.subfigures(nrows, ncols, squeeze=False).ravel()

    for shot, panel in zip(shots, panels):
        plot_shot(shot, panel)

    fig.savefig("general_fusion_current_fits.pdf")

    if args.show:
        plt.show()

    plt.close(fig)
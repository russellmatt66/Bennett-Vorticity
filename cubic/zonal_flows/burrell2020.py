from pathlib import Path
import re
import sys

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from modules import constants as cnst
from modules import cubic_pureflow_module as cpfm

DATA_DIR = REPO_ROOT / "experimental_data" / "zonal_flows"

# Read in data and split it up into independent vectors
def load_vorticity_profiles(data_dir: Path = DATA_DIR) -> dict[int, pd.DataFrame]:
    profiles = {}
    path = data_dir.glob("burrell2020_fig23c.csv")
    vorticity_df = pd.read_csv(path)
    return profiles

# Define plasma parameters
a = 0.8 # minor radius [m]
n0 = 1e20 # number density [m^{-3}]


# Solve for vortices

# Construct azimuthal vorticity

# Plot against experimental data
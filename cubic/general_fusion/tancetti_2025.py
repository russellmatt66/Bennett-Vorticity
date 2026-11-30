import sys
import pathlib
# ensure project root is on sys.path so the sibling `modules` package is importable
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "experimental_data" / "general_fusion_2025"
COLUMN_NAMES = ["LCFS / a", "J_phi (MA / m^2)"]

general_fusion_2025_data = {
    csv_path.stem: pd.read_csv(csv_path, header=None, names=COLUMN_NAMES)
    for csv_path in sorted(DATA_DIR.glob("*.csv"))
}


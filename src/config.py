"""Central configuration: paths, seasons, feature lists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "docs" / "results"

# Temporal split: train on older seasons, tune on the next, test on the most recent.
# Splitting by season (not by random pitch) prevents leakage of pitcher identity across splits.
TRAIN_SEASONS = [2022, 2023]
VAL_SEASONS = [2024]
TEST_SEASONS = [2025]

# Regular season date windows used by the Statcast pull.
SEASON_DATES = {
    2022: ("2022-04-07", "2022-10-05"),
    2023: ("2023-03-30", "2023-10-01"),
    2024: ("2024-03-20", "2024-09-30"),
    2025: ("2025-03-18", "2025-09-28"),
}

TARGET = "delta_run_exp"  # change in run expectancy, batting-team perspective

FASTBALLS = ["FF", "SI"]
KEEP_PITCH_TYPES = ["FF", "SI", "FC", "SL", "ST", "SV", "CU", "KC", "CH", "FS"]

# Physical characteristics only: no plate location, no count -> a "stuff" model.
PHYSICS_FEATURES = [
    "release_speed", "release_spin_rate", "spin_axis_sin", "spin_axis_cos",
    "pfx_x", "pfx_z", "release_pos_x", "release_pos_z", "release_extension",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "arm_slot",
]
FASTBALL_DIFF_FEATURES = ["fb_diff_speed", "fb_diff_pfx_x", "fb_diff_pfx_z", "fb_diff_spin"]
CONTEXT_FEATURES = ["same_side"]

SEED = 42

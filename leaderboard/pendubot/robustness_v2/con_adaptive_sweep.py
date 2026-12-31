"""Adaptive tracking entry for the pendubot robustness leaderboard."""

from pathlib import Path

import numpy as np

from double_pendulum.controller.adaptive_sweep import AdaptiveSweepController


path = Path(__file__).with_name("adaptive_sweep.csv")
profile = np.loadtxt(path, delimiter=",", skiprows=1)
controller = AdaptiveSweepController(profile, motor=0)
controller.init()

name = "adaptive_sweep"
leaderboard_config = {
    "csv_path": name + "/sim_swingup.csv",
    "name": name,
    "simple_name": "Adaptive sweep",
    "short_description": "Residual-based model adaptation and successive linearized tracking",
    "readme_path": "readmes/" + name + ".md",
    "username": "WangYihao-Nik",
}

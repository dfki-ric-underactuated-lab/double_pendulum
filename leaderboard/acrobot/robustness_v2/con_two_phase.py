from pathlib import Path

from double_pendulum.controller.tvlqr.two_phase import TwoPhaseController
from sim_parameters import mpar, robot

name = "two_phase"
leaderboard_config = {
    "csv_path": name + "/sim_swingup.csv",
    "name": name,
    "simple_name": "Two-phase TVLQR",
    "short_description": "Two-phase swing-up with delay compensation and online inertial parameter estimation.",
    "readme_path": f"readmes/{name}.md",
    "username": "cyanseek",
}

trajectory = (
    Path(__file__).resolve().parents[3]
    / "data/trajectories/design_C.1/model_1.1"
    / robot
    / name
    / "trajectory.csv"
)
controller = TwoPhaseController(mpar, trajectory)
controller.init()

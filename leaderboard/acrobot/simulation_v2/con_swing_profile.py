"""Reference tracking for the Acrobot simulation V2 leaderboard."""
from pathlib import Path

import numpy as np

from double_pendulum.controller.abstract_controller import AbstractController


class SwingProfileController(AbstractController):
    """Track a low-work swing with finite-horizon gains and a terminal regulator.

    Parameters
    ----------
    table : numpy.ndarray
        One sample per 2 ms with joint coordinates, velocities, second joint
        torque and four feedback gains. The final row holds the equilibrium.
    """

    def __init__(self, table):
        super().__init__()
        self.table = table

    def get_control_output_(self, x, t=None):
        """Return the two joint torques for a given state and simulation time.

        Parameters
        ----------
        x : array_like
            Shoulder position, elbow position and their angular velocities.
        t : float, optional
            Simulation time in seconds, or use the sample count when omitted.

        Returns
        -------
        numpy.ndarray
            A passive shoulder and an elbow torque limited to 6 Nm.
        """
        index = len(self.x_hist) - 1 if t is None else round(t / 0.002)
        row = self.table[min(max(0, index), len(self.table) - 1)]
        error = np.asarray(x) - row[:4]
        error[:2] = (error[:2] + np.pi) % (2 * np.pi) - np.pi
        torque = row[4] - row[5:] @ error
        return np.array([0.0, np.clip(torque, -6.0, 6.0)])


profile = np.loadtxt(Path(__file__).with_name("swing_profile.csv"), delimiter=",", skiprows=1)
controller = SwingProfileController(profile)
controller.init()

name = "swing_profile"
leaderboard_config = {
    "csv_path": name + "/sim_swingup.csv",
    "name": name,
    "simple_name": "Low-work swing",
    "short_description": "Direct multiple shooting with discrete Riccati feedback and an upright regulator",
    "readme_path": f"readmes/{name}.md",
    "username": "yangyuwen-bri",
}

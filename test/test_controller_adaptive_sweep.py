"""Regression tests for the two V2 adaptive swing-up entries."""

from pathlib import Path
import unittest

import numpy as np

from double_pendulum.controller.adaptive_sweep import AdaptiveSweepController
from double_pendulum.model.model_parameters import model_parameters
from double_pendulum.model.plant import DoublePendulumPlant
from double_pendulum.simulation.simulation import Simulator


_ROOT = Path(__file__).resolve().parents[1]


def _fixture(motor):
    robot = "acrobot" if motor else "pendubot"
    folder = _ROOT / "leaderboard" / robot / "robustness_v2"
    rows = np.loadtxt(folder / "adaptive_sweep.csv", delimiter=",", skiprows=1)
    controller = AdaptiveSweepController(rows, motor)
    params = _ROOT / "data/system_identification/identified_parameters"
    model = model_parameters(
        filepath=str(params / "design_C.1/model_1.0/model_parameters.yml")
    )
    model.set_motor_inertia(0.0)
    model.set_damping([0.0, 0.0])
    model.set_cfric([0.0, 0.0])
    model.set_torque_limit([0.0, 6.0] if motor else [6.0, 0.0])
    return controller, model


class TestAdaptiveSweep(unittest.TestCase):
    def test_invalid_profile(self):
        with self.assertRaises(ValueError):
            AdaptiveSweepController(np.zeros((100, 8)), 0)
        with self.assertRaises(ValueError):
            AdaptiveSweepController(np.full((100, 9), np.nan), 1)

    def test_reset(self):
        for motor in (0, 1):
            controller, _ = _fixture(motor)
            first = controller.get_control_output(np.zeros(4))
            for _ in range(12):
                controller.get_control_output(np.zeros(4))
            controller.reset()
            controller.init()
            np.testing.assert_array_equal(
                first, controller.get_control_output(np.zeros(4))
            )
            self.assertEqual(controller.delay, 0)
            self.assertEqual(controller.step, 1)
            self.assertEqual(len(controller.filter.x_filt_hist), 1)

    def test_off_grid_inertia(self):
        """Use a change between points on the leaderboard's parameter grid."""
        for motor in (0, 1):
            controller, model = _fixture(motor)
            model.I[1] *= 1.113
            plant = DoublePendulumPlant(model_pars=model, torque_limit=model.tl)
            sim = Simulator(plant=plant)
            controller.init()
            _, states, torques = sim.simulate(
                t0=0.0, x0=np.zeros(4), tf=4.0, dt=0.002,
                controller=controller, integrator="runge_kutta",
            )
            err = np.asarray(states[-1]) - np.array([np.pi, 0.0, 0.0, 0.0])
            self.assertTrue(np.all(np.abs(err) < np.array([0.35, 0.35, 1, 1])))
            self.assertLessEqual(np.max(np.abs(torques)), 6.0)
            self.assertTrue(np.all(np.asarray(torques)[:, 1 - motor] == 0.0))


if __name__ == "__main__":
    unittest.main()

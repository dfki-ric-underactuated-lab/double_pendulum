"""Closed-loop checks for the V2 swing-up references."""

import unittest
from pathlib import Path

import numpy as np

from double_pendulum.controller.tvlqr.two_phase import TwoPhaseController
from double_pendulum.model.model_parameters import model_parameters
from double_pendulum.model.plant import DoublePendulumPlant
from double_pendulum.simulation.simulation import Simulator


DATA = Path(__file__).resolve().parents[1] / "data"


def parameters(motor):
    path = DATA / "system_identification/identified_parameters/design_C.1/model_1.0"
    params = model_parameters(filepath=str(path / "model_parameters.yml"))
    params.set_torque_limit([0.0, 6.0] if motor else [6.0, 0.0])
    params.set_motor_inertia(0.0)
    params.set_damping([0.0, 0.0])
    params.set_cfric([0.0, 0.0])
    return params


class TestTwoPhaseController(unittest.TestCase):
    def test_swing_up_and_reinitialize(self):
        refs = DATA / "trajectories/design_C.1/model_1.1"
        for motor, robot in enumerate(["pendubot", "acrobot"]):
            path = refs / robot / "two_phase/trajectory.csv"
            ctrl = TwoPhaseController(parameters(motor), path)
            for mode in ("inertia", "delay", "nominal"):
                with self.subTest(robot=robot, mode=mode):
                    params = parameters(motor)
                    if mode == "inertia":
                        params.set_inertia([1.05 * params.I[0], params.I[1]])
                    plant = DoublePendulumPlant(model_pars=params, torque_limit=params.tl)
                    sim = Simulator(plant=plant)
                    if mode == "delay":
                        sim.set_measurement_parameters(delay=0.04, delay_mode="posvel")

                    ctrl.init()
                    self.assertEqual(ctrl.delay, 0)
                    np.testing.assert_array_equal(ctrl.estimate, np.zeros(9))
                    _, states, torques = sim.simulate(
                        0.0, np.zeros(4), 10.0, 0.002, controller=ctrl
                    )
                    commands = np.asarray(ctrl.u_hist[1:])
                    self.assertEqual(len(commands), len(torques))
                    self.assertTrue(np.all(commands[:, 1 - motor] == 0.0))
                    self.assertTrue(np.all(np.abs(commands) <= 6.0))
                    self.assertTrue(np.isfinite(states).all())
                    np.testing.assert_allclose(states[-1], [np.pi, 0, 0, 0], atol=1e-4)
                    if mode == "delay":
                        self.assertEqual(ctrl.delay, 20)
                    if mode == "inertia":
                        self.assertGreater(np.linalg.norm(ctrl.estimate), 0.0)

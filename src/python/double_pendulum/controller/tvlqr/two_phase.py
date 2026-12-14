"""Discrete trajectory tracking with a constant-parameter disturbance model."""

import numpy as np
from scipy.linalg import solve_discrete_are

from double_pendulum.controller.abstract_controller import AbstractController
from double_pendulum.model.plant import DoublePendulumPlant
from double_pendulum.utils.csv_trajectory import load_trajectory


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class TwoPhaseController(AbstractController):
    """Track a swing-up and then hold the terminal equilibrium.

    Parameters
    ----------
    model_pars : model_parameters
        Nominal V2 model with a single actuated joint.
    csv_path : str or path-like
        Uniformly sampled states and torques, ending at rest upright.
    """

    # Scales for the three constant inertia terms, two first moments,
    # viscous and Coulomb friction at each joint.
    scale = np.array([0.01, 0.012, 0.012, 0.03, 0.04, 0.1, 0.2, 0.1, 0.2])

    def __init__(self, model_pars, csv_path):
        super().__init__()
        self.motor, = np.flatnonzero(model_pars.tl)
        self.limit = model_pars.tl[self.motor]
        plant = DoublePendulumPlant(model_pars=model_pars, torque_limit=model_pars.tl)
        self.length = plant.l[0]
        self.g = plant.g
        # At q2 = pi/2 the configuration-dependent inertia terms vanish.
        inertia = plant.mass_matrix([0.0, np.pi / 2, 0.0, 0.0])
        self.nominal = np.array([
            inertia[0, 0], inertia[0, 1], inertia[1, 1],
            plant.m[0] * plant.com[0] + plant.m[1] * self.length,
            plant.m[1] * plant.com[1],
            plant.b[0], plant.coulomb_fric[0], plant.b[1], plant.coulomb_fric[1],
        ])
        time, state, torque = load_trajectory(csv_path)
        self.dt = time[1] - time[0]
        self.position = state[:, :2]
        self.torque = torque[:, self.motor]
        self._design(plant, state, torque)
        self.init_()

    def _regressor(self, q, v, acc):
        """Map the nine lumped parameters to the two inverse-dynamics torques."""
        c = self.length * np.cos(q[1])
        s = self.length * np.sin(q[1])
        g2 = self.g * np.sin(q[0] + q[1])
        a, b = acc
        return np.array([
            [a, b, 0, self.g * np.sin(q[0]),
             c * (2 * a + b) - s * v[1] * (2 * v[0] + v[1]) + g2,
             v[0], np.arctan(100 * v[0]), 0, 0],
            [0, a, b, 0, c * a + s * v[0] ** 2 + g2,
             0, 0, v[1], np.arctan(100 * v[1])],
        ])

    def _design(self, plant, state, torque):
        """Solve the backward Riccati recursion including parameter sensitivity."""
        n = len(state)
        self.transition = np.empty((n, 4, 4))
        self.input_map = np.empty((n, 4))
        self.gain = np.empty((n, 4))
        self.preview = np.empty((n, 9))
        if self.motor == 1:
            Q, R = np.diag([30.0, 15.0, 0.5, 0.3]), 0.35
            self.adaptation = 1.0
        else:
            Q, R = np.diag([10.0, 10.0, 1.0, 1.0]), 1.0
            self.adaptation = 0.65
        cross = np.zeros((4, 9))
        for i in reversed(range(n)):
            x_next = state[min(i + 1, n - 1)]
            x = (state[i] + x_next) / 2
            acc = (x_next[2:] - state[i, 2:]) / self.dt
            ac, bc = plant.linear_matrices(x, torque[i])
            # Second order zero-order-hold discretization at the midpoint.
            integral = self.dt * (np.eye(4) + 0.5 * self.dt * ac)
            A = np.eye(4) + integral @ ac
            B = integral @ bc[:, self.motor]
            self.transition[i], self.input_map[i] = A, B
            reg = self._regressor(x[:2], x[2:], acc) * self.scale
            E = -integral[:, 2:] @ np.linalg.solve(plant.mass_matrix(x), reg)
            if i == n - 1:
                P = solve_discrete_are(A, B[:, None], Q, [[R]])
            inverse = B / (R + B @ P @ B)
            self.gain[i] = inverse @ P @ A
            affine = P @ E + cross
            self.preview[i] = inverse @ affine
            closed = A - np.outer(B, self.gain[i])
            cross = closed.T @ affine
            P = Q + A.T @ P @ closed
            P = (P + P.T) / 2

    def init_(self):
        """Clear all observations and estimates between episodes."""
        self.delay = 0
        self.previous_error = np.zeros(2)
        self.estimate = np.zeros(9)
        self.gram = np.zeros((9, 9))
        self.rhs = np.zeros(9)
        self.residual = 0.0

    def _identify(self, i):
        """Fit a constant model error during the first second of motion."""
        prev, mid, cur = self.x_hist[-3:]
        before = _wrap(mid[:2] - prev[:2])
        after = _wrap(cur[:2] - mid[:2])
        v = (before + after) / (2 * self.dt)
        acc = (after - before) / self.dt**2
        reg = self._regressor(mid[:2], v, acc)
        error = (self.u_hist[-2] + self.u_hist[-1]) / 2 - reg @ self.nominal
        scaled = reg * self.scale
        self.gram += scaled.T @ scaled
        self.rhs += scaled.T @ error
        self.residual += error @ error
        # Ignore integration error. Reject fits dominated by actuator noise.
        if i >= 50 and i % 25 == 0 and self.residual > i * 1e-5:
            fit = np.linalg.solve(self.gram + 1e-5 * np.eye(9), self.rhs)
            if self.residual - fit @ self.rhs < 0.001 * i and np.max(np.abs(fit)) < 2.5:
                self.estimate = fit
            else:
                self.estimate.fill(0.0)

    def get_control_output_(self, x, t=None):
        """Return joint torques in Nm from encoder readings sampled at the reference rate."""
        i = len(self.x_hist) - 1
        last = len(self.torque) - 1
        k = min(i, last)
        # Infer a constant sensor lag from motion onset when starting at rest.
        if i == self.delay + 1 and i * self.dt <= 0.08:
            if np.linalg.norm(x[:2] - self.position[0]) < 1e-8:
                self.delay += 1

        observed = i - self.delay
        pos = _wrap(x[:2] - self.position[min(observed, last)])
        vel = _wrap(pos - self.previous_error) / self.dt
        self.previous_error = pos
        error = np.concatenate((pos, vel))
        # Advance delayed tracking errors using past commands only.
        for j in range(observed, i):
            p = min(j, last)
            du = self.u_hist[j + 1][self.motor] - self.torque[p]
            error = self.transition[p] @ error + self.input_map[p] * du

        if not self.delay and 2 <= i and i * self.dt <= 1.0:
            self._identify(i)
        command = self.torque[k] - self.gain[k] @ error
        command -= self.adaptation * (self.preview[k] @ self.estimate)
        speed = x[2 + self.motor]
        if abs(speed) > 20.0:
            command = -np.copysign(5.0, speed)
        u = np.zeros(2)
        u[self.motor] = np.clip(command, -self.limit, self.limit)
        return u

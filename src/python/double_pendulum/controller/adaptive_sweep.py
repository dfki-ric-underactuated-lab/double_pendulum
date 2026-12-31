"""Adaptive swing-up control for the design C.1 model 1.0 simulations."""

import math

import numpy as np
from scipy.linalg import solve_discrete_are

from double_pendulum.controller.abstract_controller import AbstractController
from double_pendulum.filter.identity import identity_filter


# Physical constants of the nominal design C.1 model. Lengths in m, SI units.
_DT = 0.002
_L = 0.2
_G = 9.81
_R = 0.25569305436052964
_M2 = 0.6255677234174437
_I2 = 0.05086984812807257
_A = 0.031887199591513114 + _I2 + _L**2 * _M2
_B = _L * _M2 * _R
_P = (0.5234602302310271 * 0.2 + _L * _M2) * _G
_Q = _M2 * _R * _G
_HORIZON = 35


def _model(shift):
    """Convert physical deviations to the coefficients of the joint equations."""
    p, q, i, j, m, b1, b2, f1, f2, rotor = shift
    arm = q + _R * m
    return np.array([
        _A + i + j + _L**2 * m + 37 * rotor,
        _I2 + j - 6 * rotor,
        _I2 + j + 36 * rotor,
        _B + _L * arm,
        _P + _G * (p + _L * m),
        _Q + _G * arm,
        b1, b2, f1, f2,
    ])


_NOMINAL = _model(np.zeros(10))


def _rate(state, u, motor, par, slope):
    """Solve the two coupled equations for acceleration in a batch."""
    a, b, v, w = state
    s, c = par[3] * np.sin(b), par[3] * np.cos(b)
    m, n, j = par[0] + 2 * c, par[1] + c, par[2]
    common = -par[5] * np.sin(a + b)
    h = common - par[4] * np.sin(a) + s * w * (2 * v + w)
    h -= par[6] * v + par[8] * np.arctan(slope * v)
    k = common - s * v * v - par[7] * w - par[9] * np.arctan(slope * w)
    if motor:
        k = k + u
    else:
        h = h + u
    det = m * j - n * n
    return np.array([v, w, (j * h - n * k) / det, (m * k - n * h) / det])


def _linearize(path, motor, par, slope):
    """Evaluate an RK4 step and its four state and one input derivatives."""
    base = path[:, :5].T[:, :, None] + 1e-18j * np.eye(5)[:, None, :]
    x, u = base[:4], base[4]
    args = (u, motor, par, slope)
    a = _rate(x, *args)
    b = _rate(x + _DT / 2 * a, *args)
    c = _rate(x + _DT / 2 * b, *args)
    d = _rate(x + _DT * c, *args)
    y = x + (_DT / 6) * (a + 2 * (b + c) + d)
    return y.real[:, :, 0].T.copy(), y.imag.transpose(1, 0, 2).copy() * 1e18


def _fit(history, motor):
    """Estimate the dominant parameter change from both joint equations.

    Returns
    -------
    shift : ndarray or None
        Estimated change in physical units if a single cause explains the data.
    quiet : bool
        Whether the torque residuals are initially negligible.
    """
    a, b, v, w = (0.5 * (history[1:, :4] + history[:-1, :4])).T
    dv, dw = (np.diff(history[:, 2:4], axis=0) / _DT).T
    s, c = np.sin(b), np.cos(b)
    t, h = _G * np.sin(a), _G * np.sin(a + b)
    x = (2 * dv + dw) * c - s * w * (2 * v + w)
    y = dv * c + s * v * v
    u1, u2 = _L * x + h, _L * y + h
    z = np.zeros_like(v)
    # Regressors for first moments, inertias, second mass, viscous and
    # Coulomb friction, and a rotor connected through a 6:1 transmission.
    eq1 = [t, u1, dv, dv + dw, _L**2 * dv + _L * t + _R * u1, v, z,
           np.arctan(100 * v), z, 37 * dv - 6 * dw]
    eq2 = [z, u2, z, dv + dw, _R * u2, z, w, z,
           np.arctan(100 * w), 36 * dw - 6 * dv]
    regressors = np.concatenate([eq1, eq2], axis=1)
    tau1 = _A * dv + _I2 * dw + _B * x + (_Q * h + _P * t) / _G
    tau2 = _I2 * (dv + dw) + _B * y + _Q * h / _G
    target = -np.array([tau1, tau2])
    target[motor] += history[:-1, 4]
    target = target.ravel()
    base_error = target @ target
    if base_error < 1e-6:
        return None, True
    estimates = (regressors @ target) / np.maximum(
        1e-24, np.sum(regressors**2, axis=1)
    )
    residual = regressors * estimates[:, None] - target
    errors = np.sum(residual**2, axis=1)
    column = np.argmin(errors)
    if errors[column] >= 0.1 * base_error:
        return None, False
    shift = np.zeros(10)
    shift[column] = estimates[column]
    return shift, False


def _trajectory(reference, motor, shift, x0):
    """Perform three successive affine-quadratic tracking updates."""
    q = np.diag([15.0, 20.0, 0.6, 0.45])
    r = 0.09
    par = _model(shift)
    # Bound the local damping used to linearize a steep dry-friction law.
    # For anti-damping we need a gentler slope, as a very large negative
    # derivative near rest makes the local model unrepresentative.
    friction = shift[7] + shift[8]
    slope = min(100.0, 0.6 / friction) if friction > 0.0 else 2.5
    path = reference.copy()
    result = reference.copy()
    n = len(path)
    for iteration in range(3):
        y, jac = _linearize(path, motor, par, slope)
        p = solve_discrete_are(jac[-1, :, :4], jac[-1, :, 4:], q, [[r]])
        ell = np.zeros(4)
        # Offset relative to the original nominal reference, even after
        # successive updates shift the point of linearization.
        delta = path[:, :5] - reference[:, :5]
        defect = y - np.einsum("ijk,ik->ij", jac, delta)
        defect[:-1] -= reference[1:, :4]
        defect[-1] -= reference[-1, :4]
        for i in range(n - 1, -1, -1):
            a, b = jac[i, :, :4], jac[i, :, 4]
            pb = p @ b
            d = p @ defect[i] + ell
            denom = r + b @ pb
            k = a.T @ pb
            bias = b @ d / denom
            result[i, 4] = reference[i, 4] - bias
            result[i, 5:] = k / denom
            ell = a.T @ d - k * bias
            p = q + a.T @ p @ a - np.outer(k, k) / denom
            p = (p + p.T) * 0.5
        if iteration < 2:
            state = x0
            for i in range(n):
                row = result[i]
                u = row[4] - row[5:] @ (state - row[:4])
                next_state = y[i] + jac[i, :, :4] @ (state - path[i, :4])
                next_state += jac[i, :, 4] * (u - path[i, 4])
                path[i, :4] = state
                path[i, 4] = u
                state = next_state
    return result


def _observed_torque(prev, state, motor):
    """Estimate last input from the midpoint inverse dynamics."""
    a, b, v, w = 0.5 * (prev + state)
    dv, dw = (state[2:] - prev[2:]) / _DT
    s, c = _B * math.sin(b), _B * math.cos(b)
    gravity = _Q * math.sin(a + b)
    if motor:
        return (_I2 + c) * dv + _I2 * dw + gravity + s * v * v
    torque = (_A + 2 * c) * dv + (_I2 + c) * dw
    return torque + gravity + _P * math.sin(a) - s * w * (2 * v + w)


class AdaptiveSweepController(AbstractController):
    """Track a nominal swing while adapting to measured model error.

    This is a simulation controller for the 2 ms, rest-start design C.1
    benchmark. A planning step at the end of identification can exceed
    the sample duration. It is not intended for real-time hardware.

    Parameters
    ----------
    profile : array_like, shape (n, 9)
        Joint angles, velocities, scalar feedforward input and feedback gains.
    motor : int
        Zero for shoulder actuation and one for elbow actuation.
    """

    def __init__(self, profile, motor):
        super().__init__()
        data = np.array(profile, dtype=float, copy=True)
        if data.ndim != 2 or data.shape[1] != 9 or len(data) <= _HORIZON:
            raise ValueError("Expected a nine-column swing-up profile")
        if not np.all(np.isfinite(data)) or motor not in (0, 1):
            raise ValueError("Invalid profile values or motor index")
        self.profile = data
        self.motor = int(motor)
        _, self.jac = _linearize(data, motor, _NOMINAL, 100.0)
        self.init_()

    def init_(self):
        """Clear all estimates when a new trajectory begins."""
        # The default identity filter keeps a history of filtered states.
        # Give each simulation its own log. Preserve external filter types.
        if type(self.filter) is identity_filter:
            cutoff = self.filter.filt_velocity_cut
            self.set_filter(identity_filter(filt_velocity_cut=cutoff))
        self.path = self.profile
        self.step = 0
        self.prev = np.zeros(4)
        self.delay = 0
        self.sample = np.zeros((_HORIZON + 1, 5))
        self.velocity_filter = False
        self.moved = False
        self.response = 1.0
        self.observe = False
        self.command = 0.0
        self.disturbance = 0.0
        self.past = []

    def _predict(self, state, i):
        """Propagate delayed measurement errors through the known inputs."""
        error = state - self.path[min(i - self.delay, len(self.path) - 1), :4]
        for j in range(i - self.delay, i):
            row = min(j, len(self.path) - 1)
            matrix = self.jac[row]
            diff = self.past[j] - self.path[row, 4]
            error = matrix[:, :4] @ error + matrix[:, 4] * diff
        return error

    def _drive_estimate(self):
        """Identify a first-order input lag using actual torque estimates."""
        measured = np.array([
            _observed_torque(self.sample[j, :4], self.sample[j + 1, :4], self.motor)
            for j in range(4)
        ])
        prior = np.r_[0.0, measured[:-1]]
        change = measured - prior
        wanted = self.sample[:4, 4] - prior
        gain = wanted @ change / max(1e-12, wanted @ wanted)
        if (0.05 < gain < 2.5 and abs(gain - 1) > 0.01
                and np.linalg.norm(change - gain * wanted) < 1e-3):
            self.response = gain

    def _adapt(self, state):
        """Update the policy once enough samples support model identification."""
        shift, self.observe = _fit(self.sample, self.motor)
        if shift is None:
            return
        # Keep nominal feedback for active joint friction, which is matched
        # at the input. Re-plan for changes to the passive dynamics.
        if shift[5 + self.motor] or shift[7 + self.motor]:
            return
        try:
            path = _trajectory(self.profile[_HORIZON:], self.motor, shift, state)
        except (ValueError, np.linalg.LinAlgError):
            return
        if np.all(np.isfinite(path)):
            self.path = self.profile.copy()
            self.path[_HORIZON:] = path

    def get_control_output_(self, x, t=None):
        """Calculate one bounded command based on measurements to date.

        Parameters
        ----------
        x : array_like, shape (4,)
            Joint positions and velocities.
        t : float, optional
            Elapsed seconds. Sample count defines the time grid.

        Returns
        -------
        ndarray, shape (2,)
            Shoulder and elbow torques in Nm.
        """
        i = self.step
        self.step += 1
        state = np.array(x, dtype=float, copy=True)
        if i == 0:
            # For a known rest start, a nonzero velocity indicates measurement
            # noise. Use position differences with an acceleration correction.
            self.velocity_filter = np.linalg.norm(state[2:]) > 1e-6
            state[2:] = 0.0
        elif self.velocity_filter:
            rate = _rate(self.prev, self.command, self.motor, _NOMINAL, 100.0)
            state[2:] = ((state[:2] - self.prev[:2]) / _DT
                         + _DT / 2 * rate[2:])

        if i and not self.moved:
            self.moved = abs(state[0]) + abs(state[1]) > 1e-12
            if not self.moved:
                self.delay += 1

        if not self.delay and not self.velocity_filter and i <= _HORIZON:
            self.sample[i, :4] = state
            if i == 4:
                self._drive_estimate()
            if i == _HORIZON and self.response == 1.0:
                self._adapt(state)

        row = self.path[min(i, len(self.path) - 1)]
        if self.delay and self.moved:
            error = self._predict(state, i)
        elif self.delay:
            error = np.zeros(4)
        else:
            error = state - row[:4]
        error[:2] = (error[:2] + np.pi) % (2 * np.pi) - np.pi
        u = row[4] - row[5:] @ error

        if self.observe or self.response != 1.0:
            measured = _observed_torque(self.prev, state, self.motor)
            if self.observe:
                residual = measured - self.command
                self.disturbance += 0.95 * (residual - self.disturbance)
                u -= self.disturbance
            else:
                u = measured + (u - measured) / self.response

        self.prev = state
        self.command = max(-6.0, min(6.0, float(u)))
        if i < _HORIZON:
            self.sample[i, 4] = self.command
        if i == 0 or self.delay:
            self.past.append(self.command)
        output = np.zeros(2)
        output[self.motor] = self.command
        return output


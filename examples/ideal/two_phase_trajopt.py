"""Generate the two V2 swing-up references with CasADi and IPOPT."""

import argparse
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.interpolate import CubicSpline
from sympy import lambdify

from double_pendulum.model.model_parameters import model_parameters
from double_pendulum.model.symbolic_plant import SymbolicDoublePendulum
from double_pendulum.utils.csv_trajectory import save_trajectory


DT = 0.002
HOLD = 1.8
GOAL = np.array([np.pi, 0.0, 0.0, 0.0])


def rk4_step(motor):
    """Use the symbolic plant to construct a differentiable one-step map."""
    data = Path(__file__).resolve().parents[2] / "data"
    path = data / "system_identification/identified_parameters/design_C.1/model_1.0"
    params = model_parameters(filepath=str(path / "model_parameters.yml"))
    params.set_torque_limit([0.0, 6.0] if motor else [6.0, 0.0])
    params.set_motor_inertia(0.0)
    params.set_damping([0.0, 0.0])
    params.set_cfric([0.0, 0.0])
    plant = SymbolicDoublePendulum(model_pars=params, torque_limit=params.tl)
    flow = lambdify(
        [*plant.x, *plant.u],
        list(plant.replace_parameters(plant.f)),
        modules=[{"sin": ca.sin, "cos": ca.cos, "atan": ca.atan}],
    )
    x = ca.SX.sym("x", 4)
    u = ca.SX.sym("u")
    h = ca.SX.sym("h")
    tau = [0.0, u] if motor else [u, 0.0]

    def f(state):
        return ca.vertcat(*flow(*ca.vertsplit(state), *tau))

    a = f(x)
    b = f(x + h * a / 2)
    c = f(x + h * b / 2)
    d = f(x + h * c)
    next_x = x + h * (a + 2 * b + 2 * c + d) / 6
    return ca.Function("step", [x, u, h], [next_x])


def grid(crossing, n, m):
    """Sample the approach and the final stabilization phase separately."""
    return np.r_[np.linspace(0, crossing, n + 1),
                 crossing + np.linspace(0, HOLD, m + 1)[1:]]


def initial_guess(motor, n, m):
    """Interpolate approximate joint-angle waypoints for a single backswing."""
    if motor:
        crossing = 1.06
        shoulder = [0, -0.3, -0.9, -1.15, -0.7, 0.15, 1, 1.65, 2.1, 2.5, 2.88]
        elbow = [0, 0.7, 2, 3.2, 3.5, 3, 2.6, 2, 1.25, 0.8, 0.35]
    else:
        crossing = 1.14
        shoulder = [0, -0.2, -0.55, -0.58, -0.16, 0.55, 1.3, 2, 2.5, 2.88, 3.1]
        elbow = [0, 0.31, 0.72, 0.55, -0.4, -1.35, -2, -2, -1.6, -1, -0.5]
    times = np.r_[np.linspace(0, crossing, len(shoulder)), crossing + 0.35,
                  crossing + HOLD]
    angles = np.array([shoulder + [np.pi, np.pi], elbow + [0, 0]]).T
    spline = CubicSpline(times, angles, bc_type="clamped")
    t = grid(crossing, n, m)
    return t, np.c_[spline(t), spline(t, 1)], np.zeros(n + m)


def optimize(step, motor, n, m, guess, fixed=False):
    """Solve the constrained multiple-shooting problem on one grid."""
    t0, x0, u0 = guess
    opt = ca.Opti()
    count = n + m
    x = opt.variable(4, count + 1)
    u = opt.variable(1, count)
    if fixed:
        crossing = n * DT
    else:
        crossing = opt.variable()
        opt.set_initial(crossing, t0[n])
        opt.subject_to(opt.bounded(0.45, crossing, 3.6))

    h = ca.horzcat(ca.repmat(crossing / n, 1, n), ca.repmat(HOLD / m, 1, m))
    opt.subject_to(x[:, 0] == 0)
    opt.subject_to(x[:, -1] == GOAL)
    opt.subject_to(opt.bounded(-6, u, 6))
    opt.subject_to(x[:, 1:] == step.map(count)(x[:, :-1], u, h))
    height = -0.2 * ca.cos(x[0, n:]) - 0.3 * ca.cos(x[0, n:] + x[1, n:])
    opt.subject_to(height >= 0.45 + (2e-5 if fixed else 3e-4))

    # Epigraphs for absolute work and nonlinear totals keep the Hessian sparse.
    work = (x[motor, 1:] - x[motor, :-1]) * u
    magnitude = opt.variable(1, count)
    opt.subject_to(magnitude >= work)
    opt.subject_to(magnitude >= -work)
    opt.set_initial(magnitude, 8.0 / count)
    effort = ca.sum2(h * u**2)
    velocity = ca.sum2(h * ca.sum1(x[2:, :-1]**2))
    # The V2 log contains 5000 commands, with zero torque after the reference.
    du = ca.horzcat(u[:, 1:] - u[:, :-1], -u[:, -1])
    increments = round(10 / DT) - 1
    variation = ca.sum2(du**2 * (DT / h)) - u[0]**2 / increments
    z = opt.variable(4)
    opt.subject_to(z >= ca.vertcat(ca.sum2(magnitude) / 60, effort / 20,
                                    variation, velocity / 400))
    opt.subject_to(opt.bounded(1e-9, z, [1.0, 1.0, 10.0, 1.0]))
    smoothness = ca.sqrt(ca.fmax(z[2], 1e-10) / increments) / 0.1
    costs = ca.vertcat(crossing / 20, z[0], z[1], smoothness, z[3])
    opt.minimize(20 * ca.sum1(ca.tanh(np.pi * costs)))
    opt.set_initial(x, x0.T)
    opt.set_initial(u, u0.reshape(1, -1))
    opt.set_initial(z, [0.135, 0.1, 0.27, 0.2])
    opt.solver("ipopt", {"print_time": False}, {
        "print_level": 0, "max_iter": 300, "tol": 2e-8, "acceptable_tol": 5e-7,
        "mu_strategy": "adaptive", "bound_relax_factor": 0.0,
    })
    sol = opt.solve()
    time = grid(crossing if fixed else sol.value(crossing), n, m)
    return time, sol.value(x).T, sol.value(u).reshape(-1)


def generate(robot, output):
    """Choose the crossing time on a coarse grid and refine at 500 Hz."""
    motor = {"acrobot": 1, "pendubot": 0}[robot]
    step = rk4_step(motor)
    n, m = 65, 75
    t, x, u = optimize(step, motor, n, m, initial_guess(motor, n, m))
    crossing = t[n]
    n, m = round(crossing / DT), round(HOLD / DT)
    fine = grid(n * DT, n, m)
    old = np.interp(fine, [0, fine[n], fine[-1]], [0, crossing, t[-1]])
    state = np.column_stack([np.interp(old, t, col) for col in x.T])
    command = np.interp((old[:-1] + old[1:]) / 2, (t[:-1] + t[1:]) / 2, u)
    t, x, u = optimize(step, motor, n, m, (fine, state, command), fixed=True)
    torque = np.zeros((len(t), 2))
    torque[:-1, motor] = u
    output.parent.mkdir(parents=True, exist_ok=True)
    save_trajectory(str(output), T=t, X=x, U=torque)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("robot", choices=["acrobot", "pendubot"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.robot, args.output)

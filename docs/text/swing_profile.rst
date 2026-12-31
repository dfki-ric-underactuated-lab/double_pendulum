Low-work Acrobot swing in simulation V2
=======================================

This controller is for the nominal Acrobot simulation. The shoulder is
passive. Elbow torque is limited to 6 Nm. The controller and its reference
table are in ``leaderboard/acrobot/simulation_v2``.

Trajectory
----------

The offline planner used the public design C.1, model 1.0, and the
simulation V2 parameter overrides. It represented a 3.4 s trajectory
by 170 blocks of ten 2 ms Runge-Kutta steps. Each step holds a constant
elbow torque. Multiple shooting enforces state continuity between blocks,
with the downward resting state at the start and the upright resting
state at the end. At and after sample 619 the reference end effector
must remain higher than 0.45 m. The nominal run has a 6.6 s balance tail.

For this fixed crossing time the planner minimized the four other
normalized V2 penalties, with the absolute work per step approximated by
a smoothed absolute value. The final smoothing scale was 1e-9 J. CasADi
and IPOPT were used offline. Evaluating the supplied table requires only
NumPy and the standard controller interface.

Feedback
--------

Each row of ``swing_profile.csv`` contains the two joint angles in radians,
their rates in radians per second, the nominal elbow torque in Nm, and
four feedback gains in state order. The last row describes upright
balance. The controller selects the nearest 2 ms sample and uses the
last row for all later times.

The gain schedule was computed by linearizing the discrete step map and
solving a backward finite-horizon Riccati recursion. The running state
weights were 20, 10, 1 and 0.5, and the torque weight was 0.6. The
terminal cost uses the stabilizing solution of the upright discrete
algebraic Riccati equation. At runtime, angular errors are wrapped into
the principal interval. The controller subtracts the gain-weighted
state error from the nominal torque before enforcing the torque limit.

Reproduction
------------

In ``leaderboard/acrobot/simulation_v2``, run
``python calculate_leaderboard_score.py con_swing_profile.py`` using the
standard simulation environment. The script caches its simulation data.
Use a clean checkout to force a fresh run.

Contributed by ``yangyuwen-bri``.

ZeeLin Gopt developed the trajectory, controller and local verification using OpenAI Codex.

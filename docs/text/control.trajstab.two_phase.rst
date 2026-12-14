Two-phase TVLQR swing-up
========================

The Acrobot and Pendubot V2 simulations start at rest with both links
pointing down. A fast swing-up can leave the links moving rapidly near
the goal. This controller plans the height crossing and the subsequent
braking together, then tracks the resulting motion at 500 Hz.

Reference trajectory
--------------------

The first phase ends when the tip reaches the height constraint. During
the second phase the tip must stay above 0.45 m for 1.8 s and the final
state must be upright at rest. Only the actuated joint can apply torque,
bounded by 6 Nm in magnitude. The objective trades time to reach the
height constraint against absolute work, squared torque, torque variation
and squared joint velocities using the V2 performance weights.

The offline example solves a direct multiple-shooting problem using RK4
dynamics. It first optimizes the crossing time on a coarse mesh and then
refines both phases with a fixed 2 ms step. The references are stored
under ``design_C.1/model_1.1``, corresponding to the V2 model with zero
rotor inertia, damping and Coulomb friction.

Feedback and estimation
-----------------------

At initialization, ``TwoPhaseController`` linearizes the dynamics along
the reference. It solves a discrete algebraic Riccati equation at the
upright equilibrium and uses that solution as the terminal cost for a
backwards time-varying LQR recursion. The equilibrium gain remains
active after the reference ends.

The tracking error uses wrapped angle differences. Differentiating these
differences estimates the velocity error without relying on the measured
velocity for tracking. The measured motor velocity is still used for
braking above 20 rad/s.

* For a constant measurement delay, the controller counts the samples
  before motion is first detected, up to 80 ms. It propagates the delayed
  error forward with the linearized dynamics and past commands.
* Without detected delay, the controller uses the first second to fit
  deviations in nine lumped dynamics parameters by regularized least
  squares. These terms describe inertia, first moments and friction.
  The fit uses pairs of past torques and three consecutive angle readings.
  Small residuals need no correction. Large fit errors or implausible
  parameter changes cause the estimate to be discarded.

For a constant parameter offset, the linearized error dynamics have an
additional forcing term. The Riccati recursion also propagates the
cross term between tracking error and parameter offset. This gives a
feedforward correction that accounts for the offset over the rest of
the reference. The sum of feedforward and feedback is clipped to the
motor limit.

Usage and limitations
---------------------

Call ``init()`` before each rollout and ``get_control_output(x, t)`` once
per sample. The sample index comes from the controller history. The
method assumes accurate angles, a fixed sample rate and a stationary
start. Noisy angles can corrupt both delay detection and the
finite-difference estimates. Large disturbances can move the system
outside the region of attraction. Evaluation is limited to simulation.

The supplied CSV files suffice for both V2 leaderboards. To regenerate
a reference in a separate file, install CasADi with IPOPT and run from
the repository root::

    python examples/ideal/two_phase_trajopt.py acrobot acrobot.csv
    python examples/ideal/two_phase_trajopt.py pendubot pendubot.csv

References
----------

* R. Tedrake, `Underactuated Robotics, Chapter 8
  <https://underactuated.mit.edu/lqr.html>`__, local trajectory stabilization.
* `CasADi documentation <https://web.casadi.org/docs/>`__, direct multiple shooting.

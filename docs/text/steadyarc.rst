SteadyArc simulation controller
===============================

SteadyArc targets the Pendubot simulation V2 task. It uses the measured state
and simulation clock. Its only input to the simulated plant is shoulder torque.
The implementation resides in
``leaderboard/pendubot/simulation_v2/con_steadyarc.py``.

Planning
--------

The state comprises the shoulder angle, relative elbow angle and their angular
velocities. The plan starts at the downward rest position and ends at
:math:`(\pi,0,0,0)` after 3.6 seconds. Torque between knots is a cubic
spline with zero initial curvature and zero terminal value and slope. There
are 181 knots at times :math:`3.6(j/180)^{1.15}` seconds for
:math:`j=0,\ldots,180`.

The offline solver uses multiple shooting. Its variables are the first 180
torque samples at spline knots and the internal boundary states of 15 equal
segments. Each segment integrates the nominal dynamics at 2 ms with
fourth-order Runge–Kutta and a constant torque within each integration step.
Equality constraints enforce matching boundary states and the terminal
state. Discrete sensitivities propagate through the integrator. Sequential
quadratic programming then refines the solution.

The objective follows the V2 scoring code for energy, torque cost, torque
smoothness and velocity cost, using a smoothed absolute value of power near
zero. The initial search uses a smooth approximation to time below the
height threshold. A later search optimizes trajectories at nearby candidate
crossing times, with the crossing constrained to just above the specified
height. The final selection uses the measured first sustained crossing
from the simulated trajectory. The code distributes the optimized spline
knots and boundaries, so reproducing the controller requires no optimizer.

Feedback
--------

The controller reconstructs the nominal trajectory segment by segment
with the repository's plant model. A local approximation of a zero-order
hold gives state and input matrices for each sample. The feedback
weights are :math:`Q=\operatorname{diag}(30,12,0.5,0.4)` and :math:`R=1`.
The discrete algebraic Riccati solution for the upright state is the
terminal cost of a backward Riccati recursion along the nominal motion.

For measured state :math:`x_k`, the controller applies the planned torque
minus the time-varying gain times the state error. Both angular errors wrap
to the interval from minus pi to pi. The input stays between -6 and
6 Nm. After the planned swing ends, the same law uses the upright state
and terminal gain indefinitely.

Scope
-----

This is a nominal simulation controller. Changing the model, actuator or
sample period requires a new plan and validation. No hardware performance
or safety claim is made.

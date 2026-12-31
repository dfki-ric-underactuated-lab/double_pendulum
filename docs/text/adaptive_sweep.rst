Adaptive sweep
==============

This controller targets the Acrobot and Pendubot V2 robustness simulations
at a 2 ms sample period. The two entries use the same method and different
reference motions. Each plant has one actuated joint with a bounded torque.

Nominal reference
-----------------

A coarse inverse-dynamics plan initializes a multiple-shooting refinement
from downward rest to upright rest. The optimizer enforces a held input
per fourth-order Runge-Kutta step. Its objectives include mechanical work,
squared input, squared speed and variation in input. The planner was built
offline using SciPy, CasADi and IPOPT. Each CSV stores joint angles and rates,
the feedforward input and four feedback gains at each sample. A discrete
Riccati sweep with state weights (15, 20, 0.6, 0.45) and input weight 0.09
provides the nominal gains. At the end of the trajectory a local linear
controller maintains balance.

Identification and adaptation
-----------------------------

The controller starts with the nominal policy. The first measured joint
movements indicate whether the measurements are delayed. For delayed states
the linearized dynamics propagate the error forward using past commands.
A known rest start also lets the controller detect velocity noise. In that
case position differences and an acceleration correction give a rate
estimate. For the nominal sensors a midpoint inverse dynamics calculation
estimates the previous input. A short least-squares fit can then detect and
compensate a first-order drive response.

After 35 samples the controller compares the joint equation residuals to
the effects of changes in inertia, first moments, mass and friction. A
single parameter change must explain more than 90 percent of the residual
energy to be accepted. Small residuals enable a disturbance observer to
compensate later external torques. Unexplained residuals and active joint
friction leave the nominal tracking policy in place.

When a change to passive dynamics is identified, the controller performs
three affine-quadratic tracking sweeps on the remaining reference. A
complex-step differentiation of RK4 supplies local Jacobians. Each backward
pass computes both the feedback gain and the feedforward correction for
the affine defect. A forward pass updates the linearization path. The
friction curve is smoothed near zero velocity for planning to bound the
slope of the local damping term. The simulator and its model are unchanged.

Limitations
-----------

Identification assumes a known rest start, clean position measurements
and at most one dominant source of uncertainty. Adaptation can take much
longer than 2 ms. These are simulation entries, with no claim of real-time
execution, transfer to physical hardware or a universal success guarantee.

References
----------

* DFKI RIC Underactuated Robotics Lab, double_pendulum, revision
  1e8544e67f3da72a51ee52fbbb278e131ce2a43f. The reference dynamics are
  those of design C.1, model 1.0 in the simulation benchmark.
* Andersson et al., CasADi: a software framework for nonlinear optimization
  and optimal control, Mathematical Programming Computation 11, 2019.

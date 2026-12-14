# Two-phase TVLQR for the Pendubot

The shoulder motor swings the tip above 0.45 m and then brings both links
to rest upright. The reference is optimized offline by direct multiple
shooting with a 6 Nm motor limit. Its second phase constrains the tip
height while the links slow down.

A [time-varying LQR](https://underactuated.mit.edu/lqr.html) tracks the
reference at 500 Hz. The controller estimates velocity error from changes
in angle error. It compensates for a constant measurement delay using
previous commands. With no detected delay it fits inertial and friction
parameters during the first second and corrects the remaining commands.
The terminal LQR gain balances the robot after the reference ends.

This simulation controller assumes a stationary start and accurate
position measurements. Noisy angles and large disturbances can break
tracking. It has not been tested on hardware.

Run from `leaderboard/pendubot/simulation_v2` with the supplied trajectory.

```sh
python calculate_leaderboard_score.py con_two_phase.py
```

The optional `examples/ideal/two_phase_trajopt.py` script uses
[CasADi](https://web.casadi.org/docs/) and IPOPT to regenerate the reference.

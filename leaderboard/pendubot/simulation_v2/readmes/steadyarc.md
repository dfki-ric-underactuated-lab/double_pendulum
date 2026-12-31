# SteadyArc

SteadyArc swings the simulated Pendubot upright and balances it with one actuated shoulder. The controller combines an offline torque spline with a time-varying feedback law. Its parameters were optimized for the V2 simulation model and the two-millisecond integration period.

A multiple-shooting solve enforces continuity between 15 segments and a stationary upright endpoint. The objective trades off swing-up time, mechanical work, integrated squared torque, changes in torque and integrated squared joint speed. We searched over swing durations and refined the first sustained height crossing on the simulation grid. The module stores the chosen knots and segment boundaries. It reconstructs the nominal motion by Runge–Kutta integration and computes Riccati gains on import.

Each call uses measured joint angles and angular velocities to correct the nominal torque. Angular errors wrap at ±π. Shoulder torque is clipped to the permitted interval, and elbow torque is always zero. The terminal gain continues to balance the pendulum after the swing.

## Reproduction

From `leaderboard/pendubot/simulation_v2` run the following command in the repository's Python environment with a fresh output directory.

```
python calculate_leaderboard_score.py con_steadyarc.py
```

Our local run of the V2 script at commit `1e8544e67f3da72a51ee52fbbb278e131ce2a43f` recorded a successful swing at 1.266 s and a score of 0.7004516684340452. The table displays scores rounded to three decimal places. These numbers describe the nominal simulation. The controller has not been evaluated on hardware.

ZeeLin Gopt (yangyuwen-bri) developed this controller with AI assistance. See `docs/text/steadyarc.rst` for the optimization and feedback design.

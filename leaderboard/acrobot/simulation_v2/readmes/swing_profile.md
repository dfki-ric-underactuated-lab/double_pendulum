# Low-work swing for the V2 Acrobot simulation

**Contributor** [yangyuwen-bri](https://github.com/yangyuwen-bri). ZeeLin Gopt developed the trajectory, controller and local verification using OpenAI Codex.

The controller applies torque to the elbow only. It follows a 3.4 s swing and then holds the upright equilibrium with state feedback. This entry targets the nominal Acrobot simulation only.

## Reproduce the evaluation

From `leaderboard/acrobot/simulation_v2` in a checkout with the standard simulator dependencies and FFmpeg installed, run

```sh
python calculate_leaderboard_score.py con_swing_profile.py
```

Use a fresh checkout or new output directory when changing the controller. The evaluator reuses an existing simulation trace. The input file `swing_profile.csv` must remain beside the Python module.

The reference profile was generated from the public V2 equations and the nominal initial state using direct multiple shooting. The optimizer assigned one elbow torque per 2 ms step, kept adjacent blocks continuous and required the end effector to stay above 0.45 m after 1.238 s. It minimized the smooth work, torque, smoothness and velocity penalties. A backward Riccati recursion produced feedback gains for tracking. The last sample provides the upright regulator. Details are in `docs/text/swing_profile.rst`.

The fixed model and scoring code at revision `1e8544e67f3da72a51ee52fbbb278e131ce2a43f` yielded a local RealAI score of 0.715, a swing-up time of 1.238 s and 7.684 J of work.

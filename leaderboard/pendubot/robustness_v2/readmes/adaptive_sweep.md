# Adaptive sweep for Pendubot

Yihao WANG (WangYihao-Nik)

The controller drives the shoulder from downward rest, follows a sampled
swing, and stabilizes the upright pose. The reference trajectory comes
from a separate offline work-aware multiple-shooting optimization.
Each row of the CSV gives the state, motor torque and state feedback
gains at one 2 ms sample.

The controller estimates actuator response and model changes from past
commands and measurements. A dominant change to passive dynamics triggers
three linearized tracking updates. The policy also supports a delay
predictor, a rate estimate based on positions and a torque disturbance
observer. The design assumes accurate positions and a known rest start.
The planning update can exceed a sample period, so the entry is specific
to simulation. The full derivation is summarized in
[the controller notes](../../../../docs/text/adaptive_sweep.rst).

## Reproduction

From this robot's robustness_v2 folder in a clean checkout with the
updated package on the Python path, run the standard evaluator.

    python benchmark_controller.py con_adaptive_sweep.py

The evaluator writes a results file, scores and plots to data/adaptive_sweep.
The noise and disturbance tests are stochastic. The controller does not
set a random seed or change the simulator or evaluation parameters.

The model and benchmark come from
[DFKI RIC double_pendulum](https://github.com/dfki-ric-underactuated-lab/double_pendulum/tree/1e8544e67f3da72a51ee52fbbb278e131ce2a43f).

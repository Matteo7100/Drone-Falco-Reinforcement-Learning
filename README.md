# FALCO: Quadrotor Hover Control with Reinforcement Learning

A simulation pipeline for learning direct control of four quadrotor motors, built in the context of **AEA-FALCO**. It combines a Gymnasium/PyBullet environment, PPO from Stable-Baselines3, multiple rollout backends and evaluation in metres, seconds and degrees.

The drone starts **already airborne** near a fixed hover target. The task is to recover from position, attitude and velocity perturbations, then maintain hover. Take-off, landing, trajectory tracking and flight on real hardware are outside the demonstrated scope.

![Position-error evaluation of the saved hover policy](docs/assets/evaluation.png)

## Measured results

The included pilot checkpoint was trained to **1,001,472 environment transitions** with eight environments and one training seed. Evaluation uses separate test seeds and 15-second episodes:

| Scenario | Episodes | Successful hover | Survival | Mean position RMSE | Mean final error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Nominal](validation/pilot_nominal_eval.json) | 30 | 30/30 | 100% | 0.152 m | 0.059 m |
| [Randomised physics and wind](validation/pilot_randomized_eval.json) | 30 | 30/30 | 100% | 0.168 m | 0.089 m |
| [Stress: stronger wind and observation noise](validation/pilot_stress_100.json) | 100 | 92/100 | 100% | 0.201 m | 0.125 m |

**Successful hover** requires a complete episode and a continuous final two seconds with position error <= 0.30 m, speed <= 0.30 m/s, tilt <= 10 degrees and angular speed <= 0.50 rad/s. Survival means reaching the time limit without a task failure; it is a separate measure. Mean final error is the mean distance to the target over the final five seconds, averaged across completed episodes.

These are finite-sample simulation results, not hardware reliability estimates. The 95% Wilson success interval is approximately 88.6-100% for 30/30 and 85.0-95.9% for 92/100. The earlier [30-episode stress evaluation](validation/pilot_stress_eval.json) is a subset of the 100-episode run and must not be counted again.

See [results and evidence](docs/RESULTS.md) for the full metrics, protocol and provenance. The JSON files contain both aggregate KPIs and individual trajectories.

## What is implemented

- **Rigid-body dynamics:** a nominal 4 kg quadrotor in an X layout, explicit principal inertias, forces at rotor positions and alternating yaw reaction torques. PyBullet is the only rigid-body integrator.
- **Actuators:** bounded motor commands and first-order rotor-speed response, with a nominal time constant of 40 ms and quadratic speed-to-thrust mapping.
- **Disturbances:** linear and quadratic drag, angular damping, temporally correlated three-dimensional wind, per-episode physical parameter randomisation and optional observation noise.
- **Learning:** a custom tanh-bounded Gaussian actor-critic policy, PPO, curriculum learning and model selection using held-out success, survival and position error.
- **Rollout collection:** serial independent worlds, spawned subprocesses or independent bodies in one shared world, all collecting data for one policy.
- **Evaluation:** reproducible scenario tests, JSON export, physical KPIs and an offline dashboard.

Physics runs at **250 Hz** and control at **50 Hz**. The actor and critic use separate two-layer MLPs with 128 units per layer. The policy receives 26 observation components and outputs four motor commands. Detailed equations and assumptions are in [the methodology](docs/METHODOLOGY.md).

## Quick start

Use **64-bit CPython 3.12**. The dependency snapshot in `requirements-lock.txt` records the Windows/CPython environment used for the saved experiment; `requirements.txt` contains broader constraints. PyBullet wheel availability may differ on other platforms.

From PowerShell:

```powershell
git clone https://github.com/Matteo7100/Drone-Falco-Reinforcement-Learning.git
cd Drone-Falco-Reinforcement-Learning
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

On Linux/macOS, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe` below. The published results were obtained on Windows; cross-platform identity is not assumed.

### Inspect the existing KPIs

Open [`quadcopter_kpi_dashboard.html`](quadcopter_kpi_dashboard.html) as a **local file in your browser**, then select one of the JSON files linked in the results table. Download or clone the HTML first; GitHub's file viewer does not run it. The dashboard works offline and accepts the current evaluator's schema v2.

### Evaluate the included checkpoint

The repository includes `runs/pilot/best_model.zip` and its required `config.json`. Keep them together: the evaluator reads the configuration from the model's directory.

```powershell
.\.venv\Scripts\python.exe eval_quad.py --model runs/pilot/best_model.zip --episodes 30 --seed 20000 --scenario nominal --out validation/new_nominal.json
.\.venv\Scripts\python.exe eval_quad.py --model runs/pilot/best_model.zip --episodes 30 --seed 20000 --scenario randomized --out validation/new_randomized.json
.\.venv\Scripts\python.exe eval_quad.py --model runs/pilot/best_model.zip --episodes 100 --seed 20000 --scenario stress --out validation/new_stress.json
```

`--episodes` is the number of trials; seeds are consecutive, beginning at `--seed`. Policy evaluation is deterministic by default. `--stochastic` samples the policy instead. Each episode lasts at most 750 control steps, or ends earlier on a task failure.

To inspect an interactive replay on a desktop with GUI support:

```powershell
.\.venv\Scripts\python.exe test_quad.py --model runs/pilot/best_model.zip --episodes 3 --scenario randomized --out validation/new_replay.json
```

GUI playback is an inspection tool; the numerical test suite runs headlessly.

### Train a new policy

```powershell
.\.venv\Scripts\python.exe RL_code_quadcopt.py --timesteps 3000000 --n-envs 8 --backend subproc --out runs/hover
```

Use a new output directory for each experiment. Choose `--backend multibody` for shared-world simulation or `--backend dummy` for serial independent worlds. To supply environment parameters, add `--config configs/hover.json`. Curriculum reaches full difficulty at one million transitions by default; `--curriculum-steps 0` starts at full difficulty.

Saving is automatic:

| File in the output directory | Purpose |
| --- | --- |
| `best_model.zip` | Best policy on the fixed validation protocol |
| `final_model.zip` | Policy and optimiser at the end of training |
| `checkpoint_<steps>.zip` | Periodic checkpoint |
| `interrupted_model.zip` | Save on interruption or training failure, when a model exists |
| `config.json` | Environment, observation version, arguments and package versions |
| `best_metrics.json`, `last_validation.json` | Validation KPIs |
| `log_*/progress.csv`, `episodes_*.monitor.csv` | Optimisation and episode logs |

Resume your own completed run with:

```powershell
.\.venv\Scripts\python.exe RL_code_quadcopt.py --resume runs/hover/final_model.zip --timesteps 1000000 --n-envs 8 --backend subproc --out runs/hover
```

`--timesteps` requests **additional transitions**, rounded up to complete PPO rollouts. Resuming restores policy, optimiser and timestep count, then creates new environments; it does not restore the exact interrupted flight or random-generator state. Keep the checkpoint's `config.json`. No VecNormalize file is needed because observation scaling is fixed.

## Simulation throughput

```powershell
.\.venv\Scripts\python.exe benchmark_quad.py --n-envs 1 4 8 --steps 300 --repeats 3 --out validation/new_benchmark.json
```

![Recorded simulation throughput for the rollout backends](docs/assets/throughput.png)

The [saved benchmark](validation/benchmark_results.json) reports medians of three repetitions, with 20 warm-up steps and 300 timed vector steps. At eight environments, it measured approximately **4,035 transitions/s** for `dummy`, **4,436** for `multibody` and **6,758** for `subproc`.

This benchmark measures the environment pipeline with fixed commands. It excludes neural-network inference, optimisation, validation and startup; startup timings are recorded separately. It is not a full-training speed comparison or a portable hardware performance guarantee.

The multibody implementation advances one CPU Bullet world containing independent drones. It is neither GPU physics nor cooperative multi-agent RL. Drone-to-drone collisions are disabled; all copies train the same policy.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
node tests/test_dashboard.cjs
```

Node.js is optional and used only for the offline dashboard smoke test. Python tests cover the Gymnasium API, hover force balance, free fall, motor response, torque signs, coordinate frames, seeded resets, client isolation, timeout handling, backend equivalence, local resets, tanh log-probabilities and checkpoint/optimiser loading. These checks do not establish numerical convergence or real-flight stability.

The [GitHub Actions workflow](.github/workflows/tests.yml) runs these checks and [evidence integrity verification](tools/verify_publication.py) on Windows/CPython 3.12. [Local publication checks](validation/VERIFICATION.md) record the latest verification separately from the saved training experiments.

To regenerate the figures and results summary from the saved JSON, install the optional plotting dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-plots.txt
.\.venv\Scripts\python.exe tools/build_publication_assets.py
.\.venv\Scripts\python.exe tools/verify_publication.py
```

## Scope and limitations

- Geometry, mass distribution, drag and actuator parameters are estimates. In particular, the declared `kf`/`km` units and implied rotor speeds require experimental verification.
- The environment supplies simulator state; a real controller needs state estimation and obtainable rotor-speed measurements. Observation noise covers only selected components and has no sensor bias or drift.
- Motor response is a first-order speed model, without communication dead time, detailed ESC dynamics, battery voltage effects or explicit rotor gyroscopic coupling. Ground effect is optional and **off** in the reported evaluations.
- There is one training seed, no demonstrated hardware transfer, and no controlled comparison against a tuned PID, geometric controller or MPC. The `--baseline` evaluator is a constant nominal-hover command with no feedback.
- Task termination thresholds are operational criteria, not a proof of stability or a certified safe operating region.

## Repository guide

| Path | Role |
| --- | --- |
| `quad_env.py`, `quadrotor.urdf`, `configs/hover.json` | Environment, rigid-body asset and nominal parameters |
| `quad_policy.py`, `RL_code_quadcopt.py` | Bounded actor-critic policy and PPO training |
| `quad_vec_env.py`, `benchmark_quad.py` | Rollout backends and throughput benchmark |
| `quad_kpi.py`, `eval_quad.py`, `test_quad.py` | Physical metrics, evaluation and replay |
| `quadcopter_kpi_dashboard.html` | Offline inspection of schema-v2 evaluation JSON |
| `runs/pilot/`, `validation/` | Selected checkpoint, experiment metadata and saved evidence |
| `tests/` | Physics, integration and dashboard checks |
| `legacy/` | Previous implementation, models and evaluation, retained for provenance |

The legacy `.pth` checkpoints and 20-episode evaluation use different dynamics, observations and KPI definitions. Their numbers should not be combined with the current results.

Further reading: [methodology](docs/METHODOLOGY.md), [results and provenance](docs/RESULTS.md), and the [historical implementation report in Italian](docs/REPORT.md), written for the October 2026 revision. The current results page includes the later 100-episode stress evaluation.

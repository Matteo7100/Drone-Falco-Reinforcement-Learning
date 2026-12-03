# Results and evidence

This page is generated from saved schema-v2 evaluations by `tools/build_publication_assets.py`.
It does not rerun training or replace historical JSON. The public README uses the extended
100-episode stress test; the earlier 30-episode stress file is its exact prefix.

## Control performance

| Scenario | Successes / episodes | Wilson 95% success CI | Survival | Mean position RMSE (m) | Mean final error (cm) | Mean capture time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 30/30 | 88.65-100.00% | 100% | 0.1524 | 5.89 | 1.380 |
| Randomized | 30/30 | 88.65-100.00% | 100% | 0.1681 | 8.88 | 1.395 |
| Stress | 92/100 | 85.00-95.89% | 100% | 0.2008 | 12.46 | 1.597 |

There are 160 scenario-episodes: 30 nominal, 30 randomized and 100 stress. Scenarios reuse
test seeds for comparable initial conditions; the historical stress30 is not an extra sample.
All reported episodes lasted 15 simulated seconds (750 control intervals), with a deterministic policy.
Nominal/randomized use seeds 20000-20029; stress uses 20000-20099. Training used seed 42;
model-selection validation used a separate range starting at 10000.

![Evaluation trajectories and median distance to target](assets/evaluation.png)

### Definitions

- **Success:** complete the episode and continuously satisfy all hover criteria during the final 2 s:
  distance <= 0.3 m, speed <= 0.3 m/s, tilt <= 10 degrees, body-rate norm <= 0.5 rad/s.
- **Survival:** reach timeout without a task failure; does not imply successful hover.
- **Position RMSE:** root mean squared distance across the full episode, including recovery.
- **Final error:** mean distance over the final 5 s of a completed episode. Crashes are not assigned a steady-state error.
- **Capture time:** onset of the first qualifying two-second hover interval (`settling_time_s`).
  It does not certify that the drone stays settled for the rest of the episode.
- Means weight episodes equally. The Wilson interval describes finite test samples under this simulated
  distribution; it does not measure variability across independent training runs or real aircraft.

### Source files

- [Nominal - 30 episodes](../validation/pilot_nominal_eval.json)
- [Randomized - 30 episodes](../validation/pilot_randomized_eval.json)
- [Stress - 100 episodes, current headline result](../validation/pilot_stress_100.json)
- [Stress - 30 episodes, historical subset](../validation/pilot_stress_eval.json)
- [Machine-readable summary, hashes and configuration](../validation/published_summary.json)

Download a source JSON (Raw/Download on GitHub) and load it into the offline dashboard.
The saved trajectories contain physical positions and timestamps, rather than reconstructed noisy observations.

## Simulation throughput

These are saved results from a fixed zero-action workload, not new performance measurements
made while preparing this publication. Each configuration uses 20 warmup vector steps,
300 timed vector steps and 3 repeats; the table reports the median aggregate transitions/s.
Randomization is disabled and curriculum is zero. Startup, policy inference, PPO optimization
and validation are excluded. The original file does not record CPU/OS specifications, so
the values are descriptive of that historical run rather than a portable hardware comparison.

| Backend | Environments | Median transitions/s | Mean startup (s) |
| --- | ---: | ---: | ---: |
| dummy | 1 | 3686 | 0.009 |
| dummy | 4 | 3905 | 0.029 |
| dummy | 8 | 4035 | 0.058 |
| multibody | 1 | 4083 | 0.008 |
| multibody | 4 | 4094 | 0.009 |
| multibody | 8 | 4436 | 0.010 |
| subproc | 1 | 1901 | 1.599 |
| subproc | 4 | 5942 | 1.718 |
| subproc | 8 | 6758 | 2.484 |

![Throughput by backend and environment count](assets/throughput.png)

At eight environments, subprocess execution is about 1.67x serial and shared-world batching
about 1.10x serial. Multiple environments collect data for one shared policy, not competing agents.
These environment rates are not training throughput or inference latency on a flight computer.

## Checkpoint provenance and reproducibility

The included [checkpoint](../runs/pilot/best_model.zip) has 1,001,472 training transitions.
The original run used eight multibody environments to 262,144 transitions, then resumed with
eight subprocess environments. The saved best and final models are byte-identical locally;
only the best model is published to avoid a duplicate binary.

The adjacent [configuration](../runs/pilot/config.json) records the first invocation.
The [resume metadata](../runs/pilot/resume_1791233545752964900.json) records the second.
The [training summary](../runs/pilot/training_summary.json) records the last invocation's duration,
not total wall time across both invocations. Best-model validation used five episodes;
the trainer's current default is ten.

Current checkpoint SHA-256:

```text
777fa6978b6440b4c62de30b9acab652fe146a75a13f6a70ee6574dc36e65221
```

The original evaluation files did not store a checkpoint hash. Their metadata and a fresh
three-episode headless check support the link to the supplied checkpoint; the publication
manifest records hashes now without claiming that they were recorded at evaluation time.
Cross-platform floating-point and package differences can affect exact reproduction.

Historical replay/debug files are not included in the headline evidence. A local GUI replay
artifact differs from the headless evaluation for matching seeds; GUI/headless equivalence
has not been established. The published results describe headless evaluation.

See [methodology and modelling limits](METHODOLOGY.md) for physics assumptions, reward,
KPI semantics and experiments still needed before hardware transfer.

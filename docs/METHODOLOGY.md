# Methodology

This document describes the current implementation in the repository. [RESULTS.md](RESULTS.md) documents the saved experiments. Physical constants are modelling assumptions until identified against hardware.

## Task, state and observations

The drone starts airborne near the target `(0, 0, 3)` m. It receives direct commands for four motors; there is no inner PID stabilisation loop. A full episode is 15 s. Physics uses 4 ms steps and control uses 20 ms steps, so every action spans five physics updates.

At full curriculum difficulty, each initial position coordinate is uniformly perturbed by up to 0.70 m. Roll/pitch are perturbed by up to 0.20 rad, yaw by 0.30 rad, linear velocity by 0.30 m/s per component and body rates by 0.20 rad/s per component. Even the nominal evaluation retains these initial perturbations.

| Observation indices | Quantity | Scaling |
| --- | --- | --- |
| `0:3` | Target minus position, world frame | Divide by 3 m |
| `3:12` | Body-to-world rotation matrix, row-major | None |
| `12:15` | Linear velocity, world frame | Divide by 3 m/s |
| `15:18` | Angular velocity, body frame | Divide by 10 rad/s |
| `18:22` | Actual rotor speeds | Divide by nominal maximum rotor speed |
| `22:26` | Previous motor command | Range `[-1, 1]` |

The observation is a 26-component float32 vector with fixed scaling and no observation clipping. Wind and episode-specific physical parameters are hidden. The feed-forward policy therefore operates with partial observability; observing rotor speeds helps expose actuator memory but does not reveal the whole physical state.

## Rigid-body model and frames

The URDF contains one rigid body with a central box and crossed arms. Nominal mass is 4 kg. Rotor positions in the body frame are `(a,a,0)`, `(-a,a,0)`, `(-a,-a,0)` and `(a,-a,0)`, with `a = 0.15/sqrt(2)` m.

The nominal principal moments are `(0.02095, 0.02725, 0.045)` kg m². They follow a 3 kg uniform box of dimensions 0.24 x 0.18 x 0.08 m plus four 0.25 kg point masses at the rotor centres:

```text
Ixx = 3/12 * (0.18² + 0.08²) + 1 * 0.15²/2
Iyy = 3/12 * (0.24² + 0.08²) + 1 * 0.15²/2
Izz = 3/12 * (0.24² + 0.18²) + 1 * 0.15²
```

The centre of mass is assumed at the geometric centre and products of inertia are zero. These are geometric estimates. Geometry, rotor coordinates and inertia are currently configured separately; editing the visual model does not automatically recompute the physical tensor. At reset, `changeDynamics` explicitly applies the episode's mass and inertia to Bullet.

World +Z points upward and gravity is `(0,0,-9.81)` m/s². `R` maps body vectors into the world. Bullet quaternion ordering is `(x,y,z,w)`; its world-frame angular velocity is converted using `R.T @ omega_world`.

Each rotor applies `(0,0,F_i)` at its own body-frame position. Bullet generates roll/pitch moments through `r_i x F_i`; the implementation separately applies the alternating reaction torque `sum(spin_i * km * gain_i * omega_i²)` about body Z. Gravity is set in the Bullet world, not manually integrated again. Automatic Bullet damping is zero; the model adds explicit drag and angular damping.

## Actuator dynamics

For action `a_i` in `[-1,1]`, zero represents nominal hover thrust `Fh = m_nom*g/4 = 9.81 N`. Negative actions interpolate towards zero thrust; positive actions interpolate towards the nominal 30 N maximum per motor:

```text
Fcmd = Fh + a*(Fmax-Fh)  if a >= 0
Fcmd = Fh + a*Fh         if a < 0
omega_cmd = sqrt(Fcmd / kf_nom)
```

At each physics step, rotor speed follows a first-order model with the exact constant-command update:

```text
domega/dt = (omega_cmd - omega)/tau_m
omega_next = omega_cmd + (omega - omega_cmd)*exp(-dt/tau_m)
F_i = kf_episode * gain_i * omega_i²
```

The code uses `-expm1(-dt/tau_m)` for a numerically accurate update factor. Nominal `tau_m` is 40 ms. Response starts immediately and approaches the target gradually; this is actuator lag, not a communication dead time. The same sampled time constant applies to all motors, while gains are sampled individually. Acceleration and deceleration share the same model. Rotors start at nominal hover speed because episodes begin in flight.

The 30 N limit is nominal: randomised `kf` and gains can change actual maximum thrust. There is no separate clipping of the realised force. The piecewise action map is asymmetric about nominal hover, so symmetric action noise need not produce symmetric force variation.

Declared coefficients are `kf = 6.11e-8 N/(rad/s)²` and `km = 1.5e-9 Nm/(rad/s)²`. They imply roughly 121,000 rpm at nominal hover and require a unit and physical identification check. Internal consistency of the command mapping does not establish plausible real rotor speeds. Detailed ESC dynamics, battery voltage, pure command delay, blade dynamics and explicit rotor gyroscopic effects are absent.

## Wind, drag and randomisation

Wind is a three-dimensional world-frame air-velocity vector. Each component follows a zero-mean Ornstein-Uhlenbeck process with exact discrete stationary variance:

```text
rho = exp(-dt/tau_w)
wind_next = rho*wind + sigma_w*sqrt(1-rho²)*epsilon
epsilon ~ Normal(0, I3), tau_w = 1.5 s
```

Initial wind is sampled from its stationary distribution. Equal independent component variances give no prevailing direction and include vertical disturbances. The model has temporal correlation but no spatial turbulence field. At full difficulty, `sigma_w = 0.8 m/s` per component in randomised evaluation and `2.0 m/s` in stress evaluation. These values are standard deviations, not constant wind speeds or maxima. With `randomize=False`, wind is disabled through the shared randomisation scale.

Drag uses relative air velocity in the body frame:

```text
v_rel = R.T @ (v_world - wind_world)
F_drag = -drag_scale * (0.15*v_rel + 0.08*abs(v_rel)*v_rel)
tau_damping = -0.002*body_rates
```

The quadratic term is componentwise, with equal coefficients on all body axes. Drag acts at the centre, so it introduces no centre-of-pressure moment. This is a reduced model, not identified aerodynamic coefficients or CFD.

At full difficulty, once per episode:

| Parameter | Distribution relative to nominal |
| --- | --- |
| Mass | Uniform +/-10% |
| Principal inertia | Mass ratio times a common uniform +/-15% factor |
| `kf` | Uniform +/-5% |
| Individual motor gain | Independent uniform +/-3% |
| Motor time constant | Uniform +/-20% |
| Drag scale | Uniform +/-20% |

The combined inertia range is approximately 0.765-1.265 of nominal. `km` itself is not randomised, although motor gains also multiply yaw torque. All sampled physical parameters stay constant within an episode.

Curriculum difficulty grows with absolute training transitions to a maximum at one million, rounded to 1% increments. Changes apply at subsequent resets. It scales physical uncertainty, wind and initial disturbances; it is not success-adaptive. Validation always uses full difficulty.

Observation noise is off by default. Stress adds independent Gaussian noise with standard deviation 0.01 in scaled observation units to position error, linear velocity and body rates: approximately 0.03 m, 0.03 m/s and 0.10 rad/s per component. Orientation, rotor speeds and action history remain noise-free. There is no sensor bias, drift, filtering or delayed estimation. KPIs read simulator telemetry, not noisy observations.

An empirical near-ground thrust multiplier is optional and off in the reported experiments. It is not a validated landing or rotor-ground interaction model. Drone-to-drone downwash is not modelled.

## Actor-critic and PPO

Stable-Baselines3 supplies PPO, rollout storage, Generalised Advantage Estimation, minibatch updates, logging and serialisation. The repository supplies the environment, bounded action distribution, multibody backend, curriculum, validation protocol and metrics.

The actor and critic have separate trainable MLPs:

```text
actor:  26 -> 128 (Tanh) -> 128 (Tanh) -> 4 latent means
critic: 26 -> 128 (Tanh) -> 128 (Tanh) -> 1 value estimate
```

Four learned, state-independent `log_std` parameters define the actor's diagonal Gaussian. Actions are `tanh(u)` for a Gaussian sample `u`. The custom policy uses SB3's `SquashedDiagGaussianDistribution`, including the change-of-variables correction in log-probabilities. Deterministic inference returns `tanh(mu)`, which is not generally the mathematical mean of the transformed distribution. One Adam optimiser contains both networks and `log_std`; the hidden actor and critic weights are separate.

The critic approximates discounted return and supplies a value baseline for advantage estimation. This mathematical baseline differs from the **experimental baseline**: `eval_quad.py --baseline` applies four constant zero actions, giving nominal hover commands with no feedback. No tuned PID or classical-controller comparison has been demonstrated.

| PPO setting | Value |
| --- | --- |
| Environments / steps per environment | 8 / 256 |
| Transitions per rollout / minibatch | 2048 / 256 |
| Maximum epochs per rollout | 10 |
| Learning rate | Constant `3e-4` |
| Discount / GAE lambda | `0.995` / `0.95` |
| Policy clipping / value clipping | `0.2` / disabled |
| Value coefficient / entropy coefficient | `0.5` / `0` |
| Maximum gradient norm / target KL | `0.5` / `0.02` |
| Initial `log_std` | `-2` |

SB3 standardises advantages per minibatch. Its clipped actor surrogate limits incentives for large policy changes; it is not a flight-stability guarantee. Value regression uses lambda-return targets. The total loss combines actor loss and 0.5 times value MSE, with no explicit entropy bonus at the configured zero coefficient. Sampling still supplies exploration. Approximate KL above 1.5 times the target can stop remaining updates on a rollout.

Physical failures are `terminated`; time limits are `truncated`. Vector environments preserve `terminal_observation` before resetting. SB3 bootstraps timeout values from that final observation rather than the next episode's reset.

## Reward and independent task criteria

For distance `d` in metres, velocity `v`, tilt `alpha` in radians, yaw `psi`, body rates `Omega`, action `a` and previous action `a_prev`:

```text
q = 2*exp(-2*d²) - 0.3*min(d²,25)
    - 0.2*||v||² - 0.5*alpha² - 0.05*(1-cos(psi))
    - 0.02*||Omega||² - 0.02*mean(a²)
    - 0.05*mean((a-a_prev)²) + 1[hover]
reward = control_dt*q - 10[physical task failure]
```

The weights are heuristic. Effort is a command penalty, not electrical energy. Hover requires distance <= 0.30 m, speed <= 0.30 m/s, tilt <= 10 degrees and angular speed <= 0.50 rad/s simultaneously. Success requires these criteria continuously over the final two seconds of a complete episode. There is no additional terminal success reward.

Failures include contact with the plane or altitude below 0.08 m, tilt above 75 degrees, distance above 5 m, or altitude above 10 m. These are task boundaries, not a demonstrated region of attraction or numerical stability proof.

## Rollout backends and benchmark

`dummy` steps independent Bullet clients serially. `subproc` uses spawned processes with separate worlds. `multibody` uses a shared Bullet world with bodies spaced 12 m apart and mutual collisions disabled. It applies forces to every drone, steps the world once, then reads each state, for five substeps per action. Finished episodes reset only their own body. Each copy maintains its own random generator, wind, actuator state and episode counters.

All environments collect experience for one shared policy. Shared-world batching is CPU physics and is not cooperative multi-agent RL or GPU simulation. Backend equivalence is tested under specified seeds/actions and tolerances.

The saved throughput benchmark uses nominal physics, curriculum zero, fixed zero actions, 20 warm-up steps and 300 timed vector steps, repeated three times. It reports `steps * n_envs / elapsed_seconds`; startup is timed separately. It excludes policy inference, optimisation and validation. Hardware details were not recorded comprehensively, so the numbers describe the saved workload rather than a portable performance claim.

## Evaluation, KPIs and provenance

Nominal evaluation disables physical randomisation and wind. Randomised evaluation enables the full intervals and 0.8 m/s component wind standard deviation. Stress uses the same intervals with 2.0 m/s component wind standard deviation and selected-component observation noise. All scenarios keep full initial perturbations and use deterministic policy inference unless requested otherwise.

Validation uses seeds beginning at 10,000. The saved test evaluations begin at 20,000, incremented per episode. Matching seeds across scenarios provide matched initial test conditions; repeating an episode in an expanded file does not create independent evidence. The 100-episode stress file contains the original 30 episodes and extends their seed range.

`episode_kpis()` reads post-control simulator telemetry. The first sample is at 0.02 s, not zero. Important definitions:

| Metric | Definition |
| --- | --- |
| Position RMSE | `sqrt(mean(distance²))` over the episode |
| Steady-state error | Mean distance over the final five seconds, only for surviving episodes lasting at least five seconds |
| Settling time | Start of the first continuous two-second valid hover interval |
| Hover time / fraction | Duration / fraction satisfying all four hover criteria |
| Post-capture maximum error | Maximum distance after first entry into the position threshold |
| Effort | Mean sum of squared commands |
| Action slew | RMS command change divided by control timestep |
| Saturation fraction | Motor-sample fraction with absolute command >= 0.98 |

Settling time does not guarantee hover remains valid forever afterward; final success is checked separately. The legacy `overshoot_m` alias is an unsigned post-capture distance, not a signed single-axis step overshoot. The induced-power integral is a relative `F^1.5` proxy, not measured electrical energy.

Aggregates average per-episode metrics, with valid counts for nullable fields. Failed short trajectories can have deceptively small RMSE, which is why model selection prioritises `(success_rate, survival_rate, -position_rmse_mean)` lexicographically. Wilson 95% binomial intervals quantify finite test-sample uncertainty, not uncertainty in real-world physics or across training seeds.

The pilot used seed 42, eight shared-world environments for 262,144 transitions, then eight subprocess environments to reach 1,001,472. Read both the original `runs/pilot/config.json` and resume metadata to reconstruct the invocation history. `training_summary.json` describes the final invocation and is not total wall-clock training time. Restoring a checkpoint preserves optimiser and model state but creates new simulator episodes.

## Evidence still needed

The project has no demonstrated hardware transfer, classical-controller comparison, multi-seed learning study or timestep-convergence study. Priorities are unit verification and identification of actuator coefficients, measured geometry/inertia, obtainable state-estimation signals, latency/battery modelling, controlled ablations and comparison with tuned classical controllers. Passing API and physics checks and achieving the simulated task are useful evidence within this scope; neither certifies real-flight stability.

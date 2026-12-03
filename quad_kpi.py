"""KPIs computed from unclipped SI telemetry; no observation reconstruction."""
import math
import numpy as np


def episode_kpis(samples, rewards, config):
    if not samples:
        raise ValueError('at least one telemetry sample required')
    dt, n = config.control_dt, len(samples)
    d = np.array([s['dist'] for s in samples])
    pos = np.array([s['position'] for s in samples])
    actions = np.array([s['action'] for s in samples])
    hover = np.array([s['hover'] for s in samples], dtype=bool)
    hold = math.ceil(config.success_hold_s / dt)
    streak = longest = 0
    settling = None
    for i, valid in enumerate(hover):
        streak = streak + 1 if valid else 0
        longest = max(longest, streak)
        if streak >= hold and settling is None:
            settling = (i - hold + 2) * dt  # telemetry at t=dt, not t=0
    last_n = min(n, math.ceil(5 / dt))
    # Terminal stability is null for failed/short episodes; do not call crashes steady state.
    survived = samples[-1]['termination'] == 'timeout'
    tail_error = float(np.mean(d[-last_n:]))
    thrust = np.array([s['thrusts'] for s in samples])
    first_reach = np.flatnonzero(d <= config.hover_radius)
    excursion = float(np.max(d[first_reach[0]:])) if len(first_reach) else None
    delta_action = np.diff(np.vstack((np.zeros((1, 4)), actions)), axis=0)
    return {
        'total_reward': float(sum(rewards)), 'episode_length': n, 'duration_s': n * dt,
        'termination': samples[-1]['termination'], 'success': bool(samples[-1]['is_success'] and survived),
        'hover_time_s': float(np.sum(hover) * dt), 'hover_fraction': float(np.mean(hover)),
        'longest_hover_s': longest * dt, 'settling_time_s': settling,
        'position_rmse_m': float(np.sqrt(np.mean(d ** 2))),
        'axis_rmse_m': np.sqrt(np.mean((pos - np.array(config.target)) ** 2, axis=0)).tolist(),
        'p95_error_m': float(np.quantile(d, .95)), 'max_error_m': float(np.max(d)),
        'tail_error_m': tail_error,
        'steady_state_error_m': tail_error if survived and n * dt >= 5 else None,
        'post_capture_max_error_m': excursion, 'overshoot_m': excursion,  # legacy dashboard alias
        'max_tilt_deg': float(np.degrees(max(s['tilt'] for s in samples))),
        'mean_tilt_deg': float(np.degrees(np.mean([s['tilt'] for s in samples]))),
        'yaw_rmse_deg': float(np.degrees(np.sqrt(np.mean([s['yaw'] ** 2 for s in samples])))),
        'mean_speed_ms': float(np.mean([s['speed'] for s in samples])),
        'mean_ang_speed_rads': float(np.mean([s['angular_speed'] for s in samples])),
        'ctrl_effort': float(np.mean(np.sum(actions ** 2, axis=1))),
        'action_slew_rms_per_s': float(np.sqrt(np.mean((delta_action / dt) ** 2))),
        'saturation_fraction': float(np.mean(np.abs(actions) >= .98)),
        'thrust_impulse_ns': float(np.sum(thrust) * dt),
        # Proxy only: F^(3/2) tracks ideal induced power; no electrical energy claim.
        'induced_power_proxy_integral': float(np.sum(thrust ** 1.5) * dt),
        'dist_to_target': d.tolist(), 'pos_trajectory': pos.tolist(),
        'time_s': ((np.arange(n) + 1) * dt).tolist(),
    }


def aggregate(episodes):
    if not episodes:
        raise ValueError('episodes must not be empty')
    agg = {}
    keys = [k for k, v in episodes[0].items() if k != 'seed'
            and isinstance(v, (int, float)) and not isinstance(v, bool)]
    # Include nullable fields even if the first episode failed to achieve them.
    keys += ['settling_time_s', 'steady_state_error_m', 'post_capture_max_error_m', 'overshoot_m']
    for key in set(keys):
        vals = [ep[key] for ep in episodes if ep[key] is not None]
        for label, fn in [('mean', np.mean), ('std', np.std), ('min', np.min), ('max', np.max)]:
            agg[f'{key}_{label}'] = float(fn(vals)) if vals else None
        agg[f'{key}_count'] = len(vals)
    count = len(episodes)
    successes = sum(ep['success'] for ep in episodes)
    rate = successes / count
    agg['success_rate'] = rate
    # Wilson 95% binomial interval, meaningful even at 0/n and n/n.
    z = 1.959963984540054
    denom = 1 + z * z / count
    centre = (rate + z * z / (2 * count)) / denom
    radius = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count ** 2)) / denom
    agg['success_ci95'] = [max(0., centre - radius), min(1., centre + radius)]
    for reason in ('timeout', 'flip', 'collision', 'out_of_bounds'):
        agg[f'{reason}_rate'] = sum(ep['termination'] == reason for ep in episodes) / count
    agg['survival_rate'] = agg['timeout_rate']
    agg['settling_time_s_success'] = sum(ep['settling_time_s'] is not None for ep in episodes) / count
    return agg

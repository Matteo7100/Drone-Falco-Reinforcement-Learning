"""Reproducible held-out evaluation and standalone JSON telemetry export."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
from stable_baselines3 import PPO
from quad_env import QuadConfig, QuadcopterEnv
from quad_kpi import aggregate, episode_kpis


def load_config(model_path):
    path = Path(model_path)
    if path.suffix == '.pth':
        raise ValueError('Legacy .pth models use a different observation/dynamics. Retrain to .zip.')
    cfg_path = path.parent / 'config.json'
    if not cfg_path.is_file():
        raise FileNotFoundError(f'Missing checkpoint configuration: {cfg_path}')
    data = json.loads(cfg_path.read_text(encoding='utf-8'))
    if data.get('observation_version') != QuadcopterEnv.observation_version:
        raise ValueError('Incompatible observation schema')
    return QuadConfig.from_dict(data['environment'])


def run_episode(env, model=None, seed=10000, deterministic=True, slow=0, reset_options=None):
    obs, _ = env.reset(seed=seed, options=reset_options)
    samples, rewards = [], []
    while True:
        action = np.zeros(4) if model is None else model.predict(obs, deterministic=deterministic)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        samples.append(info)
        rewards.append(reward)
        if env.render_mode:
            env.render()
        if slow > 0:
            time.sleep(slow)
        if terminated or truncated:
            break
    result = episode_kpis(samples, rewards, env.config)
    result['seed'] = seed
    return result


def evaluate(model, config, episodes=20, seed=10000, render=False, slow=0, deterministic=True):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    env = QuadcopterEnv(render=render, config=config)
    try:
        results = [run_episode(env, model, seed + i, deterministic, slow) for i in range(episodes)]
    finally:
        env.close()
    return {'schema_version': 2, 'n_episodes': episodes, 'control_dt': config.control_dt,
            'training_timesteps': getattr(model, 'num_timesteps', 0),
            'environment': config.to_dict(), 'aggregate': aggregate(results), 'episodes': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='runs/hover/best_model.zip')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20000)  # validation uses 10000; test uses 20000
    parser.add_argument('--out', default='eval_results_v2.json')
    parser.add_argument('--scenario', choices=['nominal', 'randomized', 'stress'], default='randomized')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--slow', type=float, default=0)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--baseline', action='store_true', help='zero-action open-loop reference')
    args = parser.parse_args()
    config = QuadConfig() if args.baseline else load_config(args.model)
    config = replace(config, curriculum=1., randomize=args.scenario != 'nominal',
                     wind_std=2.0 if args.scenario == 'stress' else config.wind_std,
                     sensor_noise=.01 if args.scenario == 'stress' else config.sensor_noise)
    model = None if args.baseline else PPO.load(args.model, device='cpu')
    result = evaluate(model, config, args.episodes, args.seed, args.render, args.slow, not args.stochastic)
    result.update(model='zero-action baseline' if args.baseline else args.model,
                  scenario=args.scenario, deterministic=not args.stochastic, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    a = result['aggregate']
    print(f"Success={a['success_rate']:.1%}; survival={a['survival_rate']:.1%}; "
          f"RMSE={a['position_rmse_m_mean']:.3f} m; settling={a['settling_time_s_mean']} s")
    print(f'Results: {out.resolve()}')


if __name__ == '__main__':
    main()

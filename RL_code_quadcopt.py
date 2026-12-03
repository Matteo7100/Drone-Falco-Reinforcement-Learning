"""PPO training with independent rollouts, held-out KPI selection and resumable saves."""
import argparse
from dataclasses import replace
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import time
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from quad_env import QuadConfig, QuadcopterEnv
from quad_policy import SquashedActorCriticPolicy
from quad_vec_env import make_vec_env
from eval_quad import evaluate, load_config


class TrainingCallback(BaseCallback):
    def __init__(self, output, config, eval_every, eval_episodes, checkpoint_every, curriculum_steps):
        super().__init__()
        self.output, self.config = Path(output), config
        self.eval_every, self.eval_episodes = eval_every, eval_episodes
        self.checkpoint_every, self.curriculum_steps = checkpoint_every, curriculum_steps
        self.last_eval = self.last_checkpoint = 0
        self.last_curriculum = -1
        self.best_score = (-1., -1., -float('inf'))
        best_file = self.output / 'best_metrics.json'
        if best_file.exists():
            self.best_score = tuple(json.loads(best_file.read_text(encoding='utf-8'))['selection_score'])

    def _on_training_start(self):
        self.last_eval = self.last_checkpoint = self.model.num_timesteps
        self._curriculum()
        best_file = self.output / 'best_metrics.json'
        if best_file.exists():
            previous = json.loads(best_file.read_text(encoding='utf-8'))
            # Re-score the existing best on the same validation protocol if its size changed.
            if previous['n_episodes'] != self.eval_episodes:
                best = PPO.load(self.output / 'best_model.zip', device='cpu')
                result = evaluate(best, replace(self.config, curriculum=1.),
                                  episodes=self.eval_episodes, seed=10000)
                a = result['aggregate']
                self.best_score = (a['success_rate'], a['survival_rate'], -a['position_rmse_m_mean'])
                result.update(timesteps=best.num_timesteps, selection_score=self.best_score)
                best_file.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')

    def _curriculum(self):
        level = 1. if self.curriculum_steps == 0 else min(1., self.model.num_timesteps / self.curriculum_steps)
        # Reduce process IPC: update at 1% increments, applied on each environment's next reset.
        level = round(level, 2)
        if level != self.last_curriculum:
            self.training_env.env_method('set_curriculum', level)
            self.last_curriculum = level
            self.logger.record('task/curriculum', level)

    def validate(self):
        result = evaluate(self.model, replace(self.config, curriculum=1.),
                          episodes=self.eval_episodes, seed=10000)
        a = result['aggregate']
        # Survival matters before comparing trajectory error of crashes vs full episodes.
        score = (a['success_rate'], a['survival_rate'], -a['position_rmse_m_mean'])
        result.update(timesteps=self.model.num_timesteps, selection_score=score)
        (self.output / 'last_validation.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        for key in ('success_rate', 'survival_rate', 'position_rmse_m_mean', 'hover_fraction_mean'):
            self.logger.record(f'validation/{key}', a[key])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output / 'best_model')
            (self.output / 'best_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(f"Validation @ {self.model.num_timesteps}: success={a['success_rate']:.1%}, "
              f"survival={a['survival_rate']:.1%}, RMSE={a['position_rmse_m_mean']:.3f}m", flush=True)

    def _on_step(self):
        self._curriculum()
        if self.model.num_timesteps - self.last_checkpoint >= self.checkpoint_every:
            self.model.save(self.output / f'checkpoint_{self.model.num_timesteps}')
            self.last_checkpoint = self.model.num_timesteps
        if self.model.num_timesteps - self.last_eval >= self.eval_every:
            self.validate()
            self.last_eval = self.model.num_timesteps
        return True

    def _on_training_end(self):
        self.validate()


def train(args):
    if min(args.timesteps, args.n_envs, args.n_steps, args.batch_size, args.eval_every,
           args.eval_episodes, args.checkpoint_every, args.threads) < 1 or args.curriculum_steps < 0:
        raise ValueError('training counts must be positive; curriculum steps may be zero')
    if args.resume and args.config:
        raise ValueError('resume uses the checkpoint environment; --config is not allowed')
    if args.resume:
        config = load_config(args.resume)
    else:
        config = QuadConfig.from_dict(json.loads(Path(args.config).read_text(encoding='utf-8'))) if args.config else QuadConfig()
    output = Path(args.out)
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f'{output} is nonempty: use a new --out or --resume')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    metadata = {'observation_version': QuadcopterEnv.observation_version,
                'environment': config.to_dict(), 'arguments': vars(args),
                'versions': {pkg: version(pkg) for pkg in ('numpy', 'torch', 'pybullet', 'gymnasium', 'stable-baselines3')}}
    if not args.resume:
        (output / 'config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    else:
        cfg_file = output / 'config.json'
        if cfg_file.exists():
            previous = json.loads(cfg_file.read_text(encoding='utf-8'))
            if QuadConfig.from_dict(previous['environment']) != config:
                raise ValueError('output belongs to a different environment')
        else:
            cfg_file.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        (output / f'resume_{time.time_ns()}.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    initial_level = 1. if args.curriculum_steps == 0 else 0.
    env = make_vec_env(args.n_envs, args.backend, replace(config, curriculum=initial_level), args.seed,
                       str(output / f'episodes_{time.time_ns()}'))
    model = None
    started = time.perf_counter()
    status = 'initializing'
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device=args.device)
            level = 1. if args.curriculum_steps == 0 else min(1., model.num_timesteps / args.curriculum_steps)
            env.env_method('set_curriculum', level)
        else:
            if args.n_steps * args.n_envs < 2 or args.batch_size < 2:
                raise ValueError('PPO rollout and minibatch sizes must be >= 2')
            if args.n_steps * args.n_envs % args.batch_size:
                raise ValueError('batch-size must divide n-steps * n-envs')
            model = PPO(SquashedActorCriticPolicy, env, device=args.device, seed=args.seed,
                        n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=10,
                        learning_rate=3e-4, gamma=.995, gae_lambda=.95, clip_range=.2,
                        ent_coef=0., vf_coef=.5, max_grad_norm=.5, target_kl=.02,
                        policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]),
                                       'activation_fn': torch.nn.Tanh, 'log_std_init': -2.}, verbose=1)
        model.set_logger(configure(str(output / f'log_{time.time_ns()}'), ['stdout', 'csv']))
        callback = TrainingCallback(output, config, args.eval_every, args.eval_episodes,
                                    args.checkpoint_every, args.curriculum_steps)
        status = 'running'
        model.learn(total_timesteps=args.timesteps, callback=callback, reset_num_timesteps=not bool(args.resume))
        status = 'completed'
    except KeyboardInterrupt:
        status = 'interrupted'
        print('Interrupted: saving current policy and optimizer.', flush=True)
    except Exception:
        status = 'failed'
        raise
    finally:
        if model is not None:
            model.save(output / ('final_model' if status == 'completed' else 'interrupted_model'))
        env.close()
        summary = {'status': status, 'elapsed_s': time.perf_counter() - started,
                   'timesteps': model.num_timesteps if model is not None else 0}
        (output / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved model and configuration in {output.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timesteps', type=int, default=3_000_000, help='additional transitions; complete rollout is rounded up')
    parser.add_argument('--n-envs', type=int, default=8)
    parser.add_argument('--backend', choices=['dummy', 'subproc', 'multibody'], default='multibody')
    parser.add_argument('--n-steps', type=int, default=256, help='per environment, per PPO rollout')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', default='runs/hover')
    parser.add_argument('--config', help='JSON containing QuadConfig fields')
    parser.add_argument('--resume', help='saved SB3 .zip; includes optimizer state')
    parser.add_argument('--eval-every', type=int, default=50_000)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--checkpoint-every', type=int, default=100_000)
    parser.add_argument('--curriculum-steps', type=int, default=1_000_000, help='absolute transitions to full difficulty, 0 disables ramp')
    train(parser.parse_args())


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()

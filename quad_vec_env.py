"""Independent rollouts: serial clients, spawned processes, or a shared Bullet world."""
from functools import partial
import numpy as np
import pybullet as p
from stable_baselines3.common.vec_env import VecEnv, DummyVecEnv, SubprocVecEnv, VecMonitor
from quad_env import QuadConfig, QuadcopterEnv, create_world


class MultiBodyVecEnv(VecEnv):
    """N isolated rigid bodies, one world step per physics tick, batched policy inference.

    This is shared-world batching, not GPU physics or cooperative multi-agent RL.
    A reset affects only its body's state; drone-drone collisions are disabled.
    """
    def __init__(self, num_envs, config=None):
        if num_envs < 1:
            raise ValueError('num_envs must be positive')
        c = config or QuadConfig()
        self.client, self.plane = create_world(c)
        self.closed = False
        p.setCollisionFilterGroupMask(self.plane, -1, 1, 2, physicsClientId=self.client)
        self.envs = [QuadcopterEnv(config=c, client=self.client, plane=self.plane,
                                 origin=(12 * i, 0, 0)) for i in range(num_envs)]
        for env in self.envs:
            p.setCollisionFilterGroupMask(env.drone, -1, 2, 1, physicsClientId=self.client)
        self.actions = None
        super().__init__(num_envs, self.envs[0].observation_space, self.envs[0].action_space)

    def reset(self):
        observations = []
        for i, env in enumerate(self.envs):
            obs, self.reset_infos[i] = env.reset(seed=self._seeds[i], options=self._options[i])
            observations.append(obs)
        self._reset_seeds()
        self._reset_options()
        self.actions = None
        return np.stack(observations)

    def step_async(self, actions):
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (self.num_envs, 4) or not np.isfinite(actions).all():
            raise ValueError('actions require shape (num_envs, 4) and finite values')
        self.actions = actions.copy()

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError('call step_async before step_wait')
        for env, action in zip(self.envs, self.actions):
            env._prepare_action(action)
        for _ in range(self.envs[0].substeps):
            for env in self.envs:
                env._apply_forces()
            p.stepSimulation(physicsClientId=self.client)
            for env in self.envs:
                env._refresh_state()
        observations, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env._finish_step()
            done = terminated or truncated
            info['TimeLimit.truncated'] = truncated and not terminated
            if done:
                info['terminal_observation'] = obs.copy()
                obs, self.reset_infos[i] = env.reset()
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        self.actions = None
        return np.stack(observations), np.asarray(rewards, dtype=np.float32), np.asarray(dones), infos

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.envs[i], attr_name) for i in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        for i in self._get_indices(indices):
            setattr(self.envs[i], attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self.envs[i], method_name)(*method_args, **method_kwargs)
                for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def close(self):
        if not self.closed:
            for env in self.envs:
                env.close()
            if p.isConnected(self.client):
                p.disconnect(self.client)
            self.closed = True


def make_vec_env(num_envs=8, backend='multibody', config=None, seed=42, monitor_file=None):
    if num_envs < 1:
        raise ValueError('num_envs must be positive')
    config = config or QuadConfig()
    if backend == 'multibody':
        env = MultiBodyVecEnv(num_envs, config)
    elif backend in ('dummy', 'subproc'):
        factories = [partial(QuadcopterEnv, config=config) for _ in range(num_envs)]
        env = (SubprocVecEnv(factories, start_method='spawn') if backend == 'subproc'
               else DummyVecEnv(factories))
    else:
        raise ValueError(f'Unknown backend: {backend}')
    env.seed(seed)
    return VecMonitor(env, filename=monitor_file, info_keywords=('is_success',))

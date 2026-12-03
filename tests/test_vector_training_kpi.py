from dataclasses import replace
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from quad_env import QuadConfig, QuadcopterEnv
from quad_kpi import episode_kpis, aggregate
from quad_policy import SquashedActorCriticPolicy
from quad_vec_env import MultiBodyVecEnv, make_vec_env


def test_shared_world_matches_independent():
    c = replace(QuadConfig(), randomize=False, curriculum=.1, wind_std=0)
    shared = MultiBodyVecEnv(2, c)
    single = [QuadcopterEnv(config=c) for _ in range(2)]
    try:
        shared.seed(123)
        observations = shared.reset()
        for i, env in enumerate(single):
            np.testing.assert_allclose(observations[i], env.reset(seed=123 + i)[0], atol=1e-6)
        for _ in range(10):
            actions = np.array([[.01, -.01, .01, -.01], [0, 0, 0, 0]])
            actual, rewards, dones, _ = shared.step(actions)
            for i, env in enumerate(single):
                expected, reward, terminated, truncated, _ = env.step(actions[i])
                np.testing.assert_allclose(actual[i], expected, atol=1e-6)
                assert rewards[i] == pytest.approx(reward, abs=1e-7)
                assert dones[i] == (terminated or truncated)
    finally:
        shared.close()
        for env in single:
            env.close()


def test_shared_world_terminal_observation_and_local_reset():
    c = replace(QuadConfig(), randomize=False, wind_std=0, curriculum=0., episode_seconds=.06, success_hold_s=.04)
    env = MultiBodyVecEnv(2, c)
    try:
        env.reset()
        env.env_method('reset', options={'position': [0, 0, .045]}, indices=0)
        obs, _, done, infos = env.step(np.zeros((2, 4)))
        assert done.tolist() == [True, False]
        assert not infos[0]['TimeLimit.truncated']
        assert infos[0]['terminal_observation'][2] > .9
        assert abs(obs[0, 2]) < .1
        assert env.envs[1].timesteps == 1
        env.step(np.zeros((2, 4)))
        _, _, done, infos = env.step(np.zeros((2, 4)))
        assert done[1] and infos[1]['TimeLimit.truncated']
    finally:
        env.close()


@pytest.mark.parametrize('backend', ['dummy', 'multibody', 'subproc'])
def test_backend_reset_step(backend):
    env = make_vec_env(2, backend, replace(QuadConfig(), randomize=False, curriculum=0), 12)
    try:
        assert env.reset().shape == (2, 26)
        obs, rewards, done, infos = env.step(np.zeros((2, 4)))
        assert obs.shape == (2, 26) and rewards.shape == (2,)
        assert not done.any()
    finally:
        env.close()


def test_squashed_log_prob_and_optimizer_checkpoint(tmp_path):
    torch.set_num_threads(1)
    env = make_vec_env(2, 'multibody', replace(QuadConfig(), randomize=False, curriculum=0), 42)
    try:
        model = PPO(SquashedActorCriticPolicy, env, n_steps=16, batch_size=16, n_epochs=2,
                    policy_kwargs={'log_std_init': -2.}, seed=42)
        obs = torch.as_tensor(env.reset())
        with torch.no_grad():
            actions, _, logp = model.policy(obs)
            _, evaluated, _ = model.policy.evaluate_actions(obs, actions)
        assert torch.all(torch.abs(actions) < 1)
        torch.testing.assert_close(logp, evaluated, atol=1e-4, rtol=1e-4)
        optimizer_ids = {id(v) for group in model.policy.optimizer.param_groups for v in group['params']}
        assert id(model.policy.log_std) in optimizer_ids
        before = model.policy.log_std.detach().clone()
        model.learn(64)
        assert not torch.equal(before, model.policy.log_std)
        path = tmp_path / 'policy.zip'
        model.save(path)
        reloaded = PPO.load(path, env=env)
        same_obs = env.reset()
        np.testing.assert_array_equal(model.predict(same_obs, deterministic=True)[0],
                                      reloaded.predict(same_obs, deterministic=True)[0])
        assert reloaded.policy.optimizer.state_dict()['state']
    finally:
        env.close()


def synthetic_sample(c, hover, termination=None, success=False):
    return {'dist': .1 if hover else 1., 'position': np.array([0., 0., 3.]),
            'action': np.zeros(4), 'hover': hover, 'termination': termination,
            'is_success': success, 'thrusts': np.full(4, 9.81), 'tilt': 0., 'yaw': 0.,
            'speed': 0., 'angular_speed': 0.}


def test_kpi_hold_last_window_and_survival_is_not_success():
    c = replace(QuadConfig(), episode_seconds=1., success_hold_s=.04)
    samples = [synthetic_sample(c, False), synthetic_sample(c, True),
               synthetic_sample(c, True, 'timeout', True)]
    kpi = episode_kpis(samples, [0, 0, 0], c)
    assert kpi['settling_time_s'] == pytest.approx(.04)  # final valid window included
    assert kpi['hover_time_s'] == pytest.approx(.04)
    assert kpi['steady_state_error_m'] is None
    failed_hover = episode_kpis([synthetic_sample(c, False, 'timeout')], [0], c)
    a = aggregate([failed_hover])
    assert a['survival_rate'] == 1 and a['success_rate'] == 0
    assert a['settling_time_s_mean'] is None
    assert a['success_ci95'][0] == 0

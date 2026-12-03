from dataclasses import replace
import numpy as np
import pybullet as p
import pytest
from gymnasium.utils.env_checker import check_env
from quad_env import QuadConfig, QuadcopterEnv


@pytest.fixture
def env():
    instance = QuadcopterEnv(config=replace(QuadConfig(), randomize=False, wind_std=0))
    yield instance
    instance.close()


def exact_reset(env, **kwargs):
    options = dict(position=[0, 0, 3], euler=[0, 0, 0], velocity=[0, 0, 0], body_rates=[0, 0, 0])
    options.update(kwargs)
    return env.reset(seed=123, options=options)


def test_gymnasium_contract(env):
    check_env(env, skip_render_check=True)


def test_nominal_hover_balances_weight(env):
    exact_reset(env)
    for _ in range(100):
        _, _, terminated, _, info = env.step(np.zeros(4))
        assert not terminated
    np.testing.assert_allclose(info['position'], [0, 0, 3], atol=1e-8)
    np.testing.assert_allclose(info['velocity'], [0, 0, 0], atol=1e-8)
    assert abs(np.sum(info['thrusts']) - env.config.mass * env.config.gravity) < 1e-10


def test_free_fall_and_motor_response(env):
    exact_reset(env)
    env.omega[:] = 0
    _, _, _, _, info = env.step(-np.ones(4))
    assert info['velocity'][2] == pytest.approx(-9.81 * env.Ts, abs=2e-4)
    assert info['position'][2] < 3
    exact_reset(env)
    initial = env.omega.copy()
    env.step(np.ones(4))
    expected = env.max_omega + (initial - env.max_omega) * np.exp(-env.Ts / env.config.motor_tau)
    np.testing.assert_allclose(env.omega, expected, rtol=1e-12)


def test_rotor_moment_signs(env):
    exact_reset(env)
    action = np.zeros(4)
    action[0] = .1
    _, _, _, _, info = env.step(action)
    assert info['body_rates'][0] > 0  # rotor (+x,+y): y*F -> +roll
    assert info['body_rates'][1] < 0  # -x*F -> -pitch
    assert info['body_rates'][2] < 0  # negative spin sign


def test_body_world_rates_and_tilt(env):
    exact_reset(env, euler=[.2, .3, 1.2], body_rates=[.1, -.2, .3])
    np.testing.assert_allclose(env.body_rates, [.1, -.2, .3], atol=1e-12)
    np.testing.assert_allclose(env.rotation.T @ env.rotation, np.eye(3), atol=1e-12)
    assert env.tilt == pytest.approx(np.arccos(np.cos(.2) * np.cos(.3)))


def test_seed_and_client_isolation(env):
    other = QuadcopterEnv()
    try:
        obs1, _ = other.reset(seed=987)
        states1 = [other.step(np.zeros(4))[0] for _ in range(3)]
        obs2, _ = other.reset(seed=987)
        np.testing.assert_array_equal(obs1, obs2)
        for expected in states1:
            np.testing.assert_array_equal(expected, other.step(np.zeros(4))[0])
        exact_reset(env)
        before = other.position.copy()
        env.step(np.ones(4))
        after = np.array(p.getBasePositionAndOrientation(other.drone, physicsClientId=other.client)[0])
        np.testing.assert_array_equal(before, after)
        env.close()
        other.step(np.zeros(4))
    finally:
        other.close()


def test_invalid_actions_and_config(env):
    exact_reset(env)
    for action in ([0, 0], [0, 0, np.nan, 0], [0, 0, np.inf, 0]):
        with pytest.raises(ValueError):
            env.step(action)
    with pytest.raises(ValueError):
        QuadConfig(control_dt=.019)
    with pytest.raises(ValueError):
        QuadConfig(inertia=(1, 1, 3))


def test_truncation_distinct_from_collision():
    c = replace(QuadConfig(), randomize=False, wind_std=0, episode_seconds=.06, success_hold_s=.04)
    env = QuadcopterEnv(config=c)
    try:
        exact_reset(env)
        for _ in range(3):
            _, _, terminated, truncated, info = env.step(np.zeros(4))
        assert not terminated and truncated and info['is_success']
        with pytest.raises(RuntimeError):
            env.step(np.zeros(4))
        exact_reset(env, position=[0, 0, .045])
        _, _, terminated, truncated, info = env.step(-np.ones(4))
        assert terminated and not truncated
        assert info['termination'] == 'collision' and not info['is_success']
    finally:
        env.close()

"""Gymnasium hover task; PyBullet is the only rigid-body integrator (SI units)."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pybullet as p
import pybullet_data


@dataclass(frozen=True)
class QuadConfig:
    mass: float = 4.0
    gravity: float = 9.81
    arm_length: float = 0.15  # centre-to-rotor radius, X layout
    inertia: tuple = (0.02095, 0.02725, 0.045)
    kf: float = 6.11e-8  # N/(rad/s)^2
    km: float = 1.5e-9  # Nm/(rad/s)^2
    max_thrust: float = 30.0  # N per motor, nominal
    motor_tau: float = 0.04  # rotor-speed time constant [s]
    linear_drag: float = 0.15  # N/(m/s)
    quadratic_drag: float = 0.08  # N/(m/s)^2, componentwise
    angular_drag: float = 0.002  # Nm/(rad/s)
    physics_dt: float = 0.004
    control_dt: float = 0.02
    episode_seconds: float = 15.0
    target: tuple = (0.0, 0.0, 3.0)
    randomize: bool = True
    curriculum: float = 1.0
    wind_std: float = 0.8  # stationary OU standard deviation [m/s]
    wind_tau: float = 1.5
    sensor_noise: float = 0.0  # std in scaled observation units
    ground_effect: bool = False  # empirical approximation; off until calibrated
    prop_radius: float = 0.10
    hover_radius: float = 0.3
    hover_speed: float = 0.3
    hover_tilt_deg: float = 10.0
    hover_angular_speed: float = 0.5
    success_hold_s: float = 2.0

    def __post_init__(self):
        positive = ('mass', 'gravity', 'arm_length', 'kf', 'km', 'max_thrust', 'motor_tau',
                    'physics_dt', 'control_dt', 'episode_seconds', 'wind_tau', 'prop_radius',
                    'hover_radius', 'hover_speed', 'hover_tilt_deg', 'hover_angular_speed', 'success_hold_s')
        for name in positive:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('linear_drag', 'quadratic_drag', 'angular_drag', 'wind_std', 'sensor_noise'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not 0 <= self.curriculum <= 1:
            raise ValueError('curriculum must lie in [0, 1]')
        if len(self.inertia) != 3 or min(self.inertia) <= 0 or not np.isfinite(self.inertia).all():
            raise ValueError('inertia requires three positive principal moments')
        if 2 * max(self.inertia) > sum(self.inertia) + 1e-12:
            raise ValueError('principal moments must satisfy triangle inequalities')
        if len(self.target) != 3 or not np.isfinite(self.target).all() or self.target[2] < 1:
            raise ValueError('target must be finite xyz with altitude >= 1 m')
        ratio = self.control_dt / self.physics_dt
        if not math.isclose(ratio, round(ratio), abs_tol=1e-9) or ratio < 1:
            raise ValueError('control_dt must be an integer multiple of physics_dt')
        if self.episode_seconds < self.control_dt or self.success_hold_s > self.episode_seconds:
            raise ValueError('episode too short')
        if self.max_thrust <= self.mass * self.gravity / 4:
            raise ValueError('insufficient thrust for nominal hover')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
        return cls(**data)


def create_world(config, render=False):
    client = p.connect(p.GUI if render else p.DIRECT)
    if client < 0:
        raise RuntimeError('PyBullet connection failed')
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, -config.gravity, physicsClientId=client)
    p.setTimeStep(config.physics_dt, physicsClientId=client)
    p.setRealTimeSimulation(0, physicsClientId=client)
    p.setPhysicsEngineParameter(numSolverIterations=50, deterministicOverlappingPairs=1,
                               physicsClientId=client)
    plane = p.loadURDF('plane.urdf', physicsClientId=client)
    return client, plane


class QuadcopterEnv(gym.Env):
    metadata = {'render_modes': ['human'], 'render_fps': 50}
    observation_version = 2

    def __init__(self, render=False, config=None, *, client=None, plane=None, origin=(0, 0, 0)):
        super().__init__()
        self.config = config or QuadConfig()
        self.render_mode = 'human' if render else None
        self._owns_client = client is None
        if self._owns_client:
            client, plane = create_world(self.config, render)
        self.client, self.plane_id = client, plane
        self.origin = np.asarray(origin, dtype=float)
        self.target_position = np.array(self.config.target, dtype=float)
        self.drone = p.loadURDF(str(Path(__file__).with_name('quadrotor.urdf')),
                               (self.origin + self.target_position).tolist(),
                               flags=p.URDF_USE_INERTIA_FROM_FILE, physicsClientId=self.client)
        p.changeDynamics(self.drone, -1, linearDamping=0, angularDamping=0,
                         restitution=0, lateralFriction=.6, physicsClientId=self.client)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        # error xyz, R body->world, world velocity, body rates, rotor speeds, previous action.
        self.observation_space = spaces.Box(-np.inf, np.inf, (26,), np.float32)
        a = self.config.arm_length / np.sqrt(2)
        self.rotor_positions = np.array([[a, a, 0], [-a, a, 0], [-a, -a, 0], [a, -a, 0]])
        self.spin = np.array([-1, 1, -1, 1])
        self.nominal_hover = self.config.mass * self.config.gravity / 4
        self.max_omega = np.sqrt(self.config.max_thrust / self.config.kf)
        self.substeps = round(self.config.control_dt / self.config.physics_dt)
        self.max_steps = math.ceil(self.config.episode_seconds / self.config.control_dt)
        self.Ts = self.config.control_dt
        self.curriculum = self.config.curriculum
        self._closed = False
        self._needs_reset = True

    def set_curriculum(self, level):
        if not np.isfinite(level) or not 0 <= level <= 1:
            raise ValueError('curriculum must lie in [0, 1]')
        self.curriculum = float(level)  # takes effect on next reset only

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        rng, c, level = self.np_random, self.config, self.curriculum
        dr = level if c.randomize else 0.0
        self.mass = c.mass * rng.uniform(1 - .1 * dr, 1 + .1 * dr)
        self.inertia = np.array(c.inertia) * (self.mass / c.mass) * rng.uniform(1 - .15 * dr, 1 + .15 * dr)
        self.kf = c.kf * rng.uniform(1 - .05 * dr, 1 + .05 * dr)
        self.motor_gain = rng.uniform(1 - .03 * dr, 1 + .03 * dr, 4)
        self.motor_tau = c.motor_tau * rng.uniform(1 - .2 * dr, 1 + .2 * dr)
        self.drag_scale = rng.uniform(1 - .2 * dr, 1 + .2 * dr)
        p.changeDynamics(self.drone, -1, mass=self.mass, localInertiaDiagonal=self.inertia.tolist(),
                         physicsClientId=self.client)
        pos = self.target_position + rng.uniform(-1, 1, 3) * (.05 + .65 * level)
        angles = rng.uniform(-1, 1, 3) * np.array([.02 + .18 * level, .02 + .18 * level, .3 * level])
        vel = rng.uniform(-.3, .3, 3) * level
        rates_body = rng.uniform(-.2, .2, 3) * level
        pos = np.asarray(options.get('position', pos), dtype=float)
        angles = np.asarray(options.get('euler', angles), dtype=float)
        vel = np.asarray(options.get('velocity', vel), dtype=float)
        rates_body = np.asarray(options.get('body_rates', rates_body), dtype=float)
        for vector in (pos, angles, vel, rates_body):
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError('reset vectors must be finite xyz triples')
        quat = p.getQuaternionFromEuler(angles)
        rotation = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        p.resetBasePositionAndOrientation(self.drone, (pos + self.origin).tolist(), quat,
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.drone, vel.tolist(), (rotation @ rates_body).tolist(),
                            physicsClientId=self.client)
        self.omega = np.full(4, np.sqrt(self.nominal_hover / c.kf))
        self.previous_action = np.zeros(4)
        self.action = np.zeros(4)
        self.command_omega = self.omega.copy()
        self.thrusts = self.kf * self.motor_gain * self.omega ** 2
        self.wind = rng.normal(0, c.wind_std * dr, 3)
        self.wind_scale = dr
        self.timesteps = self.hover_streak = self.longest_hover_streak = 0
        self._needs_reset = False
        self._refresh_state()
        return self._observation(), self._info()

    def _refresh_state(self):
        pos, quat = p.getBasePositionAndOrientation(self.drone, physicsClientId=self.client)
        vel, omega_world = p.getBaseVelocity(self.drone, physicsClientId=self.client)
        self.position = np.array(pos) - self.origin
        self.quaternion = np.array(quat)
        self.rotation = np.asarray(p.getMatrixFromQuaternion(quat)).reshape(3, 3)
        self.velocity = np.array(vel)
        self.body_rates = self.rotation.T @ np.asarray(omega_world)
        self.tilt = float(np.arccos(np.clip(self.rotation[2, 2], -1, 1)))
        self.yaw = float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))
        self.distance = float(np.linalg.norm(self.target_position - self.position))

    def _prepare_action(self, action):
        if self._needs_reset:
            raise RuntimeError('reset() required before step() or after episode end')
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('action must contain four finite motor commands')
        self.action = np.clip(action, -1, 1)
        force = self.nominal_hover + np.where(self.action >= 0,
                    self.action * (self.config.max_thrust - self.nominal_hover),
                    self.action * self.nominal_hover)
        self.command_omega = np.sqrt(force / self.config.kf)

    def _apply_forces(self):
        c, dt = self.config, self.config.physics_dt
        self.omega += (self.command_omega - self.omega) * (-np.expm1(-dt / self.motor_tau))
        thrust = self.kf * self.motor_gain * self.omega ** 2
        if c.ground_effect:
            h = max(self.position[2], c.prop_radius)
            thrust = thrust * min(1.2, 1 / (1 - (c.prop_radius / (4 * h)) ** 2))
        self.thrusts = thrust.copy()
        for rotor in range(4):
            p.applyExternalForce(self.drone, -1, [0, 0, float(thrust[rotor])],
                                 self.rotor_positions[rotor].tolist(), p.LINK_FRAME,
                                 physicsClientId=self.client)
        torque = -c.angular_drag * self.body_rates
        torque[2] += float(np.dot(self.spin, c.km * self.motor_gain * self.omega ** 2))
        p.applyExternalTorque(self.drone, -1, torque.tolist(), p.LINK_FRAME, physicsClientId=self.client)
        decay = np.exp(-dt / c.wind_tau)
        self.wind = decay * self.wind + self.np_random.normal(0, c.wind_std * self.wind_scale
                                                             * np.sqrt(1 - decay ** 2), 3)
        relative_body = self.rotation.T @ (self.velocity - self.wind)
        drag_body = -self.drag_scale * (c.linear_drag * relative_body
                                  + c.quadratic_drag * np.abs(relative_body) * relative_body)
        p.applyExternalForce(self.drone, -1, drag_body.tolist(), [0, 0, 0], p.LINK_FRAME,
                             physicsClientId=self.client)

    def step(self, action):
        if not self._owns_client:
            raise RuntimeError('shared-world environments must be stepped by MultiBodyVecEnv')
        self._prepare_action(action)
        for _ in range(self.substeps):
            self._apply_forces()
            p.stepSimulation(physicsClientId=self.client)
            self._refresh_state()
        return self._finish_step()

    def _is_hover(self):
        c = self.config
        return bool(self.distance <= c.hover_radius and np.linalg.norm(self.velocity) <= c.hover_speed
                    and self.tilt <= np.radians(c.hover_tilt_deg)
                    and np.linalg.norm(self.body_rates) <= c.hover_angular_speed)

    def _finish_step(self):
        self.timesteps += 1
        hovering = self._is_hover()
        self.hover_streak = self.hover_streak + 1 if hovering else 0
        self.longest_hover_streak = max(self.longest_hover_streak, self.hover_streak)
        terms = {
            'position': 2 * np.exp(-2 * self.distance ** 2) - .3 * min(self.distance ** 2, 25),
            'velocity': -.2 * float(self.velocity @ self.velocity),
            'tilt': -.5 * self.tilt ** 2, 'yaw': -.05 * (1 - np.cos(self.yaw)),
            'rates': -.02 * float(self.body_rates @ self.body_rates),
            'effort': -.02 * float(np.mean(self.action ** 2)),
            'smoothness': -.05 * float(np.mean((self.action - self.previous_action) ** 2)),
            'hover': 1.0 if hovering else 0.0,
        }
        reward = self.config.control_dt * sum(terms.values())
        contact = bool(p.getContactPoints(bodyA=self.drone, bodyB=self.plane_id, physicsClientId=self.client))
        reason = None
        if contact or self.position[2] < .08:
            reason = 'collision'
        elif self.tilt > np.radians(75):
            reason = 'flip'
        elif self.distance > 5 or self.position[2] > 10:
            reason = 'out_of_bounds'
        terminated = reason is not None
        truncated = bool(self.timesteps >= self.max_steps and not terminated)
        if terminated:
            reward -= 10
        self.previous_action = self.action.copy()
        info = self._info()
        info['reward_terms'] = terms
        info['termination'] = reason or ('timeout' if truncated else None)
        if terminated:
            info['is_success'] = False
        self._needs_reset = terminated or truncated
        return self._observation(), float(reward), terminated, truncated, info

    def _observation(self):
        obs = np.concatenate(((self.target_position - self.position) / 3, self.rotation.ravel(),
                              self.velocity / 3, self.body_rates / 10,
                              self.omega / self.max_omega, self.previous_action))
        if self.config.sensor_noise:
            idx = np.r_[0:3, 12:18]
            obs[idx] += self.np_random.normal(0, self.config.sensor_noise, len(idx))
        return obs.astype(np.float32)

    def _info(self):
        return {'position': self.position.copy(), 'velocity': self.velocity.copy(),
                'body_rates': self.body_rates.copy(), 'quaternion': self.quaternion.copy(),
                'dist': self.distance, 'speed': float(np.linalg.norm(self.velocity)),
                'tilt': self.tilt, 'yaw': self.yaw, 'angular_speed': float(np.linalg.norm(self.body_rates)),
                'rotor_speeds': self.omega.copy(),
                'thrusts': self.thrusts.copy(),
                'action': self.previous_action.copy(), 'hover': self._is_hover(),
                'is_success': bool(self.timesteps >= self.max_steps
                                   and self.hover_streak * self.Ts >= self.config.success_hold_s),
                'sim_time_s': self.timesteps * self.Ts, 'mass': self.mass,
                'curriculum': self.curriculum, 'wind': self.wind.copy()}

    def render(self):
        if self.render_mode == 'human':
            p.resetDebugVisualizerCamera(2.5, 45, -25, (self.origin + self.position).tolist(),
                                         physicsClientId=self.client)

    def close(self):
        if not self._closed and self._owns_client and p.isConnected(self.client):
            p.disconnect(self.client)
        self._closed = True

# sat_env.py  (dynamic, step-based)

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from Basilisk.utilities import RigidBodyKinematics as rbk
from help_functions import (
    torque_function_SMC,
    sat_ode,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_conj,
    random_unit_quaternion_from_axis_angle,
    random_angular_velocity_radiant,
    get_disturbance,
)

from numba import njit


class SatDynEnv(gym.Env):
    """
    Step-based satellite attitude dynamics environment for RL.

    - Observation: error quaternion q_e (4) + normalized angular velocity omega/omega_max (3)
    - Action: a in [-1, 1]^3 mapped to SMC gains via multiplicative schedule around baseline gains
    - One call to step() advances the simulation by exactly one dt
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # --- Simulation parameters ---
        self.dt = 0.1
        self.total_time = 100.0
        self.max_steps = int(self.total_time / self.dt)

        # Satellite inertia
        self.inertia = np.array([[60, 5, 1],
                                 [5, 50, 2],
                                 [1, 2, 70]], dtype=np.float64)
        self.inertia_inv = np.linalg.inv(self.inertia)

        # Desired state
        self.q_desired = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.w_desired = np.zeros(3, dtype=np.float64)

        # Actuator/normalization
        self.max_torque = 1.0
        self.omega_max = np.deg2rad(4.0)

        # --- Dynamic gain tuning via multipliers ---
        # Safety envelope (hard clip)
        self.min_gains = np.array([0.1, 1e-5 * 1, 0.1], dtype=np.float64)
        self.max_gains = np.array([10.0, 1e-5 * 10, 15.0], dtype=np.float64)

        # Baseline gains (chosen as "best default" stable baseline)
        self.g0 = np.array([6.0, 5e-5, 15.0], dtype=np.float64)

        # Multipliers: gains = g0 * exp(beta * action)
        # beta controls allowed variation; conservative by default
        self.beta = np.array([0.6, 0.6, 0.6], dtype=np.float64)

        # Action space in [-1, 1] (good for SAC)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation: q_e (4) in [-1,1] + omega_norm (3) in [-1,1]
        self.observation_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, -1, -1, -1], dtype=np.float32),
            high=np.array([1,  1,  1,  1,  1,  1,  1], dtype=np.float32),
            dtype=np.float32
        )

        # --- Episode bookkeeping ---
        self.steps = 0
        self.state = np.zeros(7, dtype=np.float64)  # [q0,q1,q2,q3, wx,wy,wz]
        self.initial_errAngle = 1.0  # radians, set in reset()

        # For terminal conditions
        self.success_phi_deg = 0.25
        self.success_omega_deg_s = 0.1
        self.success_hold_steps = int(2.0 / self.dt)  # must stay successful for 2 seconds
        self._success_counter = 0

        # Logging (kept lightweight; full logs returned at episode end)
        self._states_log = []
        self._torques_log = []
        self._effort = 0.0
        self._settling_time = -1.0
        self._episode_reward = 0.0

        self.reset()

    # -----------------------
    # Core Gym API
    # -----------------------
    def reset(self, seed=None, options=None):
        # We handle seed by passing it to super().reset() which Gymnasium uses to seed self.np_random
        super().reset(seed=seed)
        
        # Parse options
        angle_range = "full"
        if options and "angle_range" in options:
            angle_range = options["angle_range"]

        q_init, self.initial_errAngle = random_unit_quaternion_from_axis_angle(angle_range)
        omega_init = random_angular_velocity_radiant()

        self.state = np.concatenate((q_init.astype(np.float64), omega_init.astype(np.float64)))
        self.state[:4] = normalize_quaternion(self.state[:4])

        self.steps = 0
        self._success_counter = 0

        self._states_log = [self.state.copy()]
        self._torques_log = [np.zeros(3, dtype=np.float64)]
        self._effort = 0.0
        self._settling_time = -1.0
        self._episode_reward = 0.0

        return self._get_observation(), {}

    def step(self, action):
        """
        One RL step = one control interval of dt seconds.
        The agent can change gains every step (dynamic gain tuning).
        """
        action = np.asarray(action, dtype=np.float64)

        # Map action -> gains (multipliers around baseline), then hard-clip for safety
        gains = self.g0 * np.exp(self.beta * action)
        gains = np.clip(gains, self.min_gains, self.max_gains)

        # Compute control torque (SMC)
        torque_cmd, _s = torque_function_SMC(self.state, self.q_desired, self.inertia, gains)

        # Disturbance torque
        t = self.steps * self.dt
        disturbance = get_disturbance(t).astype(np.float64)
        total_torque = torque_cmd + disturbance

        # Integrate one RK4 step
        self.state = self._rk4_step(self.state, total_torque)
        self.state[:4] = normalize_quaternion(self.state[:4])

        # Logging
        self._states_log.append(self.state.copy())
        self._torques_log.append(torque_cmd.copy())
        self._effort += (np.abs(torque_cmd[0]) + np.abs(torque_cmd[1]) + np.abs(torque_cmd[2])) * self.dt

        # Compute errors
        phi = _compute_angular_error(self.q_desired, self.state[:4])
        phi_deg = np.rad2deg(phi)
        omega_deg_s = np.rad2deg(np.abs(self.state[4:]))

        # -----------------------
        # Reward shaping (per-step)
        # -----------------------
        # Accuracy shaping (same spirit as your report/code)
        denom = max(1e-6, 0.14 * self.initial_errAngle)
        r_accuracy = float(np.exp(-phi / denom))

        # Effort penalty (smoother + stable)
        # Feel free to tune these weights after first runs
        tau_norm_sq = float(np.dot(torque_cmd, torque_cmd))  # ||tau||^2
        r_effort = -0.05 * tau_norm_sq

        # Extra penalty if near saturation (discourages banging)
        sat_margin = 0.95 * self.max_torque
        sat_hits = float(np.sum(np.abs(torque_cmd) > sat_margin))
        r_sat = -0.2 * sat_hits

        reward = r_accuracy + r_effort + r_sat

        # Success tracking: must hold within thresholds for success_hold_steps
        in_phi = phi_deg <= self.success_phi_deg
        in_omega = np.all(omega_deg_s <= self.success_omega_deg_s)
        if in_phi and in_omega:
            self._success_counter += 1
            if self._settling_time < 0:
                # first time we enter success region
                self._settling_time = self.steps * self.dt
        else:
            self._success_counter = 0

        # Optional tiny bonus for being in success region (helps learning)
        if in_phi:
            reward += 0.05

        # Step bookkeeping
        self._episode_reward += reward
        self.steps += 1

        # Done conditions
        done_time = self.steps >= self.max_steps
        done_success = self._success_counter >= self.success_hold_steps
        
        # Map to terminated/truncated
        terminated = bool(done_success)
        truncated = bool(done_time)
        
        # Terminal penalty if failed at end of horizon (keeps your original intent)
        if truncated and not terminated:
            # apply failure penalty if final state not good enough
            if (phi_deg > self.success_phi_deg) or (not np.all(omega_deg_s <= self.success_omega_deg_s)):
                reward += -1000.0
                self._episode_reward += -1000.0

        obs = self._get_observation()

        # Only return heavy info at end of episode
        info = {}
        if terminated or truncated:
            info = {
                "gains": gains,
                "gains_last": gains,
                "effort": self._effort,
                "states": self._states_log,
                "torques": self._torques_log,
                "errAngle": float(np.rad2deg(self.initial_errAngle)),
                "finalAccuracy": float(phi_deg),
                "settlingTime": float(self._settling_time),
                "episodeReward": float(self._episode_reward),
                "done_success": bool(done_success),
            }

        return obs, float(reward), terminated, truncated, info

    def _get_observation(self):
        # Use ERROR quaternion as observation (better for control tasks)
        q = normalize_quaternion(self.state[:4])
        q_e = quaternion_multiply(quaternion_conj(self.q_desired), q)
        q_e = normalize_quaternion(q_e)

        omega_norm = self.state[4:] / self.omega_max
        omega_norm = np.clip(omega_norm, -1.0, 1.0)

        obs = np.concatenate((q_e.astype(np.float32), omega_norm.astype(np.float32)))
        return obs

    def _rk4_step(self, state, torque):
        # One RK4 integration step of sat_ode()
        f1 = self.dt * sat_ode(state, self.inertia, self.inertia_inv, torque)
        f2 = self.dt * sat_ode(state + 0.5 * f1, self.inertia, self.inertia_inv, torque)
        f3 = self.dt * sat_ode(state + 0.5 * f2, self.inertia, self.inertia_inv, torque)
        f4 = self.dt * sat_ode(state + f3, self.inertia, self.inertia_inv, torque)
        return state + (f1 + 2 * f2 + 2 * f3 + f4) / 6.0

    def render(self):
        if self.render_mode == "human":
            print(f"t={self.steps*self.dt:.1f}s  state={self.state}  epR={self._episode_reward:.2f}")

    def close(self):
        pass


@njit
def _compute_angular_error(q_desired, q_current):
    """
    Compute angular error magnitude between current and desired quaternion.
    Returns radians.
    """
    q_e = quaternion_multiply(quaternion_conj(q_desired), q_current)
    q_e = normalize_quaternion(q_e)
    if q_e[0] < -1.0:
        q_e[0] = -1.0
    elif q_e[0] > 1.0:
        q_e[0] = 1.0
    angle_error = 2.0 * np.arccos(q_e[0])
    return np.abs(angle_error)

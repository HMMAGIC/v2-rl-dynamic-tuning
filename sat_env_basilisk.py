# sat_env_basilisk.py
# PHYSICALLY CORRECT DISTURBANCE + NO RECORDER GROWTH + STRONG SETTLING-TIME OPTIMIZATION
# - tau_ctrl is actuator command (clipped)
# - tau_dist is an external disturbance torque (NOT clipped by actuator)
# - reads state directly from scStateOutMsg (no recorder memory growth)
# - logs tau_smc, tau_ctrl, tau_dist
# - adds time penalty + terminal settling-time bonus (strong) so RL optimizes faster settling
# - effort penalty uses L1 on tau_ctrl (matches your effort metric better)

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from Basilisk.utilities import SimulationBaseClass, macros
from Basilisk.utilities import RigidBodyKinematics as rbk
from Basilisk.simulation import spacecraft, extForceTorque
from Basilisk.architecture import messaging

from help_functions import (
    torque_function_SMC,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_conj,
    random_unit_quaternion_from_axis_angle,
    random_angular_velocity_radiant,
    get_disturbance,
)


class SatDynBasiliskEnv(gym.Env):
    """
    Basilisk-backed step-based environment for RL dynamic gain tuning of SMC.

    Observation: q_e (4) + omega_norm (3)
    Action: a in [-1,1]^3 mapped to gains via g = g0 * exp(beta * a)

    Physically consistent torque application:
      - Control torque is clipped by actuator limit.
      - Disturbance torque is applied as a separate external torque (not clipped).

    Reward shaping:
      - accuracy reward (exp)
      - effort penalty (L1 on tau_ctrl)
      - saturation penalty near actuator limits
      - time penalty each step
      - terminal settling-time bonus (strong incentive to settle earlier)
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode

        # --- timing ---
        self.dt = 0.1
        self.total_time = 100.0
        self.max_steps = int(self.total_time / self.dt)

        # --- spacecraft params (match custom env) ---
        self.inertia = np.array(
            [[60.0, 5.0, 1.0],
             [5.0, 50.0, 2.0],
             [1.0, 2.0, 70.0]],
            dtype=np.float64
        )

        self.q_desired = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # actuator/normalization
        self.max_torque = 1.0
        self.omega_max = np.deg2rad(4.0)

        # --- gain tuning setup (multipliers) ---
        self.min_gains = np.array([0.1, 1e-5 * 1, 0.1], dtype=np.float64)
        self.max_gains = np.array([10.0, 1e-5 * 10, 15.0], dtype=np.float64)
        self.g0 = np.array([6.0, 5e-5, 15.0], dtype=np.float64)
        self.beta = np.array([0.6, 0.6, 0.6], dtype=np.float64)

        # --- time optimization knobs (STRONG) ---
        # per-step penalty (scaled by dt)
        # With dt=0.1, 0.15 -> -0.015 per step.
        self.time_penalty = 0.15

        # terminal bonus = W * (1 - settlingTime/total_time)
        # With W=200, settling 32s vs 38s gives ~12 reward advantage to faster.
        self.time_bonus_weight = 200.0

        # --- effort penalty knob (L1) ---
        # reward includes: r_effort = -effort_l1_weight * sum(|tau_ctrl|)
        self.effort_l1_weight = 0.002

        # gym spaces
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-1, -1, -1, -1, -1, -1, -1], dtype=np.float32),
            high=np.array([ 1,  1,  1,  1,  1,  1,  1], dtype=np.float32),
            dtype=np.float32
        )

        # --- termination criteria ---
        self.success_phi_deg = 0.25
        self.success_omega_deg_s = 0.1
        self.success_hold_steps = int(2.0 / self.dt)

        # --- episode bookkeeping ---
        self.steps = 0
        self.initial_errAngle = 1.0  # radians
        self._success_counter = 0
        self._settling_time = -1.0
        self._effort = 0.0
        self._episode_reward = 0.0

        # logging
        self._states_log = []
        self._torques_log = []  # list of dicts: {"tau_smc","tau_ctrl","tau_dist"}

        # Basilisk objects (built in reset)
        self.sim = None
        self.sc = None

        # Two external torque effectors:
        self.extFT_ctrl = None
        self.extFT_dist = None

        # torque messages for both
        self.ctrlMsg = None
        self.ctrlPayload = None
        self.distMsg = None
        self.distPayload = None

        # cached state (EP quaternion + omega)
        self._q_current = self.q_desired.copy()
        self._omega_current = np.zeros(3, dtype=np.float64)

    # -------------------------
    # Gymnasium API
    # -------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        angle_range = "full"
        if options and "angle_range" in options:
            angle_range = options["angle_range"]

        q_init, self.initial_errAngle = random_unit_quaternion_from_axis_angle(angle_range)
        w_init = random_angular_velocity_radiant()

        self.steps = 0
        self._success_counter = 0
        self._settling_time = -1.0
        self._effort = 0.0
        self._episode_reward = 0.0
        self._states_log = []
        self._torques_log = []

        # important: close any prior sim before rebuilding
        self._safe_shutdown_sim()
        self._build_basilisk_sim(q_init, w_init)

        # initialize cached state from initial conditions
        self._q_current = normalize_quaternion(q_init.astype(np.float64).reshape(-1))
        self._omega_current = np.array(w_init, dtype=np.float64).reshape(-1)

        self._states_log.append(np.concatenate([self._q_current, self._omega_current]))
        self._torques_log.append({
            "tau_smc": np.zeros(3, dtype=np.float64),
            "tau_ctrl": np.zeros(3, dtype=np.float64),
            "tau_dist": np.zeros(3, dtype=np.float64),
        })

        return self._get_observation(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)

        # action -> gains
        gains = self.g0 * np.exp(self.beta * action)
        gains = np.clip(gains, self.min_gains, self.max_gains)

        # state for SMC
        state = np.concatenate([self._q_current, self._omega_current])
        tau_smc, _ = torque_function_SMC(state, self.q_desired, self.inertia, gains)

        # actuator command is clipped
        tau_ctrl = np.clip(tau_smc, -self.max_torque, self.max_torque)

        # disturbance is separate external torque (not clipped)
        t = self.steps * self.dt
        tau_dist = np.array(get_disturbance(t), dtype=np.float64).reshape(-1)

        # apply both + advance Basilisk by dt
        self._write_control_torque(tau_ctrl)
        self._write_disturbance_torque(tau_dist)
        self._advance_one_step()

        # read back state directly from message (no recorder)
        self._q_current, self._omega_current = self._read_state()

        # logs
        self._states_log.append(np.concatenate([self._q_current, self._omega_current]))
        self._torques_log.append({
            "tau_smc": tau_smc.copy(),
            "tau_ctrl": tau_ctrl.copy(),
            "tau_dist": tau_dist.copy(),
        })

        # effort metric for reporting (L1 * dt)
        self._effort += float(np.sum(np.abs(tau_ctrl))) * self.dt

        # -----------------------
        # Reward shaping
        # -----------------------
        phi_deg = self._phi_error_deg(self._q_current)
        omega_deg_s = np.rad2deg(np.abs(self._omega_current))

        # accuracy
        phi = np.deg2rad(phi_deg)
        denom = max(1e-6, 0.14 * float(self.initial_errAngle))
        r_accuracy = float(np.exp(-phi / denom))

        # effort penalty (L1 on applied torque)
        r_effort = -float(self.effort_l1_weight) * float(np.sum(np.abs(tau_ctrl)))

        # saturation penalty near limits
        sat_ratio = np.abs(tau_ctrl) / self.max_torque
        sat_excess = np.clip(sat_ratio - 0.90, 0.0, None)
        r_sat = -2.0 * float(np.sum(sat_excess ** 2))

        # time penalty (time-based)
        r_time = -float(self.time_penalty) * self.dt

        reward = r_accuracy + r_effort + r_sat + r_time

        # tiny bonus for being inside angle region
        if phi_deg <= self.success_phi_deg:
            reward += 0.05

        # -----------------------
        # Success hold logic
        # -----------------------
        in_phi = phi_deg <= self.success_phi_deg
        in_omega = np.all(omega_deg_s <= self.success_omega_deg_s)

        if in_phi and in_omega:
            self._success_counter += 1
            if self._settling_time < 0:
                self._settling_time = self.steps * self.dt
        else:
            self._success_counter = 0

        # bookkeeping
        self._episode_reward += reward
        self.steps += 1

        terminated = bool(self._success_counter >= self.success_hold_steps)
        truncated = bool(self.steps >= self.max_steps)

        # terminal penalty if horizon hit without success
        if truncated and not terminated:
            reward += -1000.0
            self._episode_reward += -1000.0

        # terminal settling-time bonus
        if terminated:
            st = self._settling_time if self._settling_time >= 0 else (self.steps * self.dt)
            st_norm = float(np.clip(st / self.total_time, 0.0, 1.0))
            bonus = float(self.time_bonus_weight * (1.0 - st_norm))
            reward += bonus
            self._episode_reward += bonus

        obs = self._get_observation()

        info = {}
        if terminated or truncated:
            info = {
                "gains_last": gains,
                "effort": self._effort,
                "states": self._states_log,
                "torques": self._torques_log,
                "errAngle": float(np.rad2deg(self.initial_errAngle)),
                "finalAccuracy": float(phi_deg),
                "settlingTime": float(self._settling_time),
                "episodeReward": float(self._episode_reward),
                "done_success": bool(terminated),
            }

        return obs, float(reward), terminated, truncated, info

    # -------------------------
    # Observation / error helpers
    # -------------------------
    def _get_observation(self):
        q = normalize_quaternion(self._q_current.reshape(-1))
        q_e = quaternion_multiply(quaternion_conj(self.q_desired), q)
        q_e = normalize_quaternion(q_e)

        omega_norm = self._omega_current / self.omega_max
        omega_norm = np.clip(omega_norm, -1.0, 1.0)

        return np.concatenate([q_e.astype(np.float32), omega_norm.astype(np.float32)])

    def _phi_error_deg(self, q_current):
        q_e = quaternion_multiply(quaternion_conj(self.q_desired), q_current)
        q_e = normalize_quaternion(q_e)
        q0 = float(np.clip(q_e[0], -1.0, 1.0))
        phi = 2.0 * np.arccos(q0)
        return float(np.rad2deg(abs(phi)))

    # -------------------------
    # Basilisk internals
    # -------------------------
    def _build_basilisk_sim(self, q_init, w_init):
        self.sim = SimulationBaseClass.SimBaseClass()
        self.sim.SetProgressBar(False)

        processName = "simProcess"
        taskName = "simTask"

        simProcess = self.sim.CreateNewProcess(processName)
        simTask = self.sim.CreateNewTask(taskName, macros.sec2nano(self.dt))
        simProcess.addTask(simTask)

        # spacecraft
        self.sc = spacecraft.Spacecraft()
        self.sc.ModelTag = "bskSat"
        self.sc.hub.mHub = 750.0
        self.sc.hub.IHubPntBc_B = self.inertia

        q_init = normalize_quaternion(q_init.astype(np.float64).reshape(-1))
        sigma0 = np.array(rbk.EP2MRP(q_init), dtype=np.float64).reshape(-1)

        self.sc.hub.sigma_BNInit = sigma0
        self.sc.hub.omega_BN_BInit = np.array(w_init, dtype=np.float64).reshape(-1)

        self.sim.AddModelToTask(taskName, self.sc)

        # ---- Control torque effector ----
        self.extFT_ctrl = extForceTorque.ExtForceTorque()
        self.extFT_ctrl.ModelTag = "externalFT_ctrl"
        self.sim.AddModelToTask(taskName, self.extFT_ctrl)
        self.sc.addDynamicEffector(self.extFT_ctrl)

        self.ctrlMsg = messaging.CmdTorqueBodyMsg()
        self.ctrlPayload = messaging.CmdTorqueBodyMsgPayload()
        self.ctrlPayload.torqueRequestBody = [0.0, 0.0, 0.0]
        self.ctrlMsg.write(self.ctrlPayload)
        self.extFT_ctrl.cmdTorqueInMsg.subscribeTo(self.ctrlMsg)

        # ---- Disturbance torque effector ----
        self.extFT_dist = extForceTorque.ExtForceTorque()
        self.extFT_dist.ModelTag = "externalFT_dist"
        self.sim.AddModelToTask(taskName, self.extFT_dist)
        self.sc.addDynamicEffector(self.extFT_dist)

        self.distMsg = messaging.CmdTorqueBodyMsg()
        self.distPayload = messaging.CmdTorqueBodyMsgPayload()
        self.distPayload.torqueRequestBody = [0.0, 0.0, 0.0]
        self.distMsg.write(self.distPayload)
        self.extFT_dist.cmdTorqueInMsg.subscribeTo(self.distMsg)

        self.sim.InitializeSimulation()

    def _write_control_torque(self, tau_body):
        self.ctrlPayload.torqueRequestBody = [float(tau_body[0]), float(tau_body[1]), float(tau_body[2])]
        self.ctrlMsg.write(self.ctrlPayload)

    def _write_disturbance_torque(self, tau_body):
        self.distPayload.torqueRequestBody = [float(tau_body[0]), float(tau_body[1]), float(tau_body[2])]
        self.distMsg.write(self.distPayload)

    def _advance_one_step(self):
        next_time = (self.steps + 1) * self.dt
        self.sim.ConfigureStopTime(macros.sec2nano(next_time))
        self.sim.ExecuteSimulation()

    def _read_state(self):
        payload = self.sc.scStateOutMsg.read()
        sigma = np.array(payload.sigma_BN, dtype=np.float64).reshape(-1)
        omega = np.array(payload.omega_BN_B, dtype=np.float64).reshape(-1)

        q = np.array(rbk.MRP2EP(sigma), dtype=np.float64).reshape(-1)
        q = normalize_quaternion(q)
        return q, omega

    def _safe_shutdown_sim(self):
        # Best-effort cleanup to reduce SWIG accumulation across resets.
        try:
            if self.sim is not None:
                if hasattr(self.sim, "TerminateSimulation"):
                    self.sim.TerminateSimulation()
        except Exception:
            pass

        self.sim = None
        self.sc = None
        self.extFT_ctrl = None
        self.extFT_dist = None
        self.ctrlMsg = None
        self.ctrlPayload = None
        self.distMsg = None
        self.distPayload = None

    def render(self):
        if self.render_mode == "human":
            phi_deg = self._phi_error_deg(self._q_current)
            print(
                f"t={self.steps*self.dt:6.2f}s  "
                f"phi={phi_deg:7.3f} deg  |omega|={np.linalg.norm(self._omega_current):.6f}"
            )

    def close(self):
        self._safe_shutdown_sim()

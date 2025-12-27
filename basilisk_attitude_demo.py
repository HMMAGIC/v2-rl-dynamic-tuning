# basilisk_smc_demo.py
import numpy as np

from Basilisk.utilities import SimulationBaseClass, macros
from Basilisk.utilities import RigidBodyKinematics as rbk
from Basilisk.simulation import spacecraft, extForceTorque
from Basilisk.architecture import messaging

from help_functions import (
    torque_function_SMC,
    normalize_quaternion,
    quaternion_multiply,
    quaternion_conj,
    get_disturbance,
)


def quat_angle_error_deg(q_desired, q_current):
    """Angle error between two quaternions, in degrees."""
    q_desired = normalize_quaternion(q_desired.reshape(-1))
    q_current = normalize_quaternion(q_current.reshape(-1))
    q_e = quaternion_multiply(quaternion_conj(q_desired), q_current)
    q_e = normalize_quaternion(q_e)
    q0 = float(np.clip(q_e[0], -1.0, 1.0))
    phi = 2.0 * np.arccos(q0)
    return float(np.rad2deg(abs(phi)))


def run_smc_demo():
    # -------------------------
    # Settings (match your RL env as close as possible)
    # -------------------------
    dt = 0.1
    total_time = 50.0
    max_steps = int(total_time / dt)

    inertia = np.array([[60.0, 5.0, 1.0],
                        [5.0, 50.0, 2.0],
                        [1.0, 2.0, 70.0]], dtype=np.float64)

    q_desired = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Known-stable baseline SMC gains
    gains = np.array([6.0, 5e-5, 15.0], dtype=np.float64)

    # Initial attitude: 90 deg about x (same as earlier demo)
    q_init = np.array([0.707, 0.707, 0.0, 0.0], dtype=np.float64)
    q_init = normalize_quaternion(q_init)

    # Convert EP quaternion -> MRP for Basilisk initialization
    sigma0 = np.array(rbk.EP2MRP(q_init), dtype=np.float64).reshape(-1)
    omega0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # -------------------------
    # Build Basilisk sim
    # -------------------------
    sim = SimulationBaseClass.SimBaseClass()
    sim.SetProgressBar(True)

    processName = "simProcess"
    taskName = "simTask"

    simProcess = sim.CreateNewProcess(processName)
    simTask = sim.CreateNewTask(taskName, macros.sec2nano(dt))
    simProcess.addTask(simTask)

    # Spacecraft
    sc = spacecraft.Spacecraft()
    sc.ModelTag = "bskSat"
    sc.hub.mHub = 750.0
    sc.hub.IHubPntBc_B = inertia
    sc.hub.sigma_BNInit = sigma0
    sc.hub.omega_BN_BInit = omega0

    sim.AddModelToTask(taskName, sc)

    # External torque effector (inject body torque)
    extFT = extForceTorque.ExtForceTorque()
    extFT.ModelTag = "externalFT"
    sim.AddModelToTask(taskName, extFT)
    sc.addDynamicEffector(extFT)

    # Torque command message
    torqueMsg = messaging.CmdTorqueBodyMsg()
    torquePayload = messaging.CmdTorqueBodyMsgPayload()
    torquePayload.torqueRequestBody = [0.0, 0.0, 0.0]
    torqueMsg.write(torquePayload)

    extFT.cmdTorqueInMsg.subscribeTo(torqueMsg)

    # Recorder
    scLog = sc.scStateOutMsg.recorder()
    sim.AddModelToTask(taskName, scLog)

    sim.InitializeSimulation()

    # -------------------------
    # Closed-loop stepping
    # -------------------------
    for k in range(max_steps):
        t = k * dt

        # Read latest state (handle Basilisk recorder shapes robustly)
        if k == 0:
            sigma = sigma0.reshape(-1)
            omega = omega0.reshape(-1)
        else:
            sigma = np.array(scLog.sigma_BN[-1], dtype=np.float64).reshape(-1)
            omega = np.array(scLog.omega_BN_B[-1], dtype=np.float64).reshape(-1)

        # Convert MRP -> quaternion EP for your SMC math
        q = np.array(rbk.MRP2EP(sigma), dtype=np.float64).reshape(-1)
        q = normalize_quaternion(q)

        # Build state for SMC: [q0,q1,q2,q3, wx,wy,wz]
        state = np.concatenate([q, omega])

        # SMC torque (body frame)
        tau_smc, _ = torque_function_SMC(state, q_desired, inertia, gains)

        # Optional disturbances (same function you used before)
        tau_dist = np.array(get_disturbance(t), dtype=np.float64).reshape(-1)
        tau_total = tau_smc + tau_dist

        # Write to Basilisk
        torquePayload.torqueRequestBody = [float(tau_total[0]), float(tau_total[1]), float(tau_total[2])]
        torqueMsg.write(torquePayload)

        # Advance sim to next control time
        sim.ConfigureStopTime(macros.sec2nano((k + 1) * dt))
        sim.ExecuteSimulation()

        # Print occasional status
        if (k % int(5.0 / dt)) == 0 or k == max_steps - 1:
            phi_deg = quat_angle_error_deg(q_desired, q)
            print(f"t={t:6.1f}s  phi={phi_deg:8.3f} deg  |omega|={np.linalg.norm(omega):.6f} rad/s  tau={tau_smc}")

    # -------------------------
    # Final report
    # -------------------------
    sigma_hist = np.array(scLog.sigma_BN, dtype=np.float64)
    omega_hist = np.array(scLog.omega_BN_B, dtype=np.float64)

    sigma_final = sigma_hist[-1].reshape(-1)
    omega_final = omega_hist[-1].reshape(-1)
    q_final = np.array(rbk.MRP2EP(sigma_final), dtype=np.float64).reshape(-1)
    q_final = normalize_quaternion(q_final)

    print("\n=== FINAL ===")
    print("Final MRP:", sigma_final)
    print("Final omega (rad/s):", omega_final)
    print("Final angle error (deg):", quat_angle_error_deg(q_desired, q_final))


if __name__ == "__main__":
    run_smc_demo()

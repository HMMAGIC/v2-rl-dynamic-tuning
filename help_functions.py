import numpy as np
import matplotlib.pyplot as plt
import os
from numba import njit
from numba import cuda
import pandas as pd
import glob
import os
import csv

@njit
def sign_fun(x):
    """Sign function that returns 1 for positive values, -1 for negative values, and 0 for zero.
    Args:
        x (float or np.array): Input value(s).
    Returns:
        int: 1 if x > 0, -1 if x < 0, 0 if x == 0.
    """
    if x >= 0:
        sign = 1
    else:
        sign = -1
    return sign

@njit
def qsgn(s, epsilon=0.05):
    """
    Quasi-sign function to smooth the control input and reduce chattering.
    s: sliding variable (float or np.array)
    epsilon: smoothing factor
    """
    return s / (epsilon + np.abs(s))

@njit
def sat_phi(s, phi=0.1):
    """
    Saturation function used in quasi-sliding mode control (s/phi version).
    Approximates sign(s) within a boundary layer ±phi.
    
    Parameters:
    - s: float or np.array
    - phi: boundary layer thickness

    Returns:
    - Smooth approximation of sign(s)
    """
    s = np.asarray(s)
    return np.where(np.abs(s) > phi, np.sign(s), s / phi)

@njit
def delta(x):
    """Delta function that returns 1 for positive values and -1 for negative values.
    Args:
        x (float or np.array): Input value(s).
    Returns:
        int: 1 if x > 0, -1 if x < 0.
    """
    if x >= 0:
        result = 1
    else:
        result = -1
    return result

class SMC_parameters:
    """Class to hold the parameters for the Sliding Mode Control (SMC) algorithm.
    Attributes:
        alpha (float): Gain for the sliding mode control.
        sigma (float): Boundary layer thickness for the sliding mode control.
        k (float): Gain for the control law.
    """
    def __init__(self, alpha, sigma, k):
        self.alpha = alpha
        self.sigma = sigma
        self.k = k


@njit
def torque_function_SMC(state, q_desired, inertia, gains):
    """
    The SMC control law is presented in the document "SMC control law for spacecraft regulation" in WueCampus.
    """
    alpha, sigma, k = gains

    q = state[0:4]      # current attitude in quaternion
    omega = state[4:]

    q_e = quaternion_multiply(quaternion_conj(q_desired),q)
    qe_0 = q_e[0]
    qe_vec = q_e[1:4]

    # sliding variable
    s = omega + alpha * delta(qe_0) * qe_vec

    omega_cross = np.array([[0, -omega[2], omega[1]],
                            [omega[2], 0, -omega[0]],
                            [-omega[1], omega[0], 0]],
                           dtype=np.float64)
    inertia = inertia.astype(np.float64)
    torque_term1 = np.dot(np.dot(omega_cross, inertia), omega)
    torque_term2 = 0.5 * delta(qe_0) * alpha * np.dot(inertia,-qe_0 * omega + np.dot(omega_cross,qe_vec))
    # SMC law: -σsgn(s) - ks (matching professor's equation)
    torque_term3 = -sigma * np.sign(s) - k * s

    torque = torque_term1 + torque_term2 + torque_term3
    np.clip(torque, -1.0, 1.0, out=torque)  # Clip the torque to be within [-1.0, 1.0] Nm

    return torque, s

@njit
def quaternion_conj(q):
    """Conjugate of quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]])

@njit
def quaternion_multiply(q1,q2):
    """Multiply two quaternions q1 and q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    ])


@njit
def sat_ode(state, inertia, inertia_inv, torque):
    """Calculates the time derivative of the state vector for a satellite in orbit.
    Args:
        state: np.array([q0, q1, q2, q3, wx, wy, wz], dtype=np.float32) with quaternion and angular velocity.
        inertia: np.array([[Ixx, Ixy, Ixz], [Iyx, Iyy, Iyz], [Izx, Izy, Izz]], dtype=np.float32) Inertia matrix.
        inertia_inv: np.array([[Ixx_inv, Ixy_inv, Ixz_inv], [Iyx_inv, Iyy_inv, Iyz_inv], [Izx_inv, Izy_inv, Izz_inv]], dtype=np.float32) Inverse inertia matrix.
        torque: np.array([tx, ty, tz], dtype=np.float32) Torque vector.
    Returns:
        result: np.array([q_dot0, q_dot1, q_dot2, q_dot3, wx_dot, wy_dot, wz_dot], dtype=np.float32) Time derivative of the state vector.
    """
    q_quat = state[:4]  # Quaternion
    omega = state[4:7].astype(np.float64)  # Angular velocity
    omega_cross = np.array([[0, -omega[2], omega[1]],
                            [omega[2], 0, -omega[0]],
                            [-omega[1], omega[0], 0]], dtype=np.float64)
    inertia = inertia.astype(np.float64)  # Inertia matrix
    cross_product = np.dot(-omega_cross, inertia)  # Precompute the cross product with inertia
    omega_dot_term = np.dot(cross_product, omega) + torque
    omega_dot = np.dot(inertia_inv, omega_dot_term)

    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])  # Omega as vector quaternion
    q_dot = 0.5 * quaternion_multiply(q_quat, omega_quat)


    result = np.concatenate((q_dot, omega_dot))
    return result

@njit
def random_unit_quaternion():
    """
    Generates a random normalized quaternion representing a 3D rotation.
    Returns:
        q: np.array([q0, q1, q2, q3], dtype=np.double) with scalar, x, y, z convention.
    """
    x0,x1,x2 = np.random.uniform(low=0, high=1, size=3) # Generate three random numbers in [0, 1)
    angle1 = 2 * np.pi * x1
    angle2 = 2 * np.pi * x2
    q0 = np.cos(angle2) * np.sqrt(x0)
    q1 = np.sin(angle1) * np.sqrt(1 - x0)
    q2 = np.cos(angle1) * np.sqrt(1 - x0)
    q3 = np.sin(angle2) * np.sqrt(x0)
    if q0 < 0:  # Ensure the scalar part is non-negative
        q0 = -q0
        q1 = -q1
        q2 = -q2
        q3 = -q3
    return np.array([q0, q1, q2, q3])




def random_unit_quaternion_from_axis_angle(angle_range = "full"):
    """
    Generates a random normalized quaternion from a random axis-angle representation.
    Returns:
        q: np.array([q0, q1, q2, q3], dtype=np.double) with scalar, x, y, z convention.
    """
    # generate random starting angular error in respect to the passed angular range
    if angle_range == "full":
        axis = np.random.uniform(low=-1, high=1, size=3) # Generate a random axis vector
        axis /= np.linalg.norm(axis)  # Normalize the axis
        angle = np.random.uniform(low=np.deg2rad(30), high=np.deg2rad(150))  # Random angle
    
    elif angle_range == "low":
        axis = np.random.uniform(low=-1, high=1, size=3) # Generate a random axis vector
        axis /= np.linalg.norm(axis)  # Normalize the axis
        angle = np.random.uniform(low=np.deg2rad(30), high=np.deg2rad(70))  # Random angle in [0, 2*pi)

    elif angle_range == "medium":
        axis = np.random.uniform(low=-1, high=1, size=3) # Generate a random axis vector
        axis /= np.linalg.norm(axis)  # Normalize the axis
        angle = np.random.uniform(low=np.deg2rad(70), high=np.deg2rad(110))  # Random angle in [0, 2*pi)

    elif angle_range == "high":
        axis = np.random.uniform(low=-1, high=1, size=3) # Generate a random axis vector
        axis /= np.linalg.norm(axis)  # Normalize the axis
        angle = np.random.uniform(low=np.deg2rad(110), high=np.deg2rad(150))  # Random angle in [0, 2*pi)

    else :
        axis = np.random.uniform(low=-1, high=1, size=3) # Generate a random axis vector
        axis /= np.linalg.norm(axis)  # Normalize the axis
        angle = np.deg2rad(float(angle_range))  # Random angle in [0, 2*pi)
        angle = float(angle_range) * np.pi / 180  # Convert angle range from degrees to radians

    q0 = np.cos(angle / 2.0)
    q_vec = axis * np.sin(angle / 2.0)  # Vector part
    if q0 < 0:  # Ensure the scalar part is non-negative
        q0 = -q0
        q_vec = -q_vec
    q = np.empty(4, dtype=q_vec.dtype)
    q[0] = q0  # Scalar part
    q[1:] = q_vec  # Vector part
    #q = np.concatenate(([q0], q_vec))  # Combine scalar and vector parts
    #print("Random unit quaternion from axis-angle:", np.rad2deg(angle))
    return q, angle

@njit
def random_angular_velocity_radiant():
    """
    Generates a random angular velocity vector with values between +-0.1 deg/s in rad/s.
    Returns:
        omega: np.array([wx, wy, wz], dtype=np.double)
    """
    wx = np.random.uniform(low=-0.1, high=0.1) * np.pi / 180.0  # Random value in rad/s 
    wy = np.random.uniform(low=-0.1, high=0.1) * np.pi / 180.0 # Random value in rad/s
    wz = np.random.uniform(low=-0.1, high=0.1) * np.pi / 180.0 # Random value in rad/s
    return np.array([wx, wy, wz])

@njit
def random_angular_velocity_norm():
    """
    Generates a random angular velocity vector with values between +-5 deg/s converted to rad/s.
    Normalizes the values to be within [-1, 1] based on a maximum angular velocity of 5 deg/s.
    Returns:
        omega: np.array([wx, wy, wz], dtype=np.double)
    """
    wx = np.random.uniform(low=-5, high=5)  * np.pi / 180  # Convert to rad/s
    wy = np.random.uniform(low=-5, high=5)  * np.pi / 180  # Convert to rad/s
    wz = np.random.uniform(low=-5, high=5)  * np.pi / 180  # Convert to rad/s
    wmax= np.deg2rad(5)  # Max angular velocity in deg/s used for normalization
    wx, wy, wz = wx / wmax, wy / wmax, wz / wmax  # Normalize to [-1, 1]
    return np.array([wx, wy, wz])

@njit
def norm_to_raw_angular_velocity_radiant(omega):
    """
    Converts angular velocity from normalized values to raw values in rad/s.
    Args:
        omega: np.array([wx, wy, wz], dtype=np.double) with values in [-1, 1].
    Returns:
        omega_raw: np.array([wx_raw, wy_raw, wz_raw], dtype=np.double) in rad/s.
    """
    if len(omega) != 3:
        raise ValueError("Input omega must be a 3-element array.")
    wmax = np.deg2rad(5)  # Max angular velocity in rad/s assuming a max velocity of 5 deg/s
    return omega * wmax  # Convert back to raw angular velocity

@njit
def norm_to_raw_angular_velocity_degrees(omega):
    """
    Converts angular velocity from normalized values to raw values in degrees/s.
    Args:
        omega: np.array([wx, wy, wz], dtype=np.double) with values in [-1, 1].
    Returns:
        omega_raw: np.array([wx_raw, wy_raw, wz_raw], dtype=np.double) in degrees/s.
    """
    if len(omega) != 3:
        raise ValueError("Input omega must be a 3-element array.")
    return norm_to_raw_angular_velocity_radiant(omega) * 180 / np.pi  # Convert rad/s to deg/s

@njit
def normalize_angular_velocity(omega,  wmax=np.deg2rad(15)):
    """
    Normalizes angular velocity values to be within [-1, 1] based on a maximum angular velocity of 15 deg/s.
    Args:
        omega: np.array([wx, wy, wz], dtype=np.double) in rad/s.
    Returns:
        omega_normalized: np.array([wx_norm, wy_norm, wz_norm], dtype=np.double) normalized to [-1, 1].
    """
    if len(omega) != 3:
        raise ValueError("Input omega must be a 3-element array.")
    return omega / wmax  # Normalize to [-1, 1]

@njit
def normalize_quaternion(q):
    """    Normalizes a quaternion to ensure it has a unit norm.
    Args:
        q: np.array([q0, q1, q2, q3], dtype=np.float32) with scalar, x, y, z convention.
    Returns:
        q_normalized: np.array([q0_norm, q1_norm, q2_norm, q3_norm], dtype=np.float32) normalized quaternion.
    """
    norm = np.linalg.norm(q)
    if norm > 0:  # Avoid division by zero
        return q / norm
    return q  # Return unchanged if norm is zero

@njit
def normalize_tau(tau, tau_max=2.0):
    """
    Normalizes torque values to be within [-1, 1] based on a maximum torque of 2Nm.
    Args:
        tau: np.array([tx, ty, tz], dtype=np.float32) in Nm.
        tau_max: Maximum torque value for normalization.
    Returns:
        tau_normalized: np.array([tx_norm, ty_norm, tz_norm], dtype=np.float32) normalized to [-1, 1].
    """
    if len(tau) != 3:
        raise ValueError("Input tau must be a 3-element array.")
    return tau / tau_max  # Normalize to [-1, 1]

@njit
def normalize_angle(angle_deg, min_deg=30.0, max_deg=150.0):
    return (angle_deg - min_deg) / (max_deg - min_deg)

@njit
def denormalize_angle(value, min_deg=30.0, max_deg=150.0):
    return value * (max_deg - min_deg) + min_deg

@njit
def get_disturbance(t: float) -> np.ndarray:
    """
    Simple disturbance torque model using basic physics-informed values.
    Returns a 3D vector in Nm.
    """

    # Gravity gradient torque (typical ~1e-5 Nm)
    gravity_gradient = np.array([
        1e-5 * np.sin(0.01 * t),
        1e-5 * np.sin(0.015 * t),
        1e-5 * np.sin(0.02 * t)
    ])

    # Solar radiation pressure bias (typical ~1e-6 Nm)
    srp_bias = np.array([1e-6, -1e-6, 1.5e-6])

    # Atmospheric drag noise (random small torque)
    drag_noise = np.random.randn(3) * 5e-6

    magnetic_noise = 1e-6 * np.array([np.sin(0.001 *t ),np.cos(0.0015 * t +1.2),np.sin(0.0008 * t + 2.0)])

    # Total disturbance torque
    return gravity_gradient + srp_bias + drag_noise + magnetic_noise

def generate_smc_plot(dir_path, info, title_prefix, reward):
    states_array = np.array(info["states"])
    
    # Handle both torque formats: list of arrays vs list of dicts (Basilisk)
    torques_raw = info["torques"]
    if torques_raw and isinstance(torques_raw[0], dict):
        # Basilisk format: list of dicts with "tau_ctrl" key
        torques_array = np.array([t["tau_ctrl"] for t in torques_raw])
    else:
        # Simple format: list of arrays
        torques_array = np.array(torques_raw)
    
    # Handle both gains formats: "gains" or "gains_last"
    if "gains" in info:
        gains = np.array(info["gains"])
    elif "gains_last" in info:
        gains = np.array(info["gains_last"])
    else:
        gains = np.array([np.nan, np.nan, np.nan])
    states_qe = [quaternion_multiply(quaternion_conj([1, 0, 0, 0]), q[:4]) for q in states_array]
    states_qe_array = np.array(states_qe)
    time_step = 0.1
    times = np.linspace(0, time_step * len(states_array), len(states_array))

    fig = plt.figure(figsize=(22.28, 10))
    fig.suptitle('Control Response for Angle: '+str(np.round(info["errAngle"],2))+' - Chosen gains: [$\\alpha$= ' + str(gains[0])+ ' $\\sigma$= ' + str(gains[1]) + ' k=' + str(gains[2]) +'] and Reward: '+str(reward), fontsize=17)
    plt.subplot(3, 1, 1)
    plt.plot(times, states_qe_array[:, 0], color="red", label='$q_{e0}$')
    plt.plot(times, states_qe_array[:, 1], label='$q_{e1}$')
    plt.plot(times, states_qe_array[:, 2], label='$q_{e2}$')
    plt.plot(times, states_qe_array[:, 3], label='$q_{e3}$')
    plt.title("Relative Attitude", fontsize=15, fontweight='bold')
    plt.ylabel('Quaternion', fontsize=17)
    #plt.xlabel('Time (s)', fontsize=17)
    plt.xticks(fontsize=17)
    plt.yticks(fontsize=17)
    plt.legend(fontsize=12.5)
    plt.grid()

    plt.subplot(3, 1, 2)
    omega = states_array[:, 4:7] * (180 / np.pi)
    plt.plot(times, omega[:, 0], label='$\\omega_x$')
    plt.plot(times, omega[:, 1], label='$\\omega_y$')
    plt.plot(times, omega[:, 2], label='$\\omega_z$')
    plt.title("Angular Velocity", fontsize=15, fontweight='bold')
    plt.ylabel('$\\omega$ (deg/s)', fontsize=17)
    #plt.xlabel('Time (s)', fontsize=17)
    plt.xticks(fontsize=17)
    plt.yticks(fontsize=17)
    plt.legend(fontsize=12.5)
    plt.grid()

    plt.subplot(3, 1, 3)
    plt.plot(times, torques_array[:, 0], label='$\\tau_x$')
    plt.plot(times, torques_array[:, 1], label='$\\tau_y$')
    plt.plot(times, torques_array[:, 2], label='$\\tau_z$')
    plt.title("Control Torques", fontsize=15, fontweight='bold')
    plt.ylabel('$\\tau$ (Nm)', fontsize=17)
    plt.xlabel('Time (s)', fontsize=17)
    plt.xticks(fontsize=17)
    plt.yticks(fontsize=17)
    plt.legend(fontsize=12.5)
    plt.grid()

    plt.tight_layout()
    plt.savefig(dir_path+"/smcPlots/"+f'{title_prefix}_'+str(np.round(info["errAngle"],2))+".svg") 
    plt.close(fig)

def generate_scatter_plot(dir_path, algorithm, title_prefix, x1, y1, x2, y2, x3, y3, x_info, y_info,):
    fig = plt.figure(figsize=(22.28, 10))
    plt.scatter(x1, y1, color='#007acc', label='Small initial angular error (30 - 70 deg)')   
    plt.scatter(x2, y2, color='#e66100', label='Medium initial angular error (70 - 110 deg)')  
    plt.scatter(x3, y3, color='#33a02c', label='High initial angular error (110 - 150 deg)')  

    plt.title(algorithm + ": "+ title_prefix, fontsize=17, fontweight='bold')
    plt.xlabel(x_info, fontsize=17)
    plt.ylabel(y_info, fontsize=17)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)
    plt.legend(fontsize=16)
    plt.grid()
    plt.tight_layout()
    plt.savefig(dir_path+"/scatterPlots/"+title_prefix+".svg") 
    plt.close(fig)

def generate_bar_plot(dir_path, algorithm, title_prefix, x, y, x_info, y_info):
    fig = plt.figure(figsize=(14, 7))
    bars = plt.bar(x, y, color='steelblue', edgecolor='black')

    plt.title(algorithm + ": "+ title_prefix)
    plt.xlabel(x_info)
    plt.ylabel(y_info)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(dir_path+"/barPlots/"+title_prefix+".svg") 
    plt.close(fig)

def check_directory(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
        os.makedirs(dir_path+"/smcPlots")
        os.makedirs(dir_path+"/scatterPlots")
        os.makedirs(dir_path+"/barPlots")
        with open(dir_path+"/meanValuesCSV_summary.csv", mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Parameter","Small range Mean","Small range Std","Medium range Mean","Medium range Std","High range Mean","High range Std","Total Mean","Total Std"])

def calculateMean(dir_path, type_name, values_smallRange, values_mediumRange, values_highRange):

    values_all = np.concatenate([values_smallRange, values_mediumRange, values_highRange])
    meanValues_all = np.mean(values_all)
    stdValues_all = np.std(values_all)

    meanValues_smallRange = np.mean(values_smallRange)
    stdValues_smallRange = np.std(values_smallRange)
    meanValues_mediumRange = np.mean(values_mediumRange)
    stdValues_mediumRange = np.std(values_mediumRange)
    meanValues_highRange = np.mean(values_highRange)
    stdValues_highRange = np.std(values_highRange)

    with open(dir_path+"/meanValuesCSV_summary.csv", mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
                        type_name, 
                        meanValues_smallRange, stdValues_smallRange, 
                        meanValues_mediumRange, stdValues_mediumRange,
                        meanValues_highRange, stdValues_highRange,
                        meanValues_all, stdValues_all
                        ])

def readCSV(algoritm, numberAgents):

    combined_df_list = []

    for i in range(numberAgents):
        i += 1
        csv_dir = "csv/" + str(algoritm.lower()) + str(i)
        print(csv_dir)
        # === Load and adjust steps across files ===
        csv_files = sorted(glob.glob(os.path.join(csv_dir, algoritm + "_*.csv")))
        adjusted_dfs = []
        step_offset = 0
        print(len(csv_files))

        for idx, file in enumerate(csv_files):
            df = pd.read_csv(file)
            if idx > 0:
                # Ensure step starts after last step
                expected_start = step_offset
                step_increment = df["Step"].diff().mode()[0]  
                current_start = df["Step"].iloc[0]
                delta = expected_start - current_start
                df["Step"] += delta
            step_offset = df["Step"].iloc[-1]
            adjusted_dfs.append(df)

        # === Combine all adjusted DataFrames and add to list ===
        combined_df_list.append(pd.concat(adjusted_dfs, ignore_index=True))

    return combined_df_list

if __name__ == "__main__":
    q = random_unit_quaternion_from_axis_angle()
    print("Random unit quaternion from axis-angle:", q)
    print("Norm", np.linalg.norm(q))
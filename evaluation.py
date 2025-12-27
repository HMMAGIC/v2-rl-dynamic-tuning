# evaluation.py  (updated for step-based env)

from stable_baselines3 import SAC
from help_functions import (
    generate_smc_plot, generate_scatter_plot, generate_bar_plot,
    check_directory, calculateMean, readCSV
)
import matplotlib.pyplot as plt
import numpy as np

# 1: random starts (scatter + optional SMC plots)
# 2: fixed starts (bar plots)
# 3: full evaluation (1 and 2)
# 4: learning curves from csv/
evaluationID = 3

# IF evaluationID = 1, 2 or 3
model_name = "dynMult_basilisk_sign_1Msteps"
algorithm = "SAC"

# IF evaluationID = 4
sac_names = ["SAC ideal", "SAC disturbances"]

# Only import environment if needed (not for evaluationID = 4)
if evaluationID in (1, 2, 3):
    from sat_env_basilisk import SatDynBasiliskEnv
    env = SatDynBasiliskEnv(render_mode=None)
    model_cls = SAC


def run_one_episode(model, angle_range="full", deterministic=True):
    """
    Runs one full episode in the NEW step-based env.
    Returns: episode_reward (float), final_info (dict from last step when done)
    """
    obs, _ = env.reset(options={"angle_range": angle_range})
    done = False
    ep_reward = 0.0
    last_info = {}

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ep_reward += float(r)
        if done and isinstance(info, dict) and len(info) > 0:
            last_info = info

    # If env didn't provide episodeReward, fall back to accumulated reward
    if "episodeReward" not in last_info:
        last_info["episodeReward"] = ep_reward

    return ep_reward, last_info


if evaluationID in (1, 2, 3):
    model_path = f"agents/sac/{model_name}"
    dir_path = f"img/sac/{model_name}"
    check_directory(dir_path)
    model = model_cls.load(model_path, env=env)

# -------------------------
# Random start evaluation
# -------------------------
if evaluationID in (1, 3):
    print("Starting random start angular error evaluation...")

    def eval_range(range_name, n_episodes=2000, plot_first_n=100):
        start_angle = []
        reward_list = []
        final_angle = []
        control_effort = []
        settling_time = []
        alpha_gain = []
        sigma_gain = []
        k_gain = []

        for i in range(n_episodes):
            ep_reward, info = run_one_episode(model, angle_range=range_name, deterministic=True)

            # plots
            if i < plot_first_n:
                generate_smc_plot(
                    dir_path=dir_path,
                    info=info,
                    title_prefix="TestingRandom",
                    reward=round(info.get("episodeReward", ep_reward), 4),
                )

            start_angle.append(info.get("errAngle", np.nan))
            reward_list.append(info.get("episodeReward", ep_reward))
            final_angle.append(info.get("finalAccuracy", np.nan))
            control_effort.append(info.get("effort", np.nan))
            settling_time.append(info.get("settlingTime", np.nan))

            # dynamic gains: we only log last gains by default
            gains_last = info.get("gains_last", [np.nan, np.nan, np.nan])
            alpha_gain.append(gains_last[0])
            sigma_gain.append(gains_last[1])
            k_gain.append(gains_last[2])

        return (start_angle, reward_list, final_angle, control_effort, settling_time,
                alpha_gain, sigma_gain, k_gain)

    # low / medium / high
    low = eval_range("low")
    print("Low range done")
    med = eval_range("medium")
    print("Medium range done")
    high = eval_range("high")
    print("High range done")

    (start_angle_smallRange, reward_smallRange, final_angle_smallRange, control_effort_smallRange,
     settling_time_smallRange, alpha_gain_smallRange, sigma_gain_smallRange, k_gain_smallRange) = low

    (start_angle_mediumRange, reward_mediumRange, final_angle_mediumRange, control_effort_mediumRange,
     settling_time_mediumRange, alpha_gain_mediumRange, sigma_gain_mediumRange, k_gain_mediumRange) = med

    (start_angle_highRange, reward_highRange, final_angle_highRange, control_effort_highRange,
     settling_time_highRange, alpha_gain_highRange, sigma_gain_highRange, k_gain_highRange) = high

    print("Generating scatter plots")

    generate_scatter_plot(dir_path, algorithm, "ControlEffort-StartAngle",
                          start_angle_smallRange, control_effort_smallRange,
                          start_angle_mediumRange, control_effort_mediumRange,
                          start_angle_highRange, control_effort_highRange,
                          "Initial error angle (deg)", "Control effort (Nm*s)")

    generate_scatter_plot(dir_path, algorithm, "FinalAccuracy-StartAngle",
                          start_angle_smallRange, final_angle_smallRange,
                          start_angle_mediumRange, final_angle_mediumRange,
                          start_angle_highRange, final_angle_highRange,
                          "Initial error angle (deg)", "Final error angle (deg)")

    generate_scatter_plot(dir_path, algorithm, "SettlingTime-StartAngle",
                          start_angle_smallRange, settling_time_smallRange,
                          start_angle_mediumRange, settling_time_mediumRange,
                          start_angle_highRange, settling_time_highRange,
                          "Initial error angle (deg)", "Settling time (s)")

    generate_scatter_plot(dir_path, algorithm, "FinalAccuracy-ControlEffort",
                          control_effort_smallRange, final_angle_smallRange,
                          control_effort_mediumRange, final_angle_mediumRange,
                          control_effort_highRange, final_angle_highRange,
                          "Control effort (Nm*s)", "Final error angle (deg)")

    generate_scatter_plot(dir_path, algorithm, "Reward-ControlEffort",
                          control_effort_smallRange, reward_smallRange,
                          control_effort_mediumRange, reward_mediumRange,
                          control_effort_highRange, reward_highRange,
                          "Control effort (Nm*s)", "Reward (-)")

    generate_scatter_plot(dir_path, algorithm, "Reward-StartAngle",
                          start_angle_smallRange, reward_smallRange,
                          start_angle_mediumRange, reward_mediumRange,
                          start_angle_highRange, reward_highRange,
                          "Initial error angle (deg)", "Reward (-)")

    generate_scatter_plot(dir_path, algorithm, "Reward-SettlingTime",
                          settling_time_smallRange, reward_smallRange,
                          settling_time_mediumRange, reward_mediumRange,
                          settling_time_highRange, reward_highRange,
                          "Settling time (s)", "Reward (-)")

    generate_scatter_plot(dir_path, algorithm, "SettlingTime-ControlEffort",
                          control_effort_smallRange, settling_time_smallRange,
                          control_effort_mediumRange, settling_time_mediumRange,
                          control_effort_highRange, settling_time_highRange,
                          "Control effort (Nm*s)", "Settling time (s)")

    generate_scatter_plot(dir_path, algorithm, "SettlingTime-FinalAccuracy",
                          final_angle_smallRange, settling_time_smallRange,
                          final_angle_mediumRange, settling_time_mediumRange,
                          final_angle_highRange, settling_time_highRange,
                          "Final error angle (deg)", "Settling time (s)")

    # For dynamic gains: this shows the *last-step* gains. If you want gain trajectories,
    # we can also log gains every step in env and plot them similarly.
    generate_scatter_plot(dir_path, algorithm, "gain_alpha_last",
                          start_angle_smallRange, alpha_gain_smallRange,
                          start_angle_mediumRange, alpha_gain_mediumRange,
                          start_angle_highRange, alpha_gain_highRange,
                          "Initial error angle (deg)", "Last alpha gain (-)")

    generate_scatter_plot(dir_path, algorithm, "gain_sigma_last",
                          start_angle_smallRange, sigma_gain_smallRange,
                          start_angle_mediumRange, sigma_gain_mediumRange,
                          start_angle_highRange, sigma_gain_highRange,
                          "Initial error angle (deg)", "Last sigma gain (-)")

    generate_scatter_plot(dir_path, algorithm, "gain_k_last",
                          start_angle_smallRange, k_gain_smallRange,
                          start_angle_mediumRange, k_gain_mediumRange,
                          start_angle_highRange, k_gain_highRange,
                          "Initial error angle (deg)", "Last k gain (-)")

    print("Calculating mean values and saving them as csv files")

    calculateMean(dir_path, "Reward", reward_smallRange, reward_mediumRange, reward_highRange)
    calculateMean(dir_path, "Control effort", control_effort_smallRange, control_effort_mediumRange, control_effort_highRange)
    calculateMean(dir_path, "Settling time", settling_time_smallRange, settling_time_mediumRange, settling_time_highRange)
    calculateMean(dir_path, "Control accuracy", final_angle_smallRange, final_angle_mediumRange, final_angle_highRange)

    calculateMean(dir_path, "Gain alpha (last)", alpha_gain_smallRange, alpha_gain_mediumRange, alpha_gain_highRange)
    calculateMean(dir_path, "Gain sigma (last)", sigma_gain_smallRange, sigma_gain_mediumRange, sigma_gain_highRange)
    calculateMean(dir_path, "Gain k (last)", k_gain_smallRange, k_gain_mediumRange, k_gain_highRange)

    print("Finishing random start angular error evaluation...")

# -------------------------
# Fixed start evaluation
# -------------------------
if evaluationID in (2, 3):
    print("Starting fixed start angular error evaluation...")

    step_size = 20  # stepsize for reward ranges in bar plots

    for angle_counter in range(3, 16):
        bins = list(range(-1000, 1000 + step_size, step_size))
        labels = [f"{bins[i]}–{bins[i+1]}" for i in range(len(bins)-1)]
        counts = [0 for _ in range(len(labels))]

        for _ in range(400):
            ep_reward, info = run_one_episode(model, angle_range=f"{angle_counter*10:05.1f}", deterministic=True)
            reward = info.get("episodeReward", ep_reward)

            for i in range(len(bins)-1):
                if bins[i] <= reward < bins[i+1]:
                    counts[i] += 1
                    break

        first_nonzero = next((i for i, c in enumerate(counts) if c > 0), 0)
        last_nonzero = len(counts) - next((i for i, c in enumerate(reversed(counts)) if c > 0), 0)

        trimmed_counts = counts[first_nonzero:last_nonzero]
        trimmed_labels = labels[first_nonzero:last_nonzero]

        generate_bar_plot(dir_path, algorithm, "Reward_" + f"{angle_counter*10:05.1f}",
                          trimmed_labels, trimmed_counts, "Reward ranges", "count")

    print("Finishing fixed start angular error evaluation...")

# -------------------------
# Learning curve plot
# -------------------------
if evaluationID == 4:
    combined_df_list_sac = readCSV("SAC", len(sac_names))

    plt.figure(figsize=(22.28, 10))
    for i in range(len(combined_df_list_sac)):
        plt.plot(combined_df_list_sac[i]["Step"], combined_df_list_sac[i]["Value"], linestyle='-', label=sac_names[i])

    xticks = [0, 100000, 200000, 300000, 400000, 500000, 600000, 700000, 800000, 900000, 1000000]
    xlabels = ["0", "100k", "200k", "300k", "400k", "500k", "600k", "700k", "800k", "900k", "1M"]
    plt.xticks(xticks, xlabels)

    plt.xlabel("Steps")
    plt.ylabel("Average Reward")
    plt.title("Learning Curve Comparison")
    plt.grid(True)
    plt.legend(fontsize=13)
    plt.tight_layout()
    out_path = "img/learningCurve.svg"
    plt.savefig(out_path)
    print(f"Plot saved as {out_path}")
